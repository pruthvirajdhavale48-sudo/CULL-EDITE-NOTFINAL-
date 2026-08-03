"""Model acquisition — download once, verify, extract, and never re-fetch.

Two source kinds (see config.ModelSpec):
  • "hf"  — a Hugging Face repo, pulled with huggingface_hub (resumable, offline-aware).
  • "url" — a direct file or archive, streamed with a progress log; archives are extracted.

A model is considered PRESENT when its folder exists and is non-empty (and, when a sha256 is
declared, matches). Present models are skipped, so this is safe to run on every launch. Nothing
here raises fatally to the caller that asks "is it available?" — download failures are reported,
not thrown, so a missing optional model can never break the app.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import CONFIG, ModelSpec

log = logging.getLogger("cullandedit.retouch.downloader")


@dataclass
class DownloadResult:
    key: str
    ok: bool
    skipped: bool = False
    path: Optional[Path] = None
    error: Optional[str] = None


# Real model weights end in one of these — configs/tokenizers/partials do NOT count as "present".
_WEIGHT_EXTS = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".gguf")


def is_present(spec: ModelSpec) -> bool:
    """A model is present only when its folder holds a real WEIGHT file — not just config files
    or half-finished `.incomplete` shards. This is what stops an interrupted download (configs +
    partial cache) from falsely reporting "installed"."""
    d = spec.dir
    if not d.is_dir():
        return False
    weights = [p for p in d.rglob("*")
               if p.is_file() and p.suffix.lower() in _WEIGHT_EXTS
               and ".cache" not in p.parts and not p.name.endswith(".incomplete")]
    if not weights:
        return False
    if not any(p.stat().st_size >= spec.min_weight_bytes for p in weights):
        return False
    if spec.sha256 and spec.files:
        f = d / spec.files[0]
        return f.is_file() and _sha256(f) == spec.sha256
    return True


def ensure(spec: ModelSpec, force: bool = False) -> DownloadResult:
    """Make `spec` present locally. Skips when already present unless force=True."""
    if not force and is_present(spec):
        return DownloadResult(spec.key, ok=True, skipped=True, path=spec.dir)
    if not spec.source:
        # No source (e.g. MirrorPPR) — nothing to download; not an error, just absent.
        return DownloadResult(spec.key, ok=False, error="no download source (weights must be "
                                                        "supplied by hand)", path=spec.dir)
    spec.dir.mkdir(parents=True, exist_ok=True)
    try:
        if spec.kind == "hf":
            path = _download_hf(spec)
        elif spec.kind == "url":
            path = _download_url(spec)
        else:
            return DownloadResult(spec.key, ok=False, error=f"unknown source kind {spec.kind!r}")
        if spec.sha256 and spec.files:
            f = spec.dir / spec.files[0]
            if f.is_file() and _sha256(f) != spec.sha256:
                return DownloadResult(spec.key, ok=False, error="checksum mismatch", path=path)
        return DownloadResult(spec.key, ok=True, path=path)
    except Exception as e:  # noqa: BLE001 — report, never crash the caller
        log.warning("download failed for %s: %s", spec.key, e)
        return DownloadResult(spec.key, ok=False, error=str(e), path=spec.dir)


def ensure_all(force: bool = False, keys: Optional[list] = None) -> list:
    """Download every (or a subset of) registered model. Used by scripts/download_models.py."""
    out = []
    for key, spec in CONFIG.registry.items():
        if keys and key not in keys:
            continue
        out.append(ensure(spec, force=force))
    return out


# --------------------------------------------------------------------------- #
# backends
# --------------------------------------------------------------------------- #
def _download_hf(spec: ModelSpec) -> Path:
    from huggingface_hub import hf_hub_download, snapshot_download
    offline = CONFIG.offline
    if spec.files:
        for fn in spec.files:
            hf_hub_download(repo_id=spec.source, filename=fn, local_dir=str(spec.dir),
                            local_dir_use_symlinks=False, local_files_only=offline)
    else:
        snapshot_download(repo_id=spec.source, local_dir=str(spec.dir),
                          local_dir_use_symlinks=False, local_files_only=offline)
    return spec.dir


def _download_url(spec: ModelSpec) -> Path:
    fname = spec.files[0] if spec.files else spec.source.rstrip("/").split("/")[-1]
    dest = spec.dir / fname
    _stream(spec.source, dest)
    if spec.archive or _looks_archive(dest):
        _extract(dest, spec.dir)
        try:
            dest.unlink()   # keep only the extracted content
        except OSError:
            pass
    return spec.dir


def _stream(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "CullAndEdit/retouch"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:  # noqa: S310 — trusted registry URL
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            block = r.read(chunk)
            if not block:
                break
            f.write(block)
            got += len(block)
            if total and got % (32 << 20) < chunk:
                log.info("  %s: %d/%d MB", dest.name, got >> 20, total >> 20)
    tmp.replace(dest)


def _extract(archive: Path, out_dir: Path) -> None:
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            z.extractall(out_dir)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            t.extractall(out_dir)  # noqa: S202 — trusted registry archive
    else:
        raise ValueError(f"not a recognised archive: {archive.name}")


def _looks_archive(p: Path) -> bool:
    return p.suffix.lower() in (".zip", ".tar", ".gz", ".tgz", ".bz2")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
