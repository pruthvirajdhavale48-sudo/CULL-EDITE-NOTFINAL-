"""Per-catalog feature cache — the speed win.

The DINOv2 + SigLIP2 embeddings (the whole ~10 h cost of a run) are DETERMINISTIC for a given
frame + encoder config, yet every run recomputes them. This caches the fully-built X10Sample list
per catalog, keyed by (catalog path + mtime + encoder ids + image size + preprocessing version).
Once a catalog is embedded once, every later run — a different held-out split, separate-heads A/B,
extra metadata, a new head architecture — reloads its features in SECONDS and only re-trains the
small head (minutes). Encoders never touch that catalog again unless its key changes.

Bump `CACHE_VERSION` whenever the feature CONTENT changes (new modality, changed illuminant, etc.)
so stale caches are ignored rather than silently mixing feature schemas.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..config import EncoderConfig, X10_ROOT

log = logging.getLogger("wb_x10.cache")

CACHE_VERSION = "v1"                                   # bump on any feature-content change
_MODALITIES = ("dinov2", "siglip2", "metadata", "skin", "illuminant")


def default_cache_dir() -> Path:
    return X10_ROOT / "feature_cache"


def catalog_key(catalog_path: str, enc: EncoderConfig, sample_tag: str = "") -> str:
    p = Path(catalog_path)
    try:
        mtime = int(p.stat().st_mtime)
    except OSError:
        mtime = 0
    raw = "|".join([str(p.resolve()), str(mtime), CACHE_VERSION, enc.dinov2_id, enc.siglip2_id,
                    str(enc.image_size), str(enc.use_dinov2), str(enc.use_siglip2), sample_tag])
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def load(catalog_path: str, enc: EncoderConfig, cache_dir: Optional[Path] = None,
         sample_tag: str = ""):
    """Return the cached X10Sample list for a catalog, or None on miss / unreadable.
    `sample_tag` keeps a partial (subsample) cache separate from the full-catalog cache."""
    from .preprocessing import X10Sample
    f = Path(cache_dir or default_cache_dir()) / f"{catalog_key(catalog_path, enc, sample_tag)}.npz"
    if not f.is_file():
        return None
    try:
        z = np.load(f, allow_pickle=False)
        n = int(z["n"])
        cams = z["camera"]; clusters = z["cluster"]
        out: List[X10Sample] = []
        for i in range(n):
            feats = {m: z[f"feat_{m}"][i].astype(np.float32) for m in _MODALITIES}
            mask = {m: float(z[f"mask_{m}"][i]) for m in _MODALITIES}
            out.append(X10Sample(feats, mask, (str(cams[i]) or None) or None,
                                  float(z["temp_delta"][i]), float(z["tint_delta"][i]),
                                  float(z["as_shot_temp"][i]), str(clusters[i])))
        log.info("wb_x10 cache HIT %s (%d frames) — skipping encoders", Path(catalog_path).name, n)
        return out
    except Exception as e:                             # noqa: BLE001 — a bad cache must never be fatal
        log.warning("wb_x10 cache unreadable (%s); re-embedding %s", e, Path(catalog_path).name)
        return None


def save(catalog_path: str, enc: EncoderConfig, samples, cache_dir: Optional[Path] = None,
         sample_tag: str = "") -> None:
    if not samples:
        return
    d = Path(cache_dir or default_cache_dir()); d.mkdir(parents=True, exist_ok=True)
    f = d / f"{catalog_key(catalog_path, enc, sample_tag)}.npz"
    payload = {"n": np.int64(len(samples)),
               "camera": np.array([s.camera or "" for s in samples], dtype=np.str_),
               "cluster": np.array([s.cluster_key for s in samples], dtype=np.str_),
               "temp_delta": np.array([s.temp_delta for s in samples], np.float32),
               "tint_delta": np.array([s.tint_delta for s in samples], np.float32),
               "as_shot_temp": np.array([s.as_shot_temp for s in samples], np.float32)}
    for m in _MODALITIES:
        payload[f"feat_{m}"] = np.stack([np.asarray(s.feats[m], np.float32) for s in samples])
        payload[f"mask_{m}"] = np.array([s.mask.get(m, 1.0) for s in samples], np.float32)
    tmp = f.with_suffix(".npz.tmp")                    # write via a handle so numpy keeps the exact
    with open(tmp, "wb") as fh:                         # name (np.savez appends .npz to bare paths)
        np.savez(fh, **payload)
    tmp.replace(f)                                      # atomic: never leave a half-written cache
    log.info("wb_x10 cache SAVE %s (%d frames) -> %s", Path(catalog_path).name, len(samples), f.name)
