"""Disk cache for the expensive half of training: the decode.

MEASURED on the kishor catalogs: decoding 8,500 Smart Previews takes ~48 minutes (~340
ms each, almost all of it `sips`), while FITTING the ridge on the result takes seconds.
That ratio is what made every WB experiment an 80-minute round trip — so a question as
small as "do the lens columns help?" cost an afternoon and got answered by guessing.

What is cached is the part that CANNOT change without new pixels: the 48-dim image
feature vector, plus the per-sample facts read off the file (camera, lens, the as-shot
anchor, the photographer's targets). What is NOT cached is anything schema-dependent —
the camera/lens one-hots are rebuilt from the registries on every load, so changing the
registry, the slot widths, or the feature schema costs nothing and can never be served a
stale vector.

KEY INVARIANT: the cache key includes the image-feature EXTRACTOR version. If
`features.extract_features` ever changes what it computes, every entry is invalidated
automatically rather than silently mixing two definitions of "feature 12" in one fit.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..config import DATA_DIR

log = logging.getLogger("cullandedit.feature_cache")

# Bump when `features.extract_features` changes its output. Entries keyed with an older
# version are simply never read, so a stale vector can't leak into a fit.
EXTRACTOR_VERSION = 1

CACHE_DIR = Path(DATA_DIR) / "feature_cache"


def _key(sp_path: str) -> Optional[str]:
    """Content-addressed by path + mtime + size, so re-exporting a Smart Preview
    invalidates its entry without anyone remembering to clear the cache."""
    try:
        st = os.stat(sp_path)
    except OSError:
        return None
    raw = f"{EXTRACTOR_VERSION}|{sp_path}|{int(st.st_mtime)}|{st.st_size}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


class FeatureCache:
    """One shard file per run, loaded into memory. Deliberately simple: a training run
    reads every key once and writes each new one once, so a single npz beats thousands of
    tiny files (which is what made the preview cache slow to prune)."""

    def __init__(self, name: str = "train"):
        self.path = CACHE_DIR / f"{name}.npz"
        self.meta_path = CACHE_DIR / f"{name}.json"
        self._feats: Dict[str, np.ndarray] = {}
        self._meta: Dict[str, dict] = {}
        self._dirty = False
        self._load()

    def _load(self) -> None:
        try:
            if self.path.is_file():
                with np.load(self.path, allow_pickle=False) as z:
                    self._feats = {k: z[k] for k in z.files}
            if self.meta_path.is_file():
                self._meta = json.loads(self.meta_path.read_text())
        except Exception as e:                       # noqa: BLE001 — a bad cache is not fatal
            log.warning("feature cache unreadable (%s); starting empty", e)
            self._feats, self._meta = {}, {}

    def get(self, sp_path: str):
        """(features, meta) or None. Both halves must be present — a half-written entry
        is treated as a miss rather than reconstructed from a default."""
        k = _key(sp_path)
        if not k:
            return None
        f = self._feats.get(k)
        m = self._meta.get(k)
        if f is None or m is None:
            return None
        return np.asarray(f, dtype=np.float32), m

    def put(self, sp_path: str, feats: np.ndarray, meta: dict) -> None:
        k = _key(sp_path)
        if not k or feats is None:
            return
        self._feats[k] = np.asarray(feats, dtype=np.float32)
        self._meta[k] = meta
        self._dirty = True

    def flush(self) -> None:
        """Write once at the end of a run. Writing per sample would dominate the very
        cost this cache exists to remove."""
        if not self._dirty:
            return
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            # The temp name MUST end in .npz: np.savez silently APPENDS the extension when
            # it doesn't, so a ".npz.tmp" target became ".npz.tmp.npz" and the rename below
            # failed on a file that was never there — the cache looked enabled and stored
            # nothing. Write through an open handle so the name is taken literally.
            tmp = self.path.with_name(self.path.stem + ".tmp.npz")
            with open(tmp, "wb") as fh:
                np.savez(fh, **self._feats)
            tmp.replace(self.path)
            tmp2 = self.meta_path.with_suffix(".json.tmp")
            tmp2.write_text(json.dumps(self._meta))
            tmp2.replace(self.meta_path)
            self._dirty = False
        except Exception as e:                       # noqa: BLE001
            log.warning("could not write feature cache (%s)", e)

    def __len__(self) -> int:
        return len(self._feats)
