# app/culling/categorize/cache.py
"""Content-addressed cache for the expensive half of classification: the model call.

WHAT IS CACHED, AND WHY THAT AND NOT THE LABELS. The unit stored here is one image's
raw similarity scores against one prompt set — a pure function of (pixels, prompts,
model). The final labels are NOT cached, because they depend on the segment a frame
happens to fall in and on which identity is the bride, both of which can change without
a single pixel changing. Caching scores makes a re-run cost nothing; caching labels
would make it wrong.

THE KEY IS THE IMAGE'S CONTENT, never its path. A photographer who renames a folder,
copies a card twice, or re-imports the same shoot must not pay for the same inference
again — so the key is a SHA-256 of the preview JPEG's bytes.

WHY NOT `phash`. The project already has a perceptual hash on FrameSignals, and it is
the wrong tool here: `phash` is a 64-bit dHash designed for NEAR-duplicate detection at
a Hamming distance up to 14. Two genuinely different frames from one burst collide under
it by design. As a cache key that would silently serve one frame's scores for another.
Perceptual similarity is the right question for grouping and the wrong one for identity.

VERSIONING. The key folds in the classifier version, the taxonomy version, the model
identity and a hash of the exact prompt set. Any of them changing makes every older
entry unreachable rather than stale-but-readable, so two taxonomy versions can never be
mixed inside one run.

Follows `app/training/feature_cache.py`: a sharded directory under DATA_DIR, JSON per
entry, no new database.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ...config import DATA_DIR

log = logging.getLogger("cullandedit.categorize.cache")

# Bump when the MEANING of a cached score changes — a different scoring function, a
# different normalisation, a different preprocessing path. Entries written by an older
# version become unreachable rather than being reinterpreted.
CLASSIFIER_VERSION = 1

CACHE_DIR = Path(os.environ.get("CULLEDIT_CLASSIFY_CACHE",
                                Path(DATA_DIR) / "classification_cache"))

_lock = threading.Lock()
_hash_memo: Dict[str, str] = {}


def image_hash(preview_path: str) -> Optional[str]:
    """SHA-256 of the preview JPEG's bytes, memoised per path for one process.

    Content, not path: the same photo under a different name is the same photo. The
    memo is keyed by (path, mtime, size) so an overwritten preview is re-read.
    """
    try:
        st = os.stat(preview_path)
    except OSError:
        return None
    memo_key = f"{preview_path}:{st.st_mtime_ns}:{st.st_size}"
    hit = _hash_memo.get(memo_key)
    if hit is not None:
        return hit
    h = hashlib.sha256()
    try:
        with open(preview_path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError as e:
        log.debug("cannot hash %s (%s)", preview_path, e)
        return None
    digest = h.hexdigest()
    _hash_memo[memo_key] = digest
    return digest


def prompt_set_id(prompts: Sequence[str]) -> str:
    """A stable id for an exact ordered prompt list.

    ORDER MATTERS and is deliberately part of the identity: the cached vector is
    positional, so serving it against a reordered prompt list would silently transpose
    every category.
    """
    h = hashlib.sha256()
    for p in prompts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def cache_key(img_hash: str, prompts: Sequence[str], taxonomy_version: int,
              model_id: str, classifier_version: int = CLASSIFIER_VERSION) -> str:
    """image + classifier + taxonomy + model + prompt set -> one opaque key."""
    raw = (f"{img_hash}|c{classifier_version}|t{taxonomy_version}|"
           f"{model_id}|{prompt_set_id(prompts)}")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _path_for(key: str) -> Path:
    # Sharded two levels deep: a 5,000-photo wedding is 5,000 files, and flat
    # directories of that size are slow to stat on the external drives this runs from.
    return CACHE_DIR / key[:2] / key[2:4] / f"{key}.json"


def get(key: str) -> Optional[np.ndarray]:
    p = _path_for(key)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        return np.asarray(doc["scores"], dtype=np.float32)
    except FileNotFoundError:
        return None
    except Exception as e:
        # A truncated entry (killed mid-write on an earlier run) is a miss, not a crash.
        log.debug("discarding unreadable cache entry %s (%s)", key[:12], e)
        return None


def put(key: str, scores: np.ndarray, meta: Optional[dict] = None) -> None:
    p = _path_for(key)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        doc = {"scores": np.asarray(scores, dtype=np.float32).tolist(),
               "classifier_version": CLASSIFIER_VERSION}
        if meta:
            doc.update(meta)
        # Atomic: a reader must never see half a file, and several workers may be
        # writing different keys into the same shard at once.
        tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        os.replace(tmp, p)
    except Exception as e:
        log.debug("cache write failed for %s (%s)", key[:12], e)


def stats() -> dict:
    n = 0
    if CACHE_DIR.exists():
        n = sum(1 for _ in CACHE_DIR.rglob("*.json"))
    return {"entries": n, "dir": str(CACHE_DIR),
            "classifier_version": CLASSIFIER_VERSION}


def clear() -> int:
    """Remove every entry. Returns how many were removed."""
    n = 0
    if CACHE_DIR.exists():
        for f in CACHE_DIR.rglob("*.json"):
            try:
                f.unlink(); n += 1
            except OSError:
                pass
    return n


class CachedScorer:
    """Wraps a scorer so identical (image, prompt-set) work is never repeated.

    Idempotency (spec section 9) lives here: a second run over the same images issues
    zero model calls, because every key is already on disk. `calls` and `hits` are
    exposed so a test can assert that rather than infer it.
    """

    def __init__(self, scorer, taxonomy_version: int, model_id: str,
                 classifier_version: int = CLASSIFIER_VERSION):
        self._scorer = scorer
        self.taxonomy_version = taxonomy_version
        self.model_id = model_id
        self.classifier_version = classifier_version
        self.calls = 0            # images actually sent to the model
        self.hits = 0             # images served from disk
        self.misses = 0

    def key_for(self, preview_path: str, prompts: Sequence[str]) -> Optional[str]:
        h = image_hash(preview_path)
        if h is None:
            return None
        return cache_key(h, prompts, self.taxonomy_version, self.model_id,
                         self.classifier_version)

    def __call__(self, paths: Sequence[str], prompts: Sequence[str]) -> np.ndarray:
        paths = list(paths)
        prompts = list(prompts)
        if not paths or not prompts:
            return np.zeros((0, len(prompts)), dtype=np.float32)

        out = np.zeros((len(paths), len(prompts)), dtype=np.float32)
        todo_rows: List[int] = []
        todo_paths: List[str] = []
        keys: List[Optional[str]] = []

        for i, p in enumerate(paths):
            k = self.key_for(p, prompts)
            keys.append(k)
            cached = get(k) if k else None
            if cached is not None and cached.shape == (len(prompts),):
                out[i] = cached
                self.hits += 1
            else:
                todo_rows.append(i)
                todo_paths.append(p)
                self.misses += 1

        if todo_paths:
            self.calls += len(todo_paths)
            fresh = np.asarray(self._scorer(todo_paths, prompts), dtype=np.float32)
            if fresh.shape == (len(todo_paths), len(prompts)):
                for row, i in enumerate(todo_rows):
                    out[i] = fresh[row]
                    if keys[i]:
                        put(keys[i], fresh[row])
            else:
                log.warning("scorer returned %s, expected %s — not cached",
                            fresh.shape, (len(todo_paths), len(prompts)))
        return out
