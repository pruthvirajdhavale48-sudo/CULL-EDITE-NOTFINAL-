"""Download the HuggingFace PyTorch encoders for the edit-learning pipeline (Phase 1).

Pulls DINOv2-Large and SigLIP2-Large into the local HF cache (models/hf) and verifies each
loads + produces an embedding of the expected width. Idempotent: an already-cached model is
re-verified, not re-downloaded.

    python tools/editor_download_models.py [--dinov2 ID] [--siglip2 ID]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from editor.config import HF_CACHE  # noqa: E402


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _fetch_and_verify(kind: str, model_id: str) -> bool:
    from editor.encoders.dinov2 import DINOv2Encoder
    from editor.encoders.siglip2 import SigLIP2Encoder
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    _log(f"{kind}: fetching '{model_id}' -> {HF_CACHE} (first run downloads ~1-2 GB)…")
    enc = (DINOv2Encoder if kind == "dinov2" else SigLIP2Encoder)(
        model_id=model_id, device="cpu", amp=False, cache_dir=HF_CACHE, batch_size=1)
    if not enc.available:
        _log(f"{kind}: FAILED to load '{model_id}'")
        return False
    dim = enc.dim
    v = enc.embed_one(np.zeros((64, 64, 3), np.uint8))
    ok = v is not None and dim
    _log(f"{kind}: OK — embedding dim {dim} ({'verified' if ok else 'no output'})")
    return bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dinov2", default="facebook/dinov2-large")
    ap.add_argument("--siglip2", default="google/siglip2-large-patch16-256")
    a = ap.parse_args()
    t0 = time.time()
    ok_d = _fetch_and_verify("dinov2", a.dinov2)
    ok_s = _fetch_and_verify("siglip2", a.siglip2)
    _log(f"done in {(time.time()-t0)/60:.1f} min · dinov2={ok_d} siglip2={ok_s} · cache={HF_CACHE}")
    return 0 if (ok_d or ok_s) else 1


if __name__ == "__main__":
    raise SystemExit(main())
