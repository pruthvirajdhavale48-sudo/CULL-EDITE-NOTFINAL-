"""Run the trained editor on a catalog's previews and write develop XMP sidecars (Phase 7).

    python tools/editor_infer.py --model data/editor/run1/model.pt \
        --catalog C.lrcat --out-dir data/editor/xmp --limit 50

White balance is deferred to WB V4 (temp/tint omitted from the sidecar) unless --write-wb.
Catalog writing itself still goes through the existing, unmodified app.delivery path.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from editor.inference import EditPredictor, write_develop_xmp  # noqa: E402


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--catalog", help=".lrcat to pull previews + metadata from")
    ap.add_argument("--previews", nargs="*", help="explicit preview image paths (alternative)")
    ap.add_argument("--out-dir", default="data/editor/xmp")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--write-wb", action="store_true", help="also write temp/tint (default: defer to WB V4)")
    a = ap.parse_args()

    _log(f"loading editor {a.model}…")
    pred = EditPredictor(a.model, device=a.device)
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []       # (name, preview_path, meta)
    if a.catalog:
        from app.training.admin_train import _gather_jobs, _meta_of
        for rec, sp in _gather_jobs([a.catalog])[: a.limit or None]:
            from tempfile import mkdtemp
            import cv2
            from app.ingest.smart_preview_source import decode_to_jpeg
            jpg = Path(mkdtemp()) / f"{rec.basename}.jpg"
            if decode_to_jpeg(sp, jpg, max_px=512):
                jobs.append((rec.basename, str(jpg), _meta_of(rec)))
    else:
        for p in (a.previews or [])[: a.limit or None]:
            jobs.append((Path(p).stem, p, None))
    if not jobs:
        _log("no inputs"); return 1

    _log(f"predicting {len(jobs)} frames (batched)…")
    dicts = pred.predict_batch([j[1] for j in jobs], [j[2] for j in jobs],
                               skip_wb=not a.write_wb)
    written = 0
    for (name, _, _), d in zip(jobs, dicts):
        if d is None:
            continue
        write_develop_xmp(str(out_dir / f"{name}.xmp"), d, skip_wb=not a.write_wb)
        written += 1
    _log(f"wrote {written} XMP sidecars -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
