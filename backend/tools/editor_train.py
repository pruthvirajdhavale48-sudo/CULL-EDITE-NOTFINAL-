"""Train the AI edit-learning model (Phase 4 driver).

    python tools/editor_train.py --catalogs A.lrcat B.lrcat --out data/editor/run1
    # fast smoke run without the heavy backbones (handcrafted+metadata only):
    python tools/editor_train.py --catalogs A.lrcat --limit 300 --no-encoders --out /tmp/e1

Splits by shoot cluster, trains the per-attribute regressor, writes checkpoint + curves + a
held-out benchmark. Backbones/features/labels all reuse the existing measured components.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from editor.config import EDITOR_ROOT, EditorConfig, EncoderConfig  # noqa: E402
from editor.dataset import build_dataset  # noqa: E402
from editor.evaluation import benchmark, format_benchmark  # noqa: E402
from editor.evaluation.benchmark import save_report  # noqa: E402
from editor.pipeline import EditorModel  # noqa: E402


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-encoders", action="store_true", help="skip DINOv2/SigLIP2 (tabular only)")
    ap.add_argument("--w-histogram", type=float, default=0.0)
    ap.add_argument("--w-perceptual", type=float, default=0.0)
    a = ap.parse_args()

    out = Path(a.out or (EDITOR_ROOT / f"run_{int(time.time())}"))
    out.mkdir(parents=True, exist_ok=True)
    cfg = EditorConfig()
    cfg.encoder = EncoderConfig(use_dinov2=not a.no_encoders, use_siglip2=not a.no_encoders)
    cfg.train.max_epochs = a.epochs; cfg.train.patience = a.patience
    cfg.train.batch_size = a.batch_size; cfg.train.lr = a.lr
    cfg.train.val_frac = a.val_frac; cfg.train.device = a.device
    cfg.train.w_histogram = a.w_histogram; cfg.train.w_perceptual = a.w_perceptual

    _log(f"building dataset from {len(a.catalogs)} catalog(s)…")
    ds = build_dataset(a.catalogs, cfg, limit=a.limit, cache_dir=EDITOR_ROOT / "cache",
                       device=a.device,
                       progress_cb=lambda d, t: _log(f"  featurised {d}/{t}") if d % 200 == 0 else None)
    _log(f"dataset: {len(ds)} samples · visual_dim={ds.visual_dim} · tabular={len(ds.tabular_names)} "
         f"· {len(ds.target_names)} sliders · photographers={ds.photographers}")
    if len(ds) < 12:
        _log("too few samples decoded"); return 1

    tr, va = ds.split_by_cluster(cfg.train.val_frac, cfg.train.seed)
    _log(f"split: {len(tr)} train / {len(va)} val (by shoot cluster)")
    model = EditorModel(cfg, ds.target_names, ds.tabular_names, ds.visual_dim,
                        ds.photographers, ds.cam_reg, ds.lens_reg).build()
    _log(f"training on device={cfg.train.device}…")
    hist = model.fit(tr, va, log_dir=out, resume=a.resume)
    mp = model.save(out / "model")
    _log(f"saved -> {mp}  (epochs run: {len(hist['epoch'])})")

    if va:
        rep = benchmark(model, va)
        print("\n" + format_benchmark(rep))
        save_report(rep, out / "benchmark.json")
    (out / "run.json").write_text(json.dumps(
        {"catalogs": a.catalogs, "n": len(ds), "visual_dim": ds.visual_dim,
         "cfg": cfg.to_dict()}, indent=2))
    _log(f"done -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
