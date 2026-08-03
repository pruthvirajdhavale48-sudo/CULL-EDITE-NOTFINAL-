"""Evaluate a trained editor on held-out catalog(s) and write a benchmark report.

    python tools/editor_evaluate.py --model data/editor/run1/model.pt \
        --catalogs HELD.lrcat --limit 2000 --out data/editor/run1/held_benchmark.json

Reports MAE/RMSE/R²/slider-accuracy/colour/histogram vs. the photographer's own edits, and
against the mean-recipe baseline. (Point an Imagen/Aftershoot export at the same held set to
compare head-to-head — same metrics, same frames.)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from editor.config import EDITOR_ROOT  # noqa: E402
from editor.dataset import build_dataset  # noqa: E402
from editor.evaluation import benchmark, format_benchmark  # noqa: E402
from editor.evaluation.benchmark import save_report  # noqa: E402
from editor.pipeline import EditorModel  # noqa: E402


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--catalogs", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    _log(f"loading editor {a.model}…")
    model = EditorModel.load(Path(a.model))
    _log(f"building held-out dataset (encoded with the model's own registries)…")
    ds = build_dataset(a.catalogs, model.cfg, cam_reg=model.cam_reg, lens_reg=model.lens_reg,
                       limit=a.limit, seed=99, cache_dir=EDITOR_ROOT / "cache", device=a.device,
                       progress_cb=lambda d, t: _log(f"  featurised {d}/{t}") if d % 200 == 0 else None)
    if len(ds) < 8:
        _log("too few samples"); return 1
    rep = benchmark(model, ds.samples)
    print("\n" + format_benchmark(rep))
    out = Path(a.out) if a.out else Path(a.model).parent / "held_benchmark.json"
    save_report(rep, out)
    _log(f"report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
