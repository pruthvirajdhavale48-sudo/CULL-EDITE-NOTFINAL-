"""wb_x10 CLI (spec §12) — the ONE entry point to measure wb_x10 against WB V4.

    # train on two catalogs, hold out a third, print the verdict:
    python -m wb_x10.cli benchmark \
        --train A.lrcat B.lrcat --test C.lrcat --out data/wb_x10/run1 --limit 4000

    # predict WB for a folder of RAWs with a trained checkpoint:
    python -m wb_x10.cli predict --model data/wb_x10/run1/wb_x10.pt --folder /path/to/raws

Nothing here enables wb_x10 as production WB — it only measures. Graduation is gated on beating V4.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _setup_log() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        datefmt="%H:%M:%S")


def cmd_benchmark(a) -> int:
    from .config import X10Config
    from .evaluation.benchmark import run_benchmark
    cfg = X10Config()
    if a.no_dinov2:
        cfg.encoder.use_dinov2 = False
    if a.no_siglip2:
        cfg.encoder.use_siglip2 = False
    if a.epochs:
        cfg.train.max_epochs = a.epochs
    if a.separate_heads:
        cfg.model.separate_heads = True
    if a.mired:
        cfg.target_space = "mired"
    if a.mired_residual:
        cfg.target_space = "mired_residual"
    res = run_benchmark(a.train, a.test, cfg=cfg, limit=a.limit, test_limit=a.test_limit,
                        device=a.device, out_dir=Path(a.out) if a.out else None,
                        v4_temp_median=a.v4_temp_median, sample_per_catalog=a.sample,
                        progress_cb=lambda d, t: print(f"\r  decoded {d}/{t}", end="", flush=True))
    print("\n" + res.report())
    return 0 if res.beats_v4 else 2        # non-zero when it does NOT beat V4 (CI-friendly gate)


def cmd_predict(a) -> int:
    from .inference.batch_predict import predict_folder
    out = predict_folder(Path(a.model), Path(a.folder), as_shot_temp=a.as_shot_temp,
                         device=a.device)
    for name, r in out.items():
        print(f"{name:40s} {r.as_dict()}")
    print(f"\n{len(out)} frames predicted")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("wb_x10")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("benchmark", help="train + measure wb_x10 against WB V4 (source of truth)")
    b.add_argument("--train", nargs="+", required=True)
    b.add_argument("--test", nargs="+", required=True)
    b.add_argument("--out", default=None)
    b.add_argument("--limit", type=int, default=None)
    b.add_argument("--test-limit", type=int, default=None)
    b.add_argument("--sample", type=int, default=None,
                   help="FAST: embed only N random frames per catalog (directional answer in hours)")
    b.add_argument("--epochs", type=int, default=None)
    b.add_argument("--device", default="auto")
    b.add_argument("--v4-temp-median", type=float, default=325.0,
                   help="V4 held-out temp median (K) to beat")
    b.add_argument("--no-dinov2", action="store_true", help="ablate DINOv2 (measured WB regressor)")
    b.add_argument("--no-siglip2", action="store_true", help="ablate SigLIP2")
    b.add_argument("--separate-heads", action="store_true",
                   help="two regression heads (Temp, Tint) instead of one shared linear")
    b.add_argument("--mired", action="store_true",
                   help="regress in mired space (spec F1) — perceptually uniform, anti-collapse")
    b.add_argument("--mired-residual", action="store_true",
                   help="mired DELTA from as-shot — perceptual uniformity + as-shot anchor (balanced)")
    b.set_defaults(func=cmd_benchmark)

    pr = sub.add_parser("predict", help="predict WB for a folder of RAWs with a checkpoint")
    pr.add_argument("--model", required=True)
    pr.add_argument("--folder", required=True)
    pr.add_argument("--as-shot-temp", type=float, default=5500.0)
    pr.add_argument("--device", default="auto")
    pr.set_defaults(func=cmd_predict)
    return p


def main(argv=None) -> int:
    _setup_log()
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
