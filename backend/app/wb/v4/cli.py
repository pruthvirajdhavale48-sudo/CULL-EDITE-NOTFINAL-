"""V4 CLI (Task 7).

    # train an MLP on two catalogs, hold out a third, write checkpoint + metrics + plots:
    python -m app.wb.v4.cli train \
        --catalogs A.lrcat B.lrcat --test-catalogs C.lrcat --model mlp --out data/wb_v4/run1

    # the legacy linear baseline, same data, same reports:
    python -m app.wb.v4.cli train --catalogs A.lrcat B.lrcat --model ridge --out data/wb_v4/ridge

    # score / explain a saved checkpoint:
    python -m app.wb.v4.cli eval       --model-path run1/model.pt --test-catalogs C.lrcat
    python -m app.wb.v4.cli importance --model-path run1/model.pt --test-catalogs C.lrcat

Feature groups are toggled with --no-<group> (metadata / histograms / illuminant / faces /
neutral / scene), so the same CLI runs the Task-6 ablations.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .config import FeatureConfig, FeatureGroups, TrainConfig, V4_ROOT
from .dataset import build_dataset
from .importance import (format_importance, integrated_gradients,
                         permutation_importance, shap_importance)
from .metrics import (format_metrics, plot_comparison, plot_error_hist, wb_metrics)
from .model import WBMLPModel, WBRidgeModel, make_model


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _feature_cfg(a) -> FeatureConfig:
    g = FeatureGroups(
        use_metadata=not a.no_metadata, use_histograms=not a.no_histograms,
        use_illuminant=not a.no_illuminant, use_faces=not a.no_faces,
        use_neutral_detector=not a.no_neutral, use_scene_brightness=not a.no_scene)
    return FeatureConfig(groups=g, hist_bins=a.hist_bins, include_lens=a.include_lens)


def _train_cfg(a) -> TrainConfig:
    return TrainConfig(model_type=a.model, lr=a.lr, weight_decay=a.weight_decay,
                       batch_size=a.batch_size, max_epochs=a.epochs, patience=a.patience,
                       val_frac=a.val_frac, seed=a.seed, device=a.device,
                       ridge_l2=a.ridge_l2)


def _load_model(path: Path):
    path = Path(path)
    return WBRidgeModel.load(path) if path.suffix == ".npz" else WBMLPModel.load(path)


def cmd_train(a) -> int:
    out = Path(a.out or (V4_ROOT / f"run_{int(time.time())}"))
    out.mkdir(parents=True, exist_ok=True)
    fcfg, tcfg = _feature_cfg(a), _train_cfg(a)

    _log(f"building training dataset ({len(a.catalogs)} catalog(s))…")
    ds = build_dataset(a.catalogs, fcfg, limit=a.limit, seed=a.seed,
                       progress_cb=lambda d, t: _log(f"  decoded {d}/{t}") if d % 500 == 0 else None)
    _log(f"train dataset: {len(ds)} samples · {len(ds.feature_names)} features "
         f"· {len(ds.cam_reg.slots)} cameras")
    if len(ds) < 10:
        _log("too few samples decoded — check the catalog paths / smart previews")
        return 1

    train_rows, val_rows = ds.split_by_cluster(tcfg.val_frac, tcfg.seed)
    X_tr, Y_tr = ds.X(train_rows), ds.Y(train_rows)
    X_val, Y_val = ds.X(val_rows), ds.Y(val_rows)
    _log(f"split: {len(train_rows)} train / {len(val_rows)} val (by shoot cluster)")

    model = make_model(ds.feature_names, fcfg, tcfg)
    _log(f"training model='{tcfg.model_type}' on device='{model.train_cfg.device}'…")
    if isinstance(model, WBMLPModel):
        model.cam_reg, model.lens_reg = ds.cam_reg, ds.lens_reg   # travel in the checkpoint for inference
        model.fit(X_tr, Y_tr, X_val, Y_val, log_dir=out, resume=a.resume)
    else:
        model.fit(X_tr, Y_tr, X_val, Y_val)
    model_path = model.save(out / "model")
    _log(f"saved model -> {model_path}")

    # ---- evaluation on the held-out TEST catalogs (encode with the TRAIN registries) ----
    reports = {}
    if a.test_catalogs:
        _log("building held-out test dataset…")
        test = build_dataset(a.test_catalogs, fcfg, cam_reg=ds.cam_reg, lens_reg=ds.lens_reg,
                             limit=a.test_limit, seed=99)
        Xte, Yte = test.X(), test.Y()
        pred = model.predict(Xte)
        m = wb_metrics(pred[:, 0], Yte[:, 0], pred[:, 1], Yte[:, 1])
        print(format_metrics(m, label=f"{tcfg.model_type} · held-out"))
        reports["test"] = m.to_dict()
        plot_error_hist(pred[:, 0] - Yte[:, 0], pred[:, 1] - Yte[:, 1],
                        out / "test_error_hist.png", label=tcfg.model_type)
        # Feature importance on the held-out set (Task 5).
        if not a.no_importance:
            imp = permutation_importance(model, Xte, Yte, test.feature_names, target="temp",
                                         n_repeats=a.perm_repeats, seed=a.seed)
            print(format_importance(imp, n=a.top_k))
            (out / "importance_temp.json").write_text(json.dumps(imp.ranked[:a.top_k], indent=2))
    # Also score the internal val split for a quick sanity read.
    if len(val_rows):
        pv = model.predict(X_val)
        reports["val"] = wb_metrics(pv[:, 0], Y_val[:, 0], pv[:, 1], Y_val[:, 1]).to_dict()

    (out / "report.json").write_text(json.dumps(
        {"model": tcfg.model_type, "features": len(ds.feature_names),
         "feat_cfg": fcfg.to_dict(), "train_cfg": tcfg.to_dict(), "metrics": reports}, indent=2))
    _log(f"done -> {out}")
    return 0


def cmd_eval(a) -> int:
    model = _load_model(a.model_path)
    fcfg = model.feat_cfg
    test = build_dataset(a.test_catalogs, fcfg, limit=a.test_limit, seed=99)
    Xte, Yte = test.X(), test.Y()
    pred = model.predict(Xte)
    m = wb_metrics(pred[:, 0], Yte[:, 0], pred[:, 1], Yte[:, 1])
    print(format_metrics(m, label=f"{model.kind} · {Path(a.model_path).name}"))
    return 0


def cmd_importance(a) -> int:
    model = _load_model(a.model_path)
    test = build_dataset(a.test_catalogs, model.feat_cfg, limit=a.test_limit, seed=99)
    Xte, Yte = test.X(), test.Y()
    for target in ("temp", "tint"):
        imp = permutation_importance(model, Xte, Yte, test.feature_names, target=target,
                                     n_repeats=a.perm_repeats, seed=a.seed)
        print(format_importance(imp, n=a.top_k))
    ig = integrated_gradients(model, Xte, test.feature_names, target="temp")
    if ig is not None:
        print(format_importance(ig, n=a.top_k))
    sh = shap_importance(model, Xte, test.feature_names, target="temp")
    if sh is not None:
        print(format_importance(sh, n=a.top_k))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="app.wb.v4.cli", description="V4 white-balance system")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common_features(sp):
        sp.add_argument("--no-metadata", action="store_true")
        sp.add_argument("--no-histograms", action="store_true")
        sp.add_argument("--no-illuminant", action="store_true")
        sp.add_argument("--no-faces", action="store_true")
        sp.add_argument("--no-neutral", action="store_true")
        sp.add_argument("--no-scene", action="store_true")
        sp.add_argument("--include-lens", action="store_true")
        sp.add_argument("--hist-bins", type=int, default=12)

    t = sub.add_parser("train", help="train a model and evaluate")
    t.add_argument("--catalogs", nargs="+", required=True)
    t.add_argument("--test-catalogs", nargs="*", default=None)
    t.add_argument("--model", choices=["mlp", "ridge"], default="mlp")
    t.add_argument("--out", default=None)
    t.add_argument("--resume", default=None)
    t.add_argument("--limit", type=int, default=None)
    t.add_argument("--test-limit", type=int, default=None)
    t.add_argument("--epochs", type=int, default=300)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--val-frac", type=float, default=0.2)
    t.add_argument("--seed", type=int, default=1234)
    t.add_argument("--device", default="auto")
    t.add_argument("--ridge-l2", type=float, default=5.0)
    t.add_argument("--perm-repeats", type=int, default=5)
    t.add_argument("--top-k", type=int, default=50)
    t.add_argument("--no-importance", action="store_true")
    common_features(t)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="score a saved checkpoint on catalogs")
    e.add_argument("--model-path", required=True)
    e.add_argument("--test-catalogs", nargs="+", required=True)
    e.add_argument("--test-limit", type=int, default=None)
    e.set_defaults(func=cmd_eval)

    i = sub.add_parser("importance", help="feature importance for a checkpoint")
    i.add_argument("--model-path", required=True)
    i.add_argument("--test-catalogs", nargs="+", required=True)
    i.add_argument("--test-limit", type=int, default=None)
    i.add_argument("--perm-repeats", type=int, default=5)
    i.add_argument("--top-k", type=int, default=50)
    i.add_argument("--seed", type=int, default=1234)
    i.set_defaults(func=cmd_importance)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
