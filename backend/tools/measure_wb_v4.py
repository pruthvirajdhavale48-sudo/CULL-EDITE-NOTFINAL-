"""V4 white-balance A/B — MLP vs Ridge on the SAME held-out shoot (project law).

Leave-one-catalog-out: train on kishor 1+2, evaluate on kishor 3 (held out). Builds the V4
feature set ONCE, then fits both models on the identical split so the ONLY variable is the
model (Task 1) — plus the richer V4 feature set vs. the V2 baseline (Task 2). Nothing here
touches the shipping resolver; it prints measured numbers and a verdict.

Decision rule (this project's law): the MLP replaces Ridge in production ONLY if it beats it
on held-out temperature error. Otherwise it stays a parallel system. We also print the
standing V2 baseline so the feature expansion is judged too.

Run:  python tools/measure_wb_v4.py [n_train] [n_held]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.wb.v4 import (FeatureConfig, FeatureGroups, TrainConfig, build_dataset,  # noqa: E402
                       make_model, wb_metrics, format_metrics)
from app.wb.v4.dataset import _build_registries, _gather_jobs, _subsample  # noqa: E402
from app.wb.v4.importance import format_importance, permutation_importance  # noqa: E402
from app.training.features import SCHEMA_V2, FeatureSchema  # noqa: E402
from app.training.regressor_numpy import HeteroscedasticRidge  # noqa: E402


def _cap(v):
    """argv value -> subsample cap; 0 / 'full' means the whole catalog."""
    if v in (None, "full", "0", 0):
        return None
    return int(v)


BASE = "/Volumes/Work/aftershoot training catalog/kishor"
TRAIN = [f"{BASE}/kishor test 1/kishor test 1.lrcat", f"{BASE}/kishor test 2/kishor test 2.lrcat"]
HELD = [f"{BASE}/kishor test 3/kishor test 3.lrcat"]
N_TRAIN = _cap(sys.argv[1]) if len(sys.argv) > 1 else 2500
N_HELD = _cap(sys.argv[2]) if len(sys.argv) > 2 else 1200


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    t0 = time.time()
    fcfg = FeatureConfig(groups=FeatureGroups(), hist_bins=12)

    # Registries + a V2 schema up front, so the SAME decode yields BOTH the V4 vector and the
    # legacy V2 vector — the V4-vs-V2 comparison is then airtight on one identical split.
    train_jobs = _subsample(_gather_jobs(TRAIN), N_TRAIN, seed=0)
    cam_reg, lens_reg = _build_registries(train_jobs)
    v2_schema = FeatureSchema(version=SCHEMA_V2, use_lens=False,
                              camera_slots=cam_reg.slots, lens_slots=lens_reg.slots,
                              n_camera_slots=cam_reg.width, n_lens_slots=lens_reg.width)

    _log(f"building V4 train dataset (kishor 1+2, limit {N_TRAIN})…")
    tr = build_dataset(TRAIN, fcfg, cam_reg=cam_reg, lens_reg=lens_reg, limit=N_TRAIN, seed=0,
                       v2_schema=v2_schema,
                       progress_cb=lambda d, t: _log(f"  train {d}/{t}") if d % 1000 == 0 else None)
    _log(f"building V4 held-out dataset (kishor 3, limit {N_HELD})…")
    hd = build_dataset(HELD, fcfg, cam_reg=cam_reg, lens_reg=lens_reg, limit=N_HELD, seed=1,
                       v2_schema=v2_schema,
                       progress_cb=lambda d, t: _log(f"  held {d}/{t}") if d % 1000 == 0 else None)
    _log(f"decoded train={len(tr)} held={len(hd)} · V4 {len(tr.feature_names)} feats "
         f"/ V2 {v2_schema.dim} feats · {len(tr.cam_reg.slots)} cameras")
    if len(tr) < 50 or len(hd) < 20:
        _log("too few samples — is the catalog mounted?")
        return 1

    train_rows, val_rows = tr.split_by_cluster(val_frac=0.15, seed=7)
    X_tr, Y_tr = tr.X(train_rows), tr.Y(train_rows)
    X_val, Y_val = tr.X(val_rows), tr.Y(val_rows)
    X_hd, Y_hd = hd.X(), hd.Y()

    results = {}
    for mt in ("ridge", "mlp"):
        tcfg = TrainConfig(model_type=mt, max_epochs=400, patience=25,
                           batch_size=256, device="auto", seed=1234)
        _log(f"fitting V4 {mt}…")
        model = make_model(tr.feature_names, fcfg, tcfg)
        model.fit(X_tr, Y_tr, X_val, Y_val)
        pred = model.predict(X_hd)
        m = wb_metrics(pred[:, 0], Y_hd[:, 0], pred[:, 1], Y_hd[:, 1])
        results[mt] = m
        print("\n" + format_metrics(m, label=f"V4 {mt} · held-out kishor 3"))

    # ---- V2-features arm on the IDENTICAL split (airtight vs-V2) ----------------------
    _log("fitting V2 Ridge (legacy 48-dim + camera, same split)…")
    V2tr, V2hd = tr.V2X(), hd.V2X()
    v2ridge = HeteroscedasticRidge(l2=5.0).fit(V2tr, tr.Y())
    pv2, _ = v2ridge.predict(V2hd)
    v2m = wb_metrics(pv2[:, 0], Y_hd[:, 0], pv2[:, 1], Y_hd[:, 1])
    results["v2_ridge"] = v2m
    print("\n" + format_metrics(v2m, label="V2 Ridge (legacy features) · held-out kishor 3"))

    # ---- comparison + verdict --------------------------------------------------------
    rt, mt_ = results["ridge"].temp["median"], results["mlp"].temp["median"]
    rn, mn = results["ridge"].tint["median"], results["mlp"].tint["median"]
    v2t, v2n = v2m.temp["median"], v2m.tint["median"]
    print("\n============ V4 A/B — held-out kishor 3 (n=%d) ============" % len(hd))
    print(f"{'model':30}{'median |temp err| K':>20}{'median |tint err|':>20}")
    print(f"{'V2 Ridge (same split)':30}{v2t:>20.0f}{v2n:>20.2f}")
    print(f"{'V4 Ridge':30}{rt:>20.0f}{rn:>20.2f}")
    print(f"{'V4 MLP':30}{mt_:>20.0f}{mn:>20.2f}")
    d_temp = rt - mt_                       # positive = MLP better than V4-Ridge
    d_tint = rn - mn
    d_v2 = v2t - mt_                        # positive = V4-MLP better than V2-Ridge (airtight now)
    d_v2n = v2n - mn
    print(f"{'Δ MLP vs V4-Ridge':30}{d_temp:>+20.0f}{d_tint:>+20.2f}   (positive = MLP better)")
    print(f"{'Δ MLP vs V2-Ridge (airtight)':30}{d_v2:>+20.0f}{d_v2n:>+20.2f}")

    print("\n---- verdict ----")
    beats_ridge = d_temp >= 10.0 and d_tint >= -0.2
    beats_v2 = d_v2 >= 10.0 and d_v2n >= -0.2
    if beats_ridge and beats_v2:
        print(f"  ✅ V4 MLP beats BOTH V4-Ridge (Δ{d_temp:+.0f}K) and V2-Ridge on the same split (Δ{d_v2:+.0f}K).")
        print("     Beats the benchmark airtight — wire behind a resolver flag & re-measure end-to-end.")
    elif beats_v2:
        print(f"  ◐ V4 MLP beats V2-Ridge (Δ{d_v2:+.0f}K) but not V4-Ridge (Δ{d_temp:+.0f}K) — the WIN is the features.")
    elif beats_ridge:
        print(f"  ◐ V4 MLP beats V4-Ridge (Δ{d_temp:+.0f}K) but NOT V2-Ridge (Δ{d_v2:+.0f}K). Ship nothing.")
    else:
        print(f"  ❌ V4 MLP does NOT beat the baselines (vs V4-Ridge Δ{d_temp:+.0f}K, vs V2 Δ{d_v2:+.0f}K). KEEP V2.")
    print(f"  (n_train={N_TRAIN or 'FULL'} n_held={N_HELD or 'FULL'}.)")

    # ---- what the model leaned on (Task 5) -------------------------------------------
    best = make_model(tr.feature_names, fcfg,
                      TrainConfig(model_type="ridge"))
    best.fit(X_tr, Y_tr)
    imp = permutation_importance(best, X_hd, Y_hd, tr.feature_names, target="temp", n_repeats=3)
    print("\n" + format_importance(imp, n=15))

    _log(f"DONE in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
