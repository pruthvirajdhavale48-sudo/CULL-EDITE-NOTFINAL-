"""V4 END-TO-END WB measurement — does V4's win survive the resolver's downstream?

The raw-prediction A/B (tools/measure_wb_v4.py) showed V4-MLP cuts held-out temp_delta error
23% vs V2. But production never writes the raw prediction: the resolver applies it as a delta
on the anchor, weighted (MODEL_TEMP_WEIGHT), clamped (max_temp_delta_k), cool-damped, then
soft-clamped into a scene-prior band (apply_scene_prior). Historically that scene clamp has
pulled skin-warmed results back cool — exactly the kind of thing that could erase a model win.

This tool replays that EXACT arithmetic (the resolver's own constants + the real classify_scene
/ apply_scene_prior) on held-out kishor 3, for a V2-ridge and the V4-MLP BOTH trained on
kishor 1+2, and scores the FINAL absolute temperature/tint against the photographer's values.
Layer-3 is model-independent (identical for both) so it is omitted; it cannot change the A/B.
Confidence is taken from the V2 ridge and used for BOTH paths, so the scene prior clamps both
identically and the only variable is the model's WB number.

Run:  python tools/measure_wb_v4_endtoend.py [n_train] [n_held]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import SETTINGS  # noqa: E402
from app.training.features import SCHEMA_V2, FeatureSchema  # noqa: E402
from app.training.regressor_numpy import HeteroscedasticRidge  # noqa: E402
from app.wb import benchmark as B  # noqa: E402
from app.wb.prior_clamp import apply_scene_prior  # noqa: E402
from app.wb.resolver import (COOL_DAMP, MAX_COOL_K, MODEL_TEMP_WEIGHT,  # noqa: E402
                             MODEL_TINT_WEIGHT)
from app.wb.scene_classifier import classify_scene  # noqa: E402
from app.wb.v4 import FeatureConfig, FeatureGroups, TrainConfig, build_dataset, make_model  # noqa: E402
from app.wb.v4.dataset import _build_registries, _gather_jobs, _subsample  # noqa: E402

BASE = "/Volumes/Work/aftershoot training catalog/kishor"
TRAIN = [f"{BASE}/kishor test 1/kishor test 1.lrcat", f"{BASE}/kishor test 2/kishor test 2.lrcat"]
HELD = [f"{BASE}/kishor test 3/kishor test 3.lrcat"]


def _cap(v):
    return None if v in (None, "full", "0", 0) else int(v)


N_TRAIN = _cap(sys.argv[1]) if len(sys.argv) > 1 else 8000
N_HELD = _cap(sys.argv[2]) if len(sys.argv) > 2 else 3000
CFG = SETTINGS.wb


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _resolve(as_shot_temp, as_shot_tint, temp_delta, tint_delta, exif, confidence):
    """Replay the resolver's WB application for ONE frame -> final absolute (temp, tint)."""
    # weight + clamp + cool damp (conf-fallback OFF by default, matching production)
    td = float(np.clip(temp_delta * MODEL_TEMP_WEIGHT, -CFG.max_temp_delta_k, CFG.max_temp_delta_k))
    if td < 0:
        td = max(td * COOL_DAMP, -MAX_COOL_K)
    nd = float(np.clip(tint_delta * MODEL_TINT_WEIGHT, -CFG.max_tint_delta, CFG.max_tint_delta))
    resolved_temp = as_shot_temp + td
    resolved_tint = as_shot_tint + nd
    if CFG.scene_priors_enabled:
        scene, _ = classify_scene(exif or {})
        resolved_temp, resolved_tint = apply_scene_prior(
            resolved_temp, resolved_tint, as_shot_temp, as_shot_tint, scene, confidence)
    return resolved_temp, resolved_tint


def main() -> int:
    t0 = time.time()
    fcfg = FeatureConfig(groups=FeatureGroups(), hist_bins=12)

    train_jobs = _subsample(_gather_jobs(TRAIN), N_TRAIN, seed=0)
    cam_reg, lens_reg = _build_registries(train_jobs)
    v2_schema = FeatureSchema(version=SCHEMA_V2, use_lens=False,
                              camera_slots=cam_reg.slots, lens_slots=lens_reg.slots,
                              n_camera_slots=cam_reg.width, n_lens_slots=lens_reg.width)

    _log(f"decoding train (kishor 1+2, {N_TRAIN})…")
    tr = build_dataset(TRAIN, fcfg, cam_reg=cam_reg, lens_reg=lens_reg, limit=N_TRAIN, seed=0,
                       v2_schema=v2_schema,
                       progress_cb=lambda d, t: _log(f"  train {d}/{t}") if d % 1000 == 0 else None)
    _log(f"decoding held-out (kishor 3, {N_HELD})…")
    hd = build_dataset(HELD, fcfg, cam_reg=cam_reg, lens_reg=lens_reg, limit=N_HELD, seed=1,
                       v2_schema=v2_schema,
                       progress_cb=lambda d, t: _log(f"  held {d}/{t}") if d % 1000 == 0 else None)
    _log(f"decoded train={len(tr)} held={len(hd)}")
    if len(tr) < 50 or len(hd) < 20:
        _log("too few samples — is the catalog mounted?")
        return 1

    # Fit both models on kishor 1+2.
    train_rows, val_rows = tr.split_by_cluster(val_frac=0.15, seed=7)
    _log("fitting V2 ridge + V4 mlp…")
    v2 = HeteroscedasticRidge(l2=5.0).fit(tr.V2X(train_rows), tr.Y(train_rows))
    mlp = make_model(tr.feature_names, fcfg,
                     TrainConfig(model_type="mlp", max_epochs=400, patience=25,
                                 batch_size=256, device="auto", seed=1234))
    mlp.fit(tr.X(train_rows), tr.Y(train_rows), tr.X(val_rows), tr.Y(val_rows))

    # Held-out raw predictions + per-frame V2 confidence (used for BOTH scene-prior clamps).
    V2hd = hd.V2X()
    v2_mean, v2_var = v2.predict(V2hd)
    conf = np.clip(1.0 / (1.0 + v2_var.mean(axis=1)), 0.0, 1.0)
    mlp_pred = mlp.predict(hd.X())

    rows = hd.samples
    true_temp = np.array([s.as_shot_temp + s.temp_delta for s in rows])   # photographer absolute
    true_tint = np.array([s.as_shot_tint + s.tint_delta for s in rows])
    as_shot_temp = np.array([s.as_shot_temp for s in rows])

    def run(delta_temp, delta_tint):
        ft, fn = [], []
        for i, s in enumerate(rows):
            a, b = _resolve(s.as_shot_temp, s.as_shot_tint,
                            float(delta_temp[i]), float(delta_tint[i]), s.exif, float(conf[i]))
            ft.append(a); fn.append(b)
        return np.array(ft), np.array(fn)

    # End-to-end: anchor-only (no model), V2 through resolver, V4 through resolver.
    anchor_t, anchor_n = run(np.zeros(len(rows)), np.zeros(len(rows)))
    v2_t, v2_n = run(v2_mean[:, 0], v2_mean[:, 1])
    v4_t, v4_n = run(mlp_pred[:, 0], mlp_pred[:, 1])

    def med(pred, true):
        return float(np.median(np.abs(pred - true)))

    print("\n====== END-TO-END WB through the resolver — held-out kishor 3 (n=%d) ======" % len(rows))
    print(f"{'pipeline':30}{'median |temp err| K':>20}{'median |tint err|':>20}")
    print(f"{'anchor only (no model)':30}{med(anchor_t, true_temp):>20.0f}{med(anchor_n, true_tint):>20.2f}")
    print(f"{'V2 ridge -> resolver':30}{med(v2_t, true_temp):>20.0f}{med(v2_n, true_tint):>20.2f}")
    print(f"{'V4 MLP -> resolver':30}{med(v4_t, true_temp):>20.0f}{med(v4_n, true_tint):>20.2f}")
    d_temp = med(v2_t, true_temp) - med(v4_t, true_temp)
    d_tint = med(v2_n, true_tint) - med(v4_n, true_tint)
    print(f"{'Δ V4 vs V2 (end-to-end)':30}{d_temp:>+20.0f}{d_tint:>+20.2f}   (positive = V4 better)")

    # Full benchmark block on the shipped V4 pipeline (absolute temps).
    cams = hd.cameras()
    print()
    print(B.format_report(B.evaluate(v4_t, true_temp, v4_n, true_tint,
                                     cameras=cams, as_shot_temps=list(as_shot_temp),
                                     label="V4 MLP end-to-end")))

    print("\n---- verdict ----")
    if d_temp >= 10.0 and d_tint >= -0.2:
        print(f"  ✅ V4 SURVIVES the resolver — end-to-end temp {d_temp:+.0f}K, tint {d_tint:+.2f} vs V2.")
        print("     Safe to flip CULLEDIT_WB_V4 on by default after a visual spot-check.")
    else:
        print(f"  ❌ The downstream erased V4's edge (Δtemp {d_temp:+.0f}K, Δtint {d_tint:+.2f}). Keep flag OFF.")
    print(f"  (n_train={N_TRAIN or 'FULL'} n_held={N_HELD or 'FULL'}; "
          f"MODEL_TEMP_WEIGHT={MODEL_TEMP_WEIGHT}, scene_priors={CFG.scene_priors_enabled})")
    _log(f"DONE in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
