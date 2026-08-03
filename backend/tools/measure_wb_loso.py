"""Held-out WB measurement — does camera-awareness actually cut the temperature error,
and what blend weight should the resolver use?

Leave-one-catalog-out: train on kishor 1+2, evaluate on kishor 3 (held out). NEVER touches
the production model (fits in-memory via HeteroscedasticRidge.fit). Two models on the SAME
held-out split, from ONE decode pass:
  - camera-BLIND (v1): the first 48 image columns only — what shipped before.
  - camera-AWARE (v2): full 92-dim (image + camera one-hot + lens + scalars).

We measure the delta error directly (temp_delta = photographer_temp - as_shot), which is
anchor-independent, and find the resolver blend weight w in [0,1] that minimises the
held-out error for  resolved = w * model_pred  (w=1 full model, w=0 fall back to as-shot).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.training.admin_train import (_build_registries, _decode_samples,  # noqa: E402
                                      _gather_jobs)
from app.training.develop_params import TARGET_NAMES  # noqa: E402
from app.training.features import SCHEMA_V2, FeatureSchema  # noqa: E402
from app.training.regressor_numpy import HeteroscedasticRidge  # noqa: E402
from app.wb import benchmark as B  # noqa: E402

# The baseline every later WB change is judged against. Lives beside the app data so a
# rebuild of the repo doesn't silently discard the number we promised to beat.
BASELINE_PATH = Path(__file__).resolve().parents[1] / "data" / "wb_baseline.json"

BASE = "/Volumes/Work/aftershoot training catalog/kishor"
TRAIN = [f"{BASE}/kishor test 1/kishor test 1.lrcat",
         f"{BASE}/kishor test 2/kishor test 2.lrcat"]
HELD = [f"{BASE}/kishor test 3/kishor test 3.lrcat"]

N_TRAIN = 6000      # subsample for a ~tractable decode; plenty for a stable fit
N_HELD = 2500

TI = TARGET_NAMES.index("temp_delta")
NI = TARGET_NAMES.index("tint_delta")


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _subsample(jobs, n, seed=0):
    if len(jobs) <= n:
        return jobs
    idx = np.random.default_rng(seed).choice(len(jobs), size=n, replace=False)
    return [jobs[i] for i in idx]


def _best_weight(pred, actual):
    """w in [0,1] minimising median|w*pred - actual|, and that error."""
    ws = np.linspace(0.0, 1.0, 51)
    errs = [float(np.median(np.abs(w * pred - actual))) for w in ws]
    j = int(np.argmin(errs))
    return float(ws[j]), errs[j]


def main() -> int:
    t0 = time.time()
    _log("gathering training jobs (kishor 1+2)…")
    train_jobs = _gather_jobs(TRAIN)
    train_jobs = _subsample(train_jobs, N_TRAIN)
    _log(f"gathering held-out jobs (kishor 3)…")
    held_jobs = _subsample(_gather_jobs(HELD), N_HELD, seed=1)

    # Registry from the TRAINING catalogs only — the held-out set must be encoded with the
    # SAME slots (a body only in kishor 3 correctly encodes to all-zeros = "unknown").
    cam_reg, lens_reg = _build_registries(train_jobs)
    schema = FeatureSchema(version=SCHEMA_V2, use_lens=False,
                           camera_slots=cam_reg.slots, lens_slots=lens_reg.slots,
                           n_camera_slots=cam_reg.width, n_lens_slots=lens_reg.width)
    _log(f"schema v{schema.version} dim {schema.dim} ({len(cam_reg.slots)} cameras)")

    _log(f"decoding {len(train_jobs)} train samples…")
    tr = _decode_samples(train_jobs, schema=schema)
    _log(f"decoding {len(held_jobs)} held-out samples…")
    hd = _decode_samples(held_jobs, schema=schema)
    _log(f"decoded train={len(tr)} held={len(hd)}")

    Xtr = np.stack([s.features for s in tr])
    Xhd = np.stack([s.features for s in hd])
    Ytr = np.array([[s.values.get("temp_delta", 0.0), s.values.get("tint_delta", 0.0)]
                    for s in tr])
    temp_true = np.array([s.values.get("temp_delta", 0.0) for s in hd])
    tint_true = np.array([s.values.get("tint_delta", 0.0) for s in hd])

    # camera-BLIND (first 48 image columns) vs camera-AWARE (full)
    blind = HeteroscedasticRidge(l2=5.0).fit(Xtr[:, :48], Ytr)
    aware = HeteroscedasticRidge(l2=5.0).fit(Xtr, Ytr)
    pb, _ = blind.predict(Xhd[:, :48])
    pa, _ = aware.predict(Xhd)

    def med(a):
        return float(np.median(np.abs(a)))

    print("\n================ HELD-OUT WB (kishor 3, n=%d) ================" % len(hd))
    print(f"{'':22}{'median |temp err| K':>22}{'median |tint err|':>20}")
    print(f"{'as-shot (predict 0)':22}{med(temp_true):>22.0f}{med(tint_true):>20.2f}")
    print(f"{'camera-BLIND (v1)':22}{med(pb[:,0]-temp_true):>22.0f}{med(pb[:,1]-tint_true):>20.2f}")
    print(f"{'camera-AWARE (v2)':22}{med(pa[:,0]-temp_true):>22.0f}{med(pa[:,1]-tint_true):>20.2f}")

    wt, et = _best_weight(pa[:, 0], temp_true)
    wn, en = _best_weight(pa[:, 1], tint_true)
    print("\n---- optimal resolver blend weights (camera-aware) ----")
    print(f"  MODEL_TEMP_WEIGHT ≈ {wt:.2f}  -> held-out median |temp err| {et:.0f} K")
    print(f"  MODEL_TINT_WEIGHT ≈ {wn:.2f}  -> held-out median |tint err| {en:.2f}")
    print(f"\n(prior noise floor ~82K; old shipped median ~627K)")

    # ---- Step 16 report: the full metric set, sliced, plus the baseline gate ----------
    # The camera-aware model AT ITS SHIPPING BLEND is what the resolver actually applies,
    # so that — not the raw unblended prediction — is the thing worth recording.
    cameras = [s.camera or "unknown" for s in hd]
    as_shot = [s.as_shot_temp for s in hd]
    _, var = aware.predict(Xhd)
    # `predict` returns VARIANCE. Reporting it as sigma made the calibration section read
    # "sigma 40,710" against a ~400 K error and look three orders of magnitude broken,
    # when sqrt(40,710) = 202 K is merely under-confident. Take the root.
    temp_sigma = np.sqrt(np.maximum(np.asarray(var)[:, 0], 0.0)) \
        if np.ndim(var) == 2 else None

    variants = [
        ("as-shot anchor (no model)", np.zeros_like(temp_true), np.zeros_like(tint_true), None),
        ("camera-BLIND v1", pb[:, 0], pb[:, 1], None),
        ("camera-AWARE v2", pa[:, 0], pa[:, 1], temp_sigma),
        (f"camera-AWARE v2 @ blend w={wt:.2f}/{wn:.2f}",
         pa[:, 0] * wt, pa[:, 1] * wn, temp_sigma),
    ]
    shipping = None
    print()
    for label, tp, np_, sg in variants:
        res = B.evaluate(tp, temp_true, np_, tint_true, cameras=cameras,
                         as_shot_temps=as_shot, temp_sigma=sg, label=label)
        if sg is not None and "blend" in label:
            shipping = res
        print(B.format_report(res))
        print()

    if shipping is not None:
        prev = B.load_baseline(BASELINE_PATH)
        cmp = B.regression_report(shipping, prev)
        print("---- baseline gate ----")
        print(f"  {cmp['verdict']}")
        if not prev:
            B.save_baseline(BASELINE_PATH, shipping)
            print(f"  baseline written -> {BASELINE_PATH}")
        elif "--update-baseline" in sys.argv:
            B.save_baseline(BASELINE_PATH, shipping)
            print(f"  baseline UPDATED -> {BASELINE_PATH}")
        else:
            print("  (re-run with --update-baseline to overwrite)")

    _log(f"DONE in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
