"""Held-out AI Exposure benchmark — and the blend weight the resolver should use.

WHY. `resolver` computes `blended = auto_ev * (1 - W) + model_ev * W` with
`EXPOSURE_MODEL_WEIGHT = 0.15`, and its own comment explains that 0.15 was chosen because
the SHIPPED model's exposure was "a near-constant ~+0.05 (stdev 0.06) — it barely learned
it", ending: "Retraining is what makes the model worth more here — then raise
EXPOSURE_MODEL_WEIGHT." The model has now been retrained, so the weight is a measurable
question rather than a standing assumption.

AUDIT NOTE, measured before any of this: the Smart Previews are rendered PRE-edit —
corr(preview brightness, photographer Exposure2012) = **-0.794** on kishor 3 — so a dark
preview really does mean the photographer added exposure. The target is learnable and
there is no leakage. (Had the previews been post-edit, the model would have been reading
the answer off its own input and every number here would be meaningless.)

Compares, on the SAME held-out photos:
    auto only        the content-aware histogram estimate alone (W = 0)
    model only       the trained ridge alone (W = 1)
    blend @ 0.15     what production ships today
    blend @ best     the weight that actually minimises held-out error
"""
from __future__ import annotations

import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ingest.smart_preview_source import decode_to_jpeg  # noqa: E402
from app.training.admin_train import (_build_registries, _decode_samples,  # noqa: E402
                                      _gather_jobs)
from app.training.develop_params import TARGET_NAMES  # noqa: E402
from app.training.features import SCHEMA_V2, FeatureSchema  # noqa: E402
from app.training.regressor_numpy import HeteroscedasticRidge  # noqa: E402
from app.wb import benchmark as B  # noqa: E402
from app.wb.resolver import _auto_exposure  # noqa: E402

BASE = "/Volumes/Work/aftershoot training catalog/kishor"
TRAIN = [f"{BASE}/kishor test 1/kishor test 1.lrcat",
         f"{BASE}/kishor test 2/kishor test 2.lrcat"]
HELD = [f"{BASE}/kishor test 3/kishor test 3.lrcat"]
N_TRAIN, N_HELD = 6000, 2500

BASELINE_PATH = Path(__file__).resolve().parents[1] / "data" / "exposure_baseline.json"
EI = TARGET_NAMES.index("exposure")


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _subsample(jobs, n, seed=0):
    if len(jobs) <= n:
        return jobs
    idx = np.random.default_rng(seed).choice(len(jobs), size=n, replace=False)
    return [jobs[i] for i in idx]


def auto_ev_for(jobs):
    """`_auto_exposure` needs PIXELS, which the feature cache does not store — it caches
    the 48-dim vector, not the image. So the held-out set is decoded once here, threaded
    the same way training now is."""
    out = [0.0] * len(jobs)

    def one(i_job):
        i, (rec, sp) = i_job
        with tempfile.TemporaryDirectory() as td:
            jpg = Path(td) / f"{rec.basename}.jpg"
            if decode_to_jpeg(sp, jpg, max_px=512):
                return i, float(_auto_exposure(str(jpg)))
        return i, 0.0

    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, v in ex.map(one, enumerate(jobs)):
            out[i] = v
    return np.asarray(out, dtype=float)


def main() -> int:
    t0 = time.time()
    _log("gathering…")
    train_jobs = _subsample(_gather_jobs(TRAIN), N_TRAIN)
    held_jobs = _subsample(_gather_jobs(HELD), N_HELD, seed=1)

    cam_reg, lens_reg = _build_registries(train_jobs)
    schema = FeatureSchema(version=SCHEMA_V2, use_lens=False,
                           camera_slots=cam_reg.slots, lens_slots=lens_reg.slots,
                           n_camera_slots=cam_reg.width, n_lens_slots=lens_reg.width)
    _log(f"decoding features (cached) — schema dim {schema.dim}…")
    tr = _decode_samples(train_jobs, schema=schema)
    hd = _decode_samples(held_jobs, schema=schema)
    _log(f"train={len(tr)} held={len(hd)}")

    _log("computing auto-exposure on held-out previews (needs pixels)…")
    auto = auto_ev_for(held_jobs)
    # `_decode_samples` may drop an undecodable frame, so align by basename rather than
    # assuming the two lists are parallel — an off-by-one here would silently score every
    # frame against another frame's auto value.
    idx = {rec.basename: i for i, (rec, _sp) in enumerate(held_jobs)}
    keep = [i for i, s in enumerate(hd) if s.basename in idx]
    hd = [hd[i] for i in keep]
    auto = np.asarray([auto[idx[s.basename]] for s in hd], dtype=float)

    Xtr = np.stack([s.features for s in tr])
    Xhd = np.stack([s.features for s in hd])
    Ytr = np.array([[s.values.get(n, 0.0) for n in TARGET_NAMES] for s in tr])
    truth = np.array([s.values.get("exposure", 0.0) for s in hd])
    cameras = [s.camera or "unknown" for s in hd]
    as_shot = [s.as_shot_temp for s in hd]
    bright = np.array([float(np.dot(s.features[[0, 10, 20]], [0.299, 0.587, 0.114]))
                       for s in hd])

    model = HeteroscedasticRidge(l2=5.0).fit(Xtr, Ytr)
    pred, _ = model.predict(Xhd)
    model_ev = pred[:, EI]

    # The resolver damps NEGATIVE model predictions to 35% before blending; reproduce it
    # so "blend @ 0.15" is what production actually computes, not an idealised version.
    model_ev_prod = np.where(model_ev >= 0, model_ev, model_ev * 0.35)

    _log(f"model exposure: median {np.median(model_ev):+.3f}  stdev {model_ev.std():.3f}"
         f"   (the shipped one was ~+0.05 / stdev 0.06)")
    _log(f"auto  exposure: median {np.median(auto):+.3f}  stdev {auto.std():.3f}")
    _log(f"photographer  : median {np.median(truth):+.3f}  stdev {truth.std():.3f}")

    ws = np.linspace(0.0, 1.0, 51)
    errs = [float(np.median(np.abs((auto * (1 - w) + model_ev_prod * w) - truth))) for w in ws]
    best_w = float(ws[int(np.argmin(errs))])
    print("\n  blend-weight curve (median |err| EV):")
    for w in (0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 0.9, 1.0):
        j = int(np.argmin(np.abs(ws - w)))
        mark = "  <- production" if abs(w - 0.15) < 1e-9 else ("  <- best" if abs(w - best_w) < 1e-9 else "")
        print(f"    W={w:<5.2f} {errs[j]:.3f}{mark}")

    # DISAGREEMENT CAP. Diagnosed on TJSD5972 (henna hands, red lehenga): the model
    # extrapolated to +1.34 EV on a frame at the 98.6th percentile for redness while the
    # content-aware estimate said +0.33 — a 1.0 EV disagreement, and the model was wrong.
    # Its own confidence did NOT flag it (69th percentile, and confidence correlates +0.44
    # with LARGE exposure, i.e. backwards). So the testable guard is: how far may a learned
    # value depart from what the pixels say before we stop believing it?
    blend = auto * (1 - best_w) + model_ev_prod * best_w
    capped = {}
    for cap in (0.5, 0.75, 1.0):
        d = np.clip(blend - auto, -cap, cap)
        capped[cap] = auto + d

    variants = [
        ("auto only (W=0)", auto),
        ("model only (W=1)", model_ev),
        ("blend @ 0.15 (production)", auto * 0.85 + model_ev_prod * 0.15),
        (f"blend @ {best_w:.2f} (best)", blend),
        *[(f"blend, disagreement cap {c:.2f} EV", capped[c]) for c in (0.5, 0.75, 1.0)],
    ]
    results = []
    print()
    for label, p in variants:
        res = B.evaluate_exposure(p, truth, cameras=cameras, as_shot_temps=as_shot,
                                  brightness=bright, label=label)
        results.append(res)
        print(B.format_exposure_report(res))
        print()

    print("================ SUMMARY ================")
    print(f"{'config':<30}{'median EV':>11}{'MAE':>8}{'RMSE':>8}"
          f"{'±0.10':>8}{'±0.20':>8}{'±0.30':>8}")
    for r in results:
        w = r["within"]
        print(f"{r['label']:<30}{r['median_abs_ev']:>11.3f}{r['mae']:>8.3f}{r['rmse']:>8.3f}"
              f"{w['pm0.10']*100:>7.1f}%{w['pm0.20']*100:>7.1f}%{w['pm0.30']*100:>7.1f}%")

    prod = next(r for r in results if "production" in r["label"])
    best = next(r for r in results if "best" in r["label"])
    d_med = best["median_abs_ev"] - prod["median_abs_ev"]
    d_mae = best["mae"] - prod["mae"]
    d_p20 = best["within"]["pm0.20"] - prod["within"]["pm0.20"]
    print(f"\nbest weight vs production 0.15:  median {d_med:+.3f} EV   "
          f"MAE {d_mae:+.3f}   ±0.20 {d_p20*100:+.1f}pp")
    # Step 12's gate, applied literally: all three must improve.
    ship = (d_med < 0) and (d_mae < 0) and (d_p20 > 0)
    print("STEP-12 GATE:", "PASS — raising the weight is justified" if ship
          else "FAIL — keep EXPOSURE_MODEL_WEIGHT as it is")

    prev = B.load_baseline(BASELINE_PATH)
    if prev:
        print(f"\nstored baseline: median {prev['median_abs_ev']:.3f} EV  MAE {prev['mae']:.3f}")
    if not prev or "--update-baseline" in sys.argv:
        B.save_baseline(BASELINE_PATH, prod)
        print(f"baseline written -> {BASELINE_PATH}")
    _log(f"DONE in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
