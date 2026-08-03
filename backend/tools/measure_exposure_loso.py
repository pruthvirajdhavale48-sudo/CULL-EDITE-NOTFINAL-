"""Exposure only — 3-fold leave-one-catalog-out across kishor 1/2/3.

WHY THIS AND NOT THE SINGLE-FOLD TOOL. `measure_exposure.py` trains on kishor 1+2 and holds
out kishor 3, and that is what chose `EXPOSURE_MODEL_WEIGHT = 0.9`. A weight picked on ONE
held-out catalog can be fitted to that catalog's quirks — the honest check is whether the
same weight wins when a DIFFERENT catalog is held out. So each catalog takes a turn as the
held-out set and the weight curve is reported per fold.

Kishor 1/2/3 are the photographer's main body of work and the model's actual training set,
so this is the measurement that decides the shipped configuration.

Everything is exposure; WB is measured separately by `measure_wb_loso.py`.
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
CATS = {i: f"{BASE}/kishor test {i}/kishor test {i}.lrcat" for i in (1, 2, 3)}
N_TRAIN, N_HELD = 6000, 2000
EI = TARGET_NAMES.index("exposure")
BASELINE_PATH = Path(__file__).resolve().parents[1] / "data" / "exposure_baseline.json"


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _subsample(jobs, n, seed=0):
    if len(jobs) <= n:
        return jobs
    idx = np.random.default_rng(seed).choice(len(jobs), size=n, replace=False)
    return [jobs[i] for i in idx]


def auto_ev_for(jobs):
    """Needs PIXELS — the feature cache holds the 48-dim vector, not the image. Threaded
    the same way training now is (measured 4.2x)."""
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


def run_fold(held_id: int):
    train_ids = [i for i in CATS if i != held_id]
    train_jobs = _subsample(_gather_jobs([CATS[i] for i in train_ids]), N_TRAIN)
    held_jobs = _subsample(_gather_jobs([CATS[held_id]]), N_HELD, seed=held_id)

    cam_reg, lens_reg = _build_registries(train_jobs)
    schema = FeatureSchema(version=SCHEMA_V2, use_lens=False,
                           camera_slots=cam_reg.slots, lens_slots=lens_reg.slots,
                           n_camera_slots=cam_reg.width, n_lens_slots=lens_reg.width)
    tr = _decode_samples(train_jobs, schema=schema)
    hd = _decode_samples(held_jobs, schema=schema)

    auto = auto_ev_for(held_jobs)
    idx = {rec.basename: i for i, (rec, _sp) in enumerate(held_jobs)}
    hd = [s for s in hd if s.basename in idx]
    auto = np.asarray([auto[idx[s.basename]] for s in hd], dtype=float)

    Xtr = np.stack([s.features for s in tr])
    Xhd = np.stack([s.features for s in hd])
    Ytr = np.array([[s.values.get(n, 0.0) for n in TARGET_NAMES] for s in tr])
    truth = np.array([s.values.get("exposure", 0.0) for s in hd])

    model = HeteroscedasticRidge(l2=5.0).fit(Xtr, Ytr)
    pred, _ = model.predict(Xhd)
    ev = pred[:, EI]
    # reproduce the resolver's damping of NEGATIVE predictions
    ev_prod = np.where(ev >= 0, ev, ev * 0.35)

    ws = np.linspace(0.0, 1.0, 51)
    errs = np.array([float(np.median(np.abs((auto * (1 - w) + ev_prod * w) - truth)))
                     for w in ws])
    return {
        "held": held_id, "n": len(hd),
        "auto": auto, "model": ev_prod, "truth": truth,
        "ws": ws, "errs": errs,
        "best_w": float(ws[int(np.argmin(errs))]),
        "cameras": [s.camera or "unknown" for s in hd],
        "as_shot": [s.as_shot_temp for s in hd],
    }


def main() -> int:
    t0 = time.time()
    folds = []
    for h in (1, 2, 3):
        _log(f"fold: holding out kishor {h}…")
        f = run_fold(h)
        folds.append(f)
        _log(f"  n={f['n']}  best W={f['best_w']:.2f}  "
             f"median@0.15={f['errs'][np.argmin(np.abs(f['ws']-0.15))]:.3f}  "
             f"median@0.90={f['errs'][np.argmin(np.abs(f['ws']-0.90))]:.3f}")

    print("\n============ EXPOSURE — blend weight per fold (median |err| EV) ============")
    print(f"{'W':<8}" + "".join(f"{'held '+str(f['held']):>12}" for f in folds) + f"{'mean':>12}")
    for w in (0.0, 0.15, 0.5, 0.7, 0.85, 0.90, 1.0):
        row = [f["errs"][int(np.argmin(np.abs(f["ws"] - w)))] for f in folds]
        mark = "  <- shipped" if abs(w - 0.90) < 1e-9 else ("  <- old default" if abs(w - 0.15) < 1e-9 else "")
        print(f"{w:<8.2f}" + "".join(f"{v:>12.3f}" for v in row)
              + f"{np.mean(row):>12.3f}{mark}")
    print("\nbest W per fold: " + ", ".join(f"kishor {f['held']} -> {f['best_w']:.2f}" for f in folds))

    # Pooled Step-9 report at the shipped weight vs the old default.
    print("\n============ POOLED ACROSS ALL THREE FOLDS ============")
    results = []
    for label, w in (("old default W=0.15", 0.15), ("shipped W=0.90", 0.90),
                     ("auto only W=0", 0.0), ("model only W=1", 1.0)):
        p = np.concatenate([f["auto"] * (1 - w) + f["model"] * w for f in folds])
        t = np.concatenate([f["truth"] for f in folds])
        cams = sum([f["cameras"] for f in folds], [])
        ash = sum([list(f["as_shot"]) for f in folds], [])
        res = B.evaluate_exposure(p, t, cameras=cams, as_shot_temps=ash, label=label)
        results.append(res)
    print(f"{'config':<22}{'median EV':>11}{'MAE':>8}{'RMSE':>8}{'±0.10':>8}{'±0.20':>8}{'±0.30':>8}")
    for r in results:
        w = r["within"]
        print(f"{r['label']:<22}{r['median_abs_ev']:>11.3f}{r['mae']:>8.3f}{r['rmse']:>8.3f}"
              f"{w['pm0.10']*100:>7.1f}%{w['pm0.20']*100:>7.1f}%{w['pm0.30']*100:>7.1f}%")

    old = next(r for r in results if "0.15" in r["label"])
    new = next(r for r in results if "0.90" in r["label"])
    d_med = new["median_abs_ev"] - old["median_abs_ev"]
    d_mae = new["mae"] - old["mae"]
    d_p20 = new["within"]["pm0.20"] - old["within"]["pm0.20"]
    print(f"\nshipped vs old default:  median {d_med:+.3f} EV   MAE {d_mae:+.3f}   "
          f"±0.20 {d_p20*100:+.1f}pp")
    print("STEP-12 GATE:", "PASS" if (d_med < 0 and d_mae < 0 and d_p20 > 0) else "FAIL")

    print("\n" + B.format_exposure_report(new))
    if "--update-baseline" in sys.argv:
        B.save_baseline(BASELINE_PATH, new)
        print(f"\nbaseline UPDATED -> {BASELINE_PATH}")
    _log(f"DONE in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
