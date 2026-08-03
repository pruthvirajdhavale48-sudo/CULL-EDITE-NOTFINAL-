"""White-balance benchmark — the number every WB change has to beat.

The upgrade programme's rule is that nothing merges without beating the baseline, which
only works if the baseline is a FILE, not a paragraph in a chat log. So this module owns
the metric definitions, `tools/measure_wb_loso.py` feeds it held-out predictions, and the
result is saved as JSON that a later run can be compared against automatically.

Everything here is pure numpy over (prediction, truth) arrays — no model, no I/O beyond
the explicit save/load — so the metrics are unit-testable without decoding a catalog.

WHY THESE METRICS
  * MEDIAN, not mean. WB error is heavy-tailed: a handful of frames shot under mixed
    light drag a mean around and hide a real improvement in the body of the shoot.
  * ±50/100/200/400 K buckets, because "how often is it close enough to ship" is the
    question a photographer actually asks. ~±100 K is where a Kelvin change stops being
    visible on skin; ±400 K is where it becomes obvious.
  * Camera-wise, because the whole v2 schema exists to fix per-body conversion bias — an
    aggregate median can improve while one body gets worse.
  * Lighting-wise, because the failure modes are lighting-specific (tungsten and mixed
    light are hard; open daylight is easy) and an aggregate hides that too.
  * Confidence calibration, because the resolver's tiering only means something if a
    high-confidence prediction really is more accurate than a low-confidence one.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

# Kelvin thresholds the report buckets on. ±100 K is roughly where a temperature change
# stops being visible on skin; ±400 K is where it is unmistakable.
WITHIN_K = (50, 100, 200, 400)

# Lighting classes derived from the AS-SHOT anchor rather than a classifier. The anchor is
# the camera's own reading of the light, it is present on every frame, and it needs no
# model — so the lighting slice works today instead of waiting on Step 4. Boundaries are
# the conventional ones (tungsten ~2800 K, daylight ~5500 K, shade ~7500 K+).
LIGHTING_BINS: Sequence[tuple] = (
    ("tungsten", 0.0, 3200.0),
    ("warm_led", 3200.0, 4000.0),
    ("fluorescent_cool_led", 4000.0, 5000.0),
    ("daylight", 5000.0, 6000.0),
    ("cloudy", 6000.0, 7500.0),
    ("shade", 7500.0, 1e9),
)


def lighting_class(as_shot_temp: float) -> str:
    """Name the light a frame was shot under, from its as-shot Kelvin."""
    t = float(as_shot_temp)
    for name, lo, hi in LIGHTING_BINS:
        if lo <= t < hi:
            return name
    return "unknown"


def _median_abs(err: np.ndarray) -> float:
    return float(np.median(np.abs(err))) if err.size else float("nan")


def _within(err: np.ndarray, k: float) -> float:
    """Fraction of frames whose absolute error is within k."""
    return float((np.abs(err) <= k).mean()) if err.size else float("nan")


def _slice_stats(err: np.ndarray, labels: Sequence[str], min_n: int = 20) -> Dict[str, dict]:
    """Per-label median error. Groups thinner than `min_n` are reported but flagged —
    dropping them silently would hide a body or a lighting condition we are bad at."""
    out: Dict[str, dict] = {}
    labs = np.asarray(list(labels), dtype=object)
    for name in sorted({str(x) for x in labs}):
        m = labs == name
        e = err[m]
        if not e.size:
            continue
        out[name] = {
            "n": int(e.size),
            "median_abs": _median_abs(e),
            "within_100": _within(e, 100.0),
            "thin": bool(e.size < min_n),
        }
    return out


def confidence_calibration(err: np.ndarray, sigma: np.ndarray,
                           bins: int = 4) -> dict:
    """Does a confident prediction actually land closer?

    Frames are split into `bins` equal-count groups by PREDICTED sigma; for a calibrated
    model the median error rises monotonically across them. We report that curve, whether
    it is monotonic, and the empirical coverage at 1σ/2σ (a well-calibrated Gaussian gives
    ~0.68 / ~0.95). `monotonic` is the honest headline: a model whose confidence does not
    order its own errors cannot be used to gate a fallback.
    """
    err = np.asarray(err, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if err.size == 0 or sigma.size != err.size:
        return {"available": False}
    finite = np.isfinite(sigma) & np.isfinite(err)
    err, sigma = err[finite], sigma[finite]
    if err.size < bins * 5 or float(np.ptp(sigma)) <= 0:
        return {"available": False}

    order = np.argsort(sigma)
    groups = np.array_split(order, bins)
    curve = [
        {"bin": i,
         "sigma_median": float(np.median(sigma[g])),
         "median_abs_err": _median_abs(err[g]),
         "n": int(g.size)}
        for i, g in enumerate(groups)
    ]
    meds = [c["median_abs_err"] for c in curve]
    return {
        "available": True,
        "curve": curve,
        "monotonic": bool(all(b >= a for a, b in zip(meds, meds[1:]))),
        "coverage_1sigma": float((np.abs(err) <= sigma).mean()),
        "coverage_2sigma": float((np.abs(err) <= 2.0 * sigma).mean()),
        # Spearman-style rank correlation between predicted sigma and realised error.
        "rank_corr": float(np.corrcoef(
            np.argsort(np.argsort(sigma)), np.argsort(np.argsort(np.abs(err))))[0, 1]),
    }


def evaluate(temp_pred: Sequence[float], temp_true: Sequence[float],
             tint_pred: Sequence[float], tint_true: Sequence[float],
             cameras: Optional[Sequence[str]] = None,
             as_shot_temps: Optional[Sequence[float]] = None,
             temp_sigma: Optional[Sequence[float]] = None,
             label: str = "model") -> dict:
    """Every Step-16 metric for one predictor, as a plain dict ready to serialise."""
    tp = np.asarray(temp_pred, dtype=float)
    tt = np.asarray(temp_true, dtype=float)
    np_ = np.asarray(tint_pred, dtype=float)
    nt = np.asarray(tint_true, dtype=float)
    terr = tp - tt
    nerr = np_ - nt

    res: dict = {
        "label": label,
        "n": int(terr.size),
        "temp": {
            "median_abs_k": _median_abs(terr),
            "mean_abs_k": float(np.mean(np.abs(terr))) if terr.size else float("nan"),
            "p90_abs_k": float(np.percentile(np.abs(terr), 90)) if terr.size else float("nan"),
            "within": {f"pm{k}": _within(terr, k) for k in WITHIN_K},
        },
        "tint": {
            "median_abs": _median_abs(nerr),
            "p90_abs": float(np.percentile(np.abs(nerr), 90)) if nerr.size else float("nan"),
            "within": {f"pm{k}": _within(nerr, k) for k in (2, 5, 10)},
        },
    }
    if cameras is not None:
        res["by_camera"] = _slice_stats(terr, [str(c) for c in cameras])
    if as_shot_temps is not None:
        res["by_lighting"] = _slice_stats(
            terr, [lighting_class(t) for t in as_shot_temps])
    if temp_sigma is not None:
        res["confidence"] = confidence_calibration(terr, np.asarray(temp_sigma, dtype=float))
    return res


# --- baseline persistence -------------------------------------------------------
# The programme rule is "nothing merges without beating the baseline". That has to be
# mechanical, so the baseline lives on disk and `regression_report` does the comparing.

def save_baseline(path, results: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, indent=2))


def load_baseline(path) -> Optional[dict]:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def regression_report(new: dict, baseline: Optional[dict],
                      tol_k: float = 5.0, tol_tint: float = 0.1) -> dict:
    """Compare a run against the stored baseline.

    `tol_*` is slack for run-to-run noise (subsampling, ordering) so a rerun of the SAME
    code doesn't read as a regression. Anything worse than that is reported as one —
    quietly passing a real regression is the failure mode this exists to prevent.
    """
    if not baseline:
        return {"has_baseline": False, "verdict": "no baseline — this run becomes it"}
    dk = new["temp"]["median_abs_k"] - baseline["temp"]["median_abs_k"]
    dn = new["tint"]["median_abs"] - baseline["tint"]["median_abs"]
    regressed = (dk > tol_k) or (dn > tol_tint)
    improved = (dk < -tol_k) or (dn < -tol_tint)
    return {
        "has_baseline": True,
        "delta_temp_k": float(dk),
        "delta_tint": float(dn),
        "regressed": bool(regressed),
        "improved": bool(improved),
        "verdict": ("REGRESSION — do not merge" if regressed
                    else "improvement" if improved else "no material change"),
    }


def format_report(res: dict, cmp: Optional[dict] = None) -> str:
    """Human-readable block for the terminal. Kept here so the tool and any future CI
    check print the SAME thing."""
    L: List[str] = []
    t, n = res["temp"], res["tint"]
    L.append(f"=== {res['label']}  (n={res['n']}) ===")
    L.append(f"  temperature   median |err| {t['median_abs_k']:>7.0f} K"
             f"   p90 {t['p90_abs_k']:>7.0f} K")
    w = t["within"]
    L.append("  within        " + "  ".join(
        f"±{k}K {w[f'pm{k}']*100:5.1f}%" for k in WITHIN_K))
    L.append(f"  tint          median |err| {n['median_abs']:>7.2f}"
             f"     p90 {n['p90_abs']:>7.2f}")

    if res.get("by_camera"):
        L.append("  --- by camera ---")
        for name, s in sorted(res["by_camera"].items(),
                              key=lambda kv: -kv[1]["median_abs"]):
            flag = "  (thin)" if s["thin"] else ""
            L.append(f"    {name[:30]:<30} n={s['n']:<5} {s['median_abs']:>6.0f} K{flag}")
    if res.get("by_lighting"):
        L.append("  --- by lighting ---")
        for name, s in sorted(res["by_lighting"].items(),
                              key=lambda kv: -kv[1]["median_abs"]):
            flag = "  (thin)" if s["thin"] else ""
            L.append(f"    {name:<22} n={s['n']:<5} {s['median_abs']:>6.0f} K{flag}")
    c = res.get("confidence")
    if c and c.get("available"):
        L.append("  --- confidence calibration ---")
        L.append(f"    monotonic: {c['monotonic']}   rank corr {c['rank_corr']:+.2f}"
                 f"   coverage 1σ {c['coverage_1sigma']*100:.0f}%"
                 f"  2σ {c['coverage_2sigma']*100:.0f}%")
        for b in c["curve"]:
            L.append(f"      bin{b['bin']}  σ≈{b['sigma_median']:>7.0f}"
                     f"  median|err| {b['median_abs_err']:>7.0f} K  n={b['n']}")
    if cmp and cmp.get("has_baseline"):
        L.append(f"  --- vs baseline ---  temp {cmp['delta_temp_k']:+.0f} K"
                 f"   tint {cmp['delta_tint']:+.2f}   {cmp['verdict']}")
    return "\n".join(L)


# --- exposure ---------------------------------------------------------------------
# Exposure is a different quantity from WB and needs its own tolerances: Lightroom's
# Exposure2012 is in stops, and photographers notice ~0.1 EV on skin. The buckets below
# are the ones that decide whether a prediction is shippable, not round numbers.
WITHIN_EV = (0.10, 0.20, 0.30)


def evaluate_exposure(pred: Sequence[float], truth: Sequence[float],
                      cameras: Optional[Sequence[str]] = None,
                      as_shot_temps: Optional[Sequence[float]] = None,
                      brightness: Optional[Sequence[float]] = None,
                      label: str = "model") -> dict:
    """Step-9 metrics for an exposure predictor, plus the Step-10 failure split.

    Reuses `_slice_stats` / `lighting_class` so an exposure report is sliced exactly the
    way a WB report is — same code, same definitions, no second dialect of "by camera".
    """
    p = np.asarray(pred, dtype=float)
    t = np.asarray(truth, dtype=float)
    err = p - t
    res: dict = {
        "label": label,
        "n": int(err.size),
        "median_abs_ev": _median_abs(err),
        "mae": float(np.mean(np.abs(err))) if err.size else float("nan"),
        "rmse": float(np.sqrt(np.mean(err ** 2))) if err.size else float("nan"),
        "bias": float(np.median(err)) if err.size else float("nan"),
        "within": {f"pm{k:.2f}": _within(err, k) for k in WITHIN_EV},
    }
    if cameras is not None:
        res["by_camera"] = _slice_stats(err, [str(c) for c in cameras])
    if as_shot_temps is not None:
        res["by_lighting"] = _slice_stats(err, [lighting_class(x) for x in as_shot_temps])
    # Step 10 — where the error actually comes from. Signed, because "too bright" and
    # "too dark" need opposite fixes and an absolute median hides which one dominates.
    if err.size:
        too_bright = err > 0.15
        too_dark = err < -0.15
        res["failures"] = {
            "too_bright": {"n": int(too_bright.sum()),
                           "frac": float(too_bright.mean()),
                           "median_ev": float(np.median(err[too_bright])) if too_bright.any() else 0.0},
            "too_dark": {"n": int(too_dark.sum()),
                         "frac": float(too_dark.mean()),
                         "median_ev": float(np.median(err[too_dark])) if too_dark.any() else 0.0},
        }
        if brightness is not None:
            b = np.asarray(brightness, dtype=float)
            dark = b < np.percentile(b, 25)
            bright = b > np.percentile(b, 75)
            res["failures"]["dark_frames"] = _median_abs(err[dark])
            res["failures"]["bright_frames"] = _median_abs(err[bright])
    return res


def format_exposure_report(res: dict) -> str:
    L: List[str] = [f"=== {res['label']}  (n={res['n']}) ==="]
    L.append(f"  median |err| {res['median_abs_ev']:.3f} EV   MAE {res['mae']:.3f}   "
             f"RMSE {res['rmse']:.3f}   bias {res['bias']:+.3f}")
    w = res["within"]
    L.append("  within        " + "  ".join(
        f"±{k:.2f} {w[f'pm{k:.2f}']*100:5.1f}%" for k in WITHIN_EV))
    f = res.get("failures") or {}
    if f:
        L.append(f"  too bright {f['too_bright']['frac']*100:4.1f}% (median {f['too_bright']['median_ev']:+.2f} EV)"
                 f"   too dark {f['too_dark']['frac']*100:4.1f}% (median {f['too_dark']['median_ev']:+.2f} EV)")
        if "dark_frames" in f:
            L.append(f"  darkest quartile {f['dark_frames']:.3f} EV   "
                     f"brightest quartile {f['bright_frames']:.3f} EV")
    if res.get("by_lighting"):
        L.append("  --- by lighting ---")
        for name, s in sorted(res["by_lighting"].items(), key=lambda kv: -kv[1]["median_abs"]):
            flag = "  (thin)" if s["thin"] else ""
            L.append(f"    {name:<22} n={s['n']:<5} {s['median_abs']:.3f} EV{flag}")
    if res.get("by_camera"):
        L.append("  --- by camera ---")
        for name, s in sorted(res["by_camera"].items(), key=lambda kv: -kv[1]["median_abs"])[:6]:
            flag = "  (thin)" if s["thin"] else ""
            L.append(f"    {name[:28]:<28} n={s['n']:<5} {s['median_abs']:.3f} EV{flag}")
    return "\n".join(L)
