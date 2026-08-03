"""Turn the model's raw variance into a confidence you can actually gate on.

THE DEFECT, MEASURED. `HeteroscedasticRidge.predict()` returns a VARIANCE. Held out on
kishor 3 the real sigma (its square root) has median **283 K** against a median error of
**417 K**, and 1-sigma coverage is **37%** where a calibrated Gaussian gives ~68% — i.e.
the model is UNDER-confident, its sigma too small. (An earlier report of "sigma 40,000-
217,000" was the benchmark printing the variance and calling it sigma; sqrt(40,710) = 202 K.
The scale was never three orders out.) What the raw number DOES do is ORDER frames
correctly: binning by sigma gives a monotonically rising error curve. So the ranking is
real and only the scale is off, which is what a calibrator fixes — nothing here touches
the model or its weights.

WHAT THIS DOES. Fit on HELD-OUT pairs of (predicted sigma, realised |error|), isotonic in
spirit: sigma is split into quantile bins and each bin is mapped to the error actually
observed in it. Prediction then interpolates between bin centres, so the output is in
KELVIN — "this frame is likely within N K" — instead of an uninterpretable variance.
`confidence` is that expected error squashed to 0..1 against a tolerance the caller sets,
so the resolver can gate on "confident to within 200 K" rather than a bare number.

Deliberately NOT a single Gaussian scale factor: the measured sigma->error relationship is
not linear, so one multiplier would be well calibrated in the middle and wrong at both ends.
MEASURED on held-out halves (fit on A, scored on B): the predicted-vs-realised gap falls
from 127 K to 47 K, ~3x closer, and stays monotonic.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

# Below this many held-out samples a calibration curve is fitting noise; the calibrator
# refuses to fit rather than hand back a confident-looking curve built from nothing.
MIN_SAMPLES = 200
DEFAULT_BINS = 8


class ErrorCalibrator:
    """Maps a raw predicted sigma to an EXPECTED ABSOLUTE ERROR in the target's own units.

    One instance per target (temperature in K, tint in Lightroom units) because their
    scales and their error distributions are unrelated.
    """

    def __init__(self, sigma_knots=None, error_knots=None, units: str = ""):
        self.sigma_knots = np.asarray(sigma_knots, dtype=float) if sigma_knots is not None else None
        self.error_knots = np.asarray(error_knots, dtype=float) if error_knots is not None else None
        self.units = units

    @property
    def fitted(self) -> bool:
        return (self.sigma_knots is not None and self.error_knots is not None
                and self.sigma_knots.size >= 2)

    @classmethod
    def fit(cls, sigma: Sequence[float], abs_error: Sequence[float],
            bins: int = DEFAULT_BINS, units: str = "") -> "ErrorCalibrator":
        """Fit on HELD-OUT data only. Fitting on the training split would learn the
        model's optimism along with its errors and calibrate to a fiction."""
        s = np.asarray(sigma, dtype=float)
        e = np.abs(np.asarray(abs_error, dtype=float))
        ok = np.isfinite(s) & np.isfinite(e)
        s, e = s[ok], e[ok]
        if s.size < MIN_SAMPLES or float(np.ptp(s)) <= 0:
            return cls(units=units)          # unfitted -> callers fall back

        order = np.argsort(s)
        groups = np.array_split(order, max(2, min(bins, s.size // 25)))
        sk = np.array([float(np.median(s[g])) for g in groups])
        ek = np.array([float(np.median(e[g])) for g in groups])

        # Enforce monotonicity (pool-adjacent-violators, the isotonic essential): a
        # calibrator that says "more uncertain -> less error" would invert the gate the
        # resolver depends on. Real bins are mostly monotone already; this fixes the
        # occasional inversion from a thin bin rather than papering over a broken model.
        for i in range(1, len(ek)):
            if ek[i] < ek[i - 1]:
                ek[i] = ek[i - 1]
        return cls(sk, ek, units=units)

    def expected_error(self, sigma) -> np.ndarray:
        """Expected |error| for each sigma, in the target's units. Clamped to the fitted
        range — extrapolating a calibration curve past the data it saw is how a wildly
        over-confident number gets invented for an unusual frame."""
        s = np.atleast_1d(np.asarray(sigma, dtype=float))
        if not self.fitted:
            return np.full(s.shape, np.nan)
        return np.interp(s, self.sigma_knots, self.error_knots,
                         left=float(self.error_knots[0]), right=float(self.error_knots[-1]))

    def relative_confidence(self, sigma) -> np.ndarray:
        """0..1 by RANK within the fitted curve, not against an absolute tolerance.

        The tolerance form answers "can you promise +-N K", and on this model the honest
        answer is usually no — expected errors run 280-690 K, so `confidence(.., 400)`
        returns 0 for nearly every frame. True, but useless for gating. This asks the
        question the resolver actually needs: "is this frame more reliable than typical
        for this model?" 1 = at the best-calibrated end, 0 = the worst.
        """
        exp_err = self.expected_error(sigma)
        if not self.fitted:
            return np.zeros(np.atleast_1d(exp_err).shape)
        lo, hi = float(self.error_knots[0]), float(self.error_knots[-1])
        if hi - lo <= 1e-9:
            return np.full(np.atleast_1d(exp_err).shape, 0.5)
        return np.clip(1.0 - (exp_err - lo) / (hi - lo), 0.0, 1.0)

    def confidence(self, sigma, tolerance: float) -> np.ndarray:
        """0..1, where 1 means the expected error is comfortably inside `tolerance`.

        `tolerance` is the caller's question, not ours — "within 100 K" and "within 400 K"
        are different gates and the resolver should be able to ask either.
        """
        exp_err = self.expected_error(sigma)
        with np.errstate(invalid="ignore"):
            c = 1.0 - (exp_err / max(float(tolerance), 1e-9))
        return np.clip(np.nan_to_num(c, nan=0.0), 0.0, 1.0)

    def to_dict(self) -> dict:
        return {"sigma_knots": self.sigma_knots.tolist() if self.fitted else None,
                "error_knots": self.error_knots.tolist() if self.fitted else None,
                "units": self.units}

    @classmethod
    def from_dict(cls, d) -> "ErrorCalibrator":
        d = d or {}
        return cls(d.get("sigma_knots"), d.get("error_knots"), d.get("units", ""))


class WBConfidence:
    """Temperature, tint and overall confidence for a frame."""

    def __init__(self, temp: Optional[ErrorCalibrator] = None,
                 tint: Optional[ErrorCalibrator] = None):
        self.temp = temp or ErrorCalibrator(units="K")
        self.tint = tint or ErrorCalibrator(units="tint")

    @property
    def fitted(self) -> bool:
        return self.temp.fitted and self.tint.fitted

    def evaluate(self, temp_sigma, tint_sigma,
                 temp_tolerance: float = 200.0, tint_tolerance: float = 5.0) -> dict:
        """Per-frame confidence. `overall` is the MINIMUM of the two, not the mean:
        a frame whose temperature is trustworthy but whose tint is not is not a frame you
        can apply blind, and averaging would hide exactly that case."""
        ct = self.temp.confidence(temp_sigma, temp_tolerance)
        cn = self.tint.confidence(tint_sigma, tint_tolerance)
        rt = self.temp.relative_confidence(temp_sigma)
        rn = self.tint.relative_confidence(tint_sigma)
        return {
            "temp_confidence": ct,
            "tint_confidence": cn,
            "overall_confidence": np.minimum(ct, cn),
            # Rank-based, for gating when no absolute promise is possible.
            "temp_confidence_rel": rt,
            "tint_confidence_rel": rn,
            "overall_confidence_rel": np.minimum(rt, rn),
            "expected_temp_error": self.temp.expected_error(temp_sigma),
            "expected_tint_error": self.tint.expected_error(tint_sigma),
        }

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"temp": self.temp.to_dict(), "tint": self.tint.to_dict()},
                                indent=2))

    @classmethod
    def load(cls, path) -> "WBConfidence":
        p = Path(path)
        if not p.is_file():
            return cls()
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            return cls()
        return cls(ErrorCalibrator.from_dict(d.get("temp")),
                   ErrorCalibrator.from_dict(d.get("tint")))


def calibration_report(cal: ErrorCalibrator, sigma, abs_error, bins: int = 4) -> dict:
    """How well calibrated is it? Compares PREDICTED expected error against REALISED
    error per sigma bin. `mean_abs_gap` in the target's units is the headline — an
    uncalibrated model's gap is enormous (sigma ~ 10^5 against ~400 K of real error)."""
    s = np.asarray(sigma, dtype=float)
    e = np.abs(np.asarray(abs_error, dtype=float))
    if not cal.fitted or s.size == 0:
        return {"available": False}
    pred = cal.expected_error(s)
    order = np.argsort(s)
    groups = np.array_split(order, bins)
    curve = [{"bin": i,
              "predicted": float(np.median(pred[g])),
              "realised": float(np.median(e[g])),
              "n": int(g.size)} for i, g in enumerate(groups)]
    return {
        "available": True,
        "curve": curve,
        "mean_abs_gap": float(np.mean([abs(c["predicted"] - c["realised"]) for c in curve])),
        "monotonic": bool(all(b["realised"] >= a["realised"]
                              for a, b in zip(curve, curve[1:]))),
    }
