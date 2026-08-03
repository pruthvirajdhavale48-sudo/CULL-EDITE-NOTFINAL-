"""Confidence has to be trustworthy before anything can gate on it.

The defect being fixed: on real held-out data the model's sigma has median 283 K against a
median error of 417 K, and 1-sigma coverage is 37% where ~68% is calibrated — under-confident.
The ORDERING is sound (monotonic bins), so a calibrator fixes the scale without touching the
model. The synthetic fixtures below deliberately exaggerate the mis-scaling to test the
mapping itself.
"""
import numpy as np
import pytest

from app.wb.confidence import (DEFAULT_BINS, ErrorCalibrator, WBConfidence,
                               calibration_report)


def _pairs(n=2000, seed=0):
    """Realistic shape: sigma wildly mis-scaled, but ordered correctly against error."""
    rng = np.random.default_rng(seed)
    true_err = rng.gamma(2.0, 200.0, n)              # ~400 K median, heavy tail
    sigma = true_err * 120.0 + rng.normal(0, 5000, n)  # 100x+ out, but correlated
    return np.abs(sigma), true_err


def test_it_maps_an_absurd_sigma_back_to_real_kelvin():
    """THE point: sigma of ~10^5 must come back as an expected error in the hundreds."""
    sigma, err = _pairs()
    cal = ErrorCalibrator.fit(sigma, err, units="K")
    assert cal.fitted
    pred = cal.expected_error(sigma)
    assert 50 < float(np.median(pred)) < 2000, "still not on a Kelvin scale"
    # and it should land near the truth, not merely in the right postcode
    assert abs(float(np.median(pred)) - float(np.median(err))) < 150


def test_calibration_closes_the_gap_it_was_built_to_close():
    sigma, err = _pairs()
    cal = ErrorCalibrator.fit(sigma, err, units="K")
    rep = calibration_report(cal, sigma, err)
    assert rep["available"] and rep["monotonic"]
    raw_gap = float(np.mean(np.abs(np.median(sigma) - np.median(err))))
    assert rep["mean_abs_gap"] < raw_gap / 50, "calibration barely moved the scale"


def test_more_uncertain_never_means_less_error():
    """A non-monotone curve would invert the gate the resolver depends on. Thin bins can
    produce a local inversion, so the fit enforces monotonicity."""
    sigma = np.linspace(1, 1000, 600)
    err = np.concatenate([np.full(300, 100.0), np.full(150, 50.0), np.full(150, 400.0)])
    cal = ErrorCalibrator.fit(sigma, err)
    knots = cal.error_knots
    assert all(b >= a for a, b in zip(knots, knots[1:])), "inversion survived the fit"


def test_confidence_answers_the_callers_question():
    """'Confident' only means anything against a tolerance — 100 K and 400 K differ."""
    sigma, err = _pairs()
    cal = ErrorCalibrator.fit(sigma, err, units="K")
    lo = cal.confidence(sigma, tolerance=100.0)
    hi = cal.confidence(sigma, tolerance=2000.0)
    assert float(hi.mean()) > float(lo.mean()), "a looser tolerance must be easier to meet"
    assert 0.0 <= lo.min() and hi.max() <= 1.0


def test_it_refuses_to_fit_on_too_little_data():
    """Better no calibration than a confident-looking curve built from 20 points."""
    cal = ErrorCalibrator.fit(np.arange(20.0), np.arange(20.0))
    assert not cal.fitted
    assert np.all(np.isnan(cal.expected_error([5.0])))
    assert float(cal.confidence([5.0], 100.0)[0]) == 0.0   # unknown => not confident


def test_it_does_not_extrapolate_past_what_it_saw():
    """Extrapolating a calibration curve is how an unusual frame gets an invented,
    wildly over-confident number."""
    sigma, err = _pairs()
    cal = ErrorCalibrator.fit(sigma, err, units="K")
    far = cal.expected_error([float(sigma.max()) * 1000])
    assert float(far[0]) == pytest.approx(float(cal.error_knots[-1]))


def test_overall_confidence_is_the_WEAKEST_link():
    """A frame with trustworthy temperature but untrustworthy tint is not applyable;
    averaging would hide exactly that."""
    sigma, err = _pairs()
    temp = ErrorCalibrator.fit(sigma, err, units="K")
    tint = ErrorCalibrator.fit(sigma, err / 100.0, units="tint")
    wb = WBConfidence(temp, tint)
    out = wb.evaluate(sigma, sigma, temp_tolerance=2000.0, tint_tolerance=0.01)
    assert float(out["overall_confidence"].max()) <= float(out["temp_confidence"].max())
    assert np.allclose(out["overall_confidence"],
                       np.minimum(out["temp_confidence"], out["tint_confidence"]))


def test_round_trips_and_degrades_safely(tmp_path):
    sigma, err = _pairs()
    wb = WBConfidence(ErrorCalibrator.fit(sigma, err, units="K"),
                      ErrorCalibrator.fit(sigma, err / 50.0, units="tint"))
    p = tmp_path / "nested" / "conf.json"
    wb.save(p)
    back = WBConfidence.load(p)
    assert back.fitted
    assert np.allclose(back.temp.expected_error(sigma), wb.temp.expected_error(sigma))

    # A missing or corrupt file must yield an UNFITTED calibrator, never a crash and
    # never a fabricated curve.
    assert not WBConfidence.load(tmp_path / "nope.json").fitted
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert not WBConfidence.load(bad).fitted


def test_relative_confidence_is_usable_when_no_absolute_promise_can_be_made():
    """MEASURED on real data: expected errors run 280-690 K, so confidence at a 400 K
    tolerance is 0 for essentially every frame — true, but it gates nothing. The relative
    form ranks frames against this model's own spread instead."""
    sigma, err = _pairs()
    cal = ErrorCalibrator.fit(sigma, err, units="K")
    absolute = cal.confidence(sigma, tolerance=1.0)          # impossible tolerance
    relative = cal.relative_confidence(sigma)
    assert float(absolute.max()) == 0.0, "an impossible tolerance must yield 0"
    assert float(relative.max()) > 0.9 and float(relative.min()) < 0.1, \
        "relative confidence must still separate best from worst"


def test_relative_confidence_actually_ranks_by_real_error():
    """The whole point of a gate: high-confidence frames must really be more accurate."""
    sigma, err = _pairs(4000, seed=3)
    cal = ErrorCalibrator.fit(sigma[:2000], err[:2000], units="K")
    rel = cal.relative_confidence(sigma[2000:])
    e = err[2000:]
    top, bottom = rel >= 0.6, rel <= 0.2
    assert top.sum() > 50 and bottom.sum() > 50
    assert float(np.median(e[top])) < float(np.median(e[bottom])), \
        "frames called confident were not actually more accurate"


def test_unfitted_relative_confidence_is_zero_not_a_guess():
    cal = ErrorCalibrator.fit(np.arange(10.0), np.arange(10.0))
    assert float(cal.relative_confidence([5.0])[0]) == 0.0


# --- exposure blend weight -------------------------------------------------------
def test_exposure_model_weight_reflects_the_measurement():
    """MEASURED held out on kishor 3 (n=2500), median |err| EV: auto-only 0.514,
    W=0.15 0.461, W=1.00 0.248. The old 0.15 default gave 85% of the weight to the WORSE
    estimator. The curve is flat above 0.85, so 0.90 is optimal-within-noise while keeping
    a content-aware term. If this is ever lowered again it must be because a NEW
    measurement says so."""
    from app.wb import resolver
    assert resolver.EXPOSURE_MODEL_WEIGHT >= 0.85, \
        "exposure weight regressed below the measured plateau"


def test_exposure_metrics_report_the_step9_buckets():
    """Step 9 asks for median/MAE/RMSE and ±0.10/0.20/0.30 — a report missing one of
    those cannot answer whether a change is shippable."""
    import numpy as np
    from app.wb.benchmark import evaluate_exposure
    r = evaluate_exposure(np.zeros(50), np.full(50, 0.25), label="t")
    assert set(r["within"]) == {"pm0.10", "pm0.20", "pm0.30"}
    for k in ("median_abs_ev", "mae", "rmse", "bias"):
        assert k in r
    # 0.25 EV off => inside ±0.30 but outside ±0.20
    assert r["within"]["pm0.30"] == 1.0 and r["within"]["pm0.20"] == 0.0


def test_exposure_failure_split_separates_bright_from_dark():
    """Step 10: 'too bright' and 'too dark' need opposite fixes, so an absolute median
    that hides which one dominates is useless."""
    import numpy as np
    from app.wb.benchmark import evaluate_exposure
    pred = np.concatenate([np.full(30, 0.5), np.full(70, -0.5)])
    r = evaluate_exposure(pred, np.zeros(100), label="t")
    assert r["failures"]["too_bright"]["n"] == 30
    assert r["failures"]["too_dark"]["n"] == 70
    assert r["failures"]["too_dark"]["median_ev"] < 0
