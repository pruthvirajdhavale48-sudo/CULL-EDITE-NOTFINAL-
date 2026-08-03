"""The WB benchmark is the gate every future change is judged by, so its metrics have to
be right before anything is measured against them."""
import numpy as np
import pytest

from app.wb import benchmark as B


def test_lighting_classes_cover_the_kelvin_range():
    assert B.lighting_class(2800) == "tungsten"
    assert B.lighting_class(3600) == "warm_led"
    assert B.lighting_class(4500) == "fluorescent_cool_led"
    assert B.lighting_class(5500) == "daylight"
    assert B.lighting_class(6800) == "cloudy"
    assert B.lighting_class(9000) == "shade"
    # No gaps: every positive Kelvin lands in exactly one named class.
    for t in range(0, 12000, 137):
        assert B.lighting_class(t) != "unknown"


def test_a_perfect_predictor_scores_perfectly():
    truth = np.array([100.0, -250.0, 40.0, 900.0])
    res = B.evaluate(truth, truth, truth * 0.01, truth * 0.01)
    assert res["temp"]["median_abs_k"] == 0.0
    for k in B.WITHIN_K:
        assert res["temp"]["within"][f"pm{k}"] == 1.0


def test_within_buckets_are_counted_correctly():
    # errors of exactly 40 / 80 / 150 / 300 / 900 K
    true = np.zeros(5)
    pred = np.array([40.0, 80.0, 150.0, 300.0, 900.0])
    res = B.evaluate(pred, true, np.zeros(5), np.zeros(5))
    w = res["temp"]["within"]
    assert w["pm50"] == pytest.approx(1 / 5)      # only the 40 K frame
    assert w["pm100"] == pytest.approx(2 / 5)     # 40, 80
    assert w["pm200"] == pytest.approx(3 / 5)     # +150
    assert w["pm400"] == pytest.approx(4 / 5)     # +300, the 900 K frame misses


def test_median_not_mean_is_the_headline():
    """WB error is heavy-tailed — a few mixed-light frames must not swing the number."""
    true = np.zeros(101)
    pred = np.concatenate([np.full(100, 10.0), [100000.0]])   # one catastrophic frame
    res = B.evaluate(pred, true, np.zeros(101), np.zeros(101))
    assert res["temp"]["median_abs_k"] == pytest.approx(10.0)
    assert res["temp"]["mean_abs_k"] > 900        # the mean is wrecked; the median is not


def test_camera_and_lighting_slices_split_the_error():
    """An aggregate median can improve while one body gets worse — the slices exist to
    catch exactly that, so they must attribute error to the right group."""
    true = np.zeros(6)
    pred = np.array([10.0, 10.0, 10.0, 500.0, 500.0, 500.0])
    cams = ["R5", "R5", "R5", "R6", "R6", "R6"]
    as_shot = [5500, 5500, 5500, 2800, 2800, 2800]     # daylight vs tungsten
    res = B.evaluate(pred, true, np.zeros(6), np.zeros(6),
                     cameras=cams, as_shot_temps=as_shot)
    assert res["by_camera"]["R5"]["median_abs"] == pytest.approx(10.0)
    assert res["by_camera"]["R6"]["median_abs"] == pytest.approx(500.0)
    assert res["by_lighting"]["daylight"]["median_abs"] == pytest.approx(10.0)
    assert res["by_lighting"]["tungsten"]["median_abs"] == pytest.approx(500.0)
    # thin groups are flagged, never silently dropped
    assert res["by_camera"]["R5"]["thin"] is True


def test_confidence_calibration_detects_a_calibrated_model():
    rng = np.random.default_rng(0)
    sigma = np.repeat([50.0, 200.0, 600.0, 1500.0], 60)
    err = rng.normal(0.0, sigma)
    c = B.confidence_calibration(err, sigma)
    assert c["available"] and c["monotonic"] is True
    assert c["rank_corr"] > 0.3
    assert 0.5 < c["coverage_1sigma"] < 0.85       # ~0.68 for a Gaussian


def test_confidence_calibration_detects_an_UNcalibrated_model():
    """Confidence that doesn't order its own errors must NOT report as monotonic —
    the resolver gates a fallback on this."""
    rng = np.random.default_rng(1)
    sigma = np.repeat([1500.0, 600.0, 200.0, 50.0], 60)   # inverted vs the real error
    err = rng.normal(0.0, np.repeat([50.0, 200.0, 600.0, 1500.0], 60))
    c = B.confidence_calibration(err, sigma)
    assert c["available"] and c["monotonic"] is False


def test_regression_report_blocks_a_worse_run(tmp_path):
    base = B.evaluate(np.zeros(50), np.zeros(50), np.zeros(50), np.zeros(50),
                      label="baseline")
    base["temp"]["median_abs_k"] = 385.0
    base["tint"]["median_abs"] = 3.80

    worse = dict(base, temp={**base["temp"], "median_abs_k": 430.0})
    r = B.regression_report(worse, base)
    assert r["regressed"] is True and "do not merge" in r["verdict"]

    better = dict(base, temp={**base["temp"], "median_abs_k": 300.0})
    r2 = B.regression_report(better, base)
    assert r2["improved"] is True and r2["regressed"] is False

    same = dict(base, temp={**base["temp"], "median_abs_k": 386.0})   # inside tolerance
    assert B.regression_report(same, base)["verdict"] == "no material change"


def test_baseline_round_trips(tmp_path):
    res = B.evaluate([1.0, 2.0], [0.0, 0.0], [0.1, 0.2], [0.0, 0.0], label="x")
    p = tmp_path / "nested" / "wb_baseline.json"
    B.save_baseline(p, res)
    assert B.load_baseline(p)["label"] == "x"
    assert B.load_baseline(tmp_path / "missing.json") is None


def test_report_formats_without_optional_sections():
    """Slices are optional — the formatter must not explode when they're absent."""
    res = B.evaluate([1.0], [0.0], [0.1], [0.0], label="minimal")
    out = B.format_report(res)
    assert "minimal" in out and "temperature" in out
