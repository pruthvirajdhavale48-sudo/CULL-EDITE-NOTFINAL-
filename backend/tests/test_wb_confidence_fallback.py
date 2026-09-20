"""Confidence-aware fallback + extreme-delta clamp for the final WB resolution.

Pins the exact behaviour requested:
  confidence < 0.10  -> ignore the model, use the RAW neutral (delta = 0)
  confidence < 0.20  -> blend toward neutral, factor = confidence
  otherwise          -> full (clamped) delta
  |model delta| > 500 K -> clamped to ±500 K before it is ever applied

The helper is pure, so it is tested in isolation with the exact confidence values in the
spec (0.0, 0.1, 0.5, 1.0) and the two clamp cases (delta > 500, delta < -500).
"""
import math

from app.wb.resolver import (CONF_HARD, CONF_SOFT,
                             _confidence_fallback)


def test_confidence_0_0_uses_raw_neutral():
    # Zero confidence: model fully distrusted -> no delta, fall back to the RAW neutral.
    delta, factor, used, reason = _confidence_fallback(300.0, 0.0)
    assert delta == 0.0
    assert factor == 0.0
    assert used is True
    assert "RAW neutral" in reason


def test_confidence_0_1_blends_toward_neutral():
    # 0.10 is NOT < 0.10, so it takes the soft-blend branch with alpha = 0.10.
    delta, factor, used, reason = _confidence_fallback(300.0, 0.10)
    assert used is True
    assert math.isclose(factor, 0.10, abs_tol=1e-9)
    assert math.isclose(delta, 300.0 * 0.10, abs_tol=1e-6)   # neutral + 10% of the delta
    assert "blended" in reason


def test_confidence_0_5_full_trust():
    # Above CONF_SOFT: the model is trusted, no fallback, full (clamped) delta.
    delta, factor, used, reason = _confidence_fallback(300.0, 0.5)
    assert used is False
    assert factor == 1.0
    assert delta == 300.0
    assert reason is None


def test_confidence_1_0_full_trust():
    delta, factor, used, reason = _confidence_fallback(-250.0, 1.0)
    assert used is False
    assert factor == 1.0
    assert delta == -250.0
    assert reason is None


def test_delta_above_500_is_clamped():
    # Even at full confidence, an extreme prediction is bounded before use.
    delta, factor, used, _ = _confidence_fallback(800.0, 1.0)
    assert delta == 500.0
    assert factor == 1.0
    assert used is False


def test_delta_below_minus_500_is_clamped():
    delta, factor, used, _ = _confidence_fallback(-800.0, 1.0)
    assert delta == -500.0
    assert used is False


def test_clamp_and_blend_compose():
    # An extreme delta AND low confidence: clamp first (±500), then scale by confidence.
    delta, factor, used, _ = _confidence_fallback(900.0, 0.15)
    assert used is True
    assert math.isclose(factor, 0.15, abs_tol=1e-9)
    assert math.isclose(delta, 500.0 * 0.15, abs_tol=1e-6)   # clamped THEN blended


def test_thresholds_are_the_spec_values():
    assert CONF_HARD == 0.10
    assert CONF_SOFT == 0.20


# --- resolver-level: the feature is OFF by default (backward compatible) ---------------
from app.ingest.job_model import Frame, Job  # noqa: E402
from app.wb import resolver  # noqa: E402


class _P:
    source, temp_delta, tint_delta, confidence, exposure_delta = "ridge", -300.0, 4.0, 0.002, 0.0
    exposure = 0.0  # backward compat
    def absolute_sliders(self):
        return {}


class _Predictor:
    def __init__(self):
        from app.training.features import FeatureSchema
        self.schema = FeatureSchema()
    def predict_from_preview(self, *a, **k):
        return _P()
    def learned_targets(self):
        return set()


def _resolve(monkeypatch, flag_on):
    monkeypatch.setattr(resolver, "StylePredictor", lambda *a, **k: _Predictor())
    monkeypatch.setattr(resolver, "auto_tone", lambda *a, **k: {})
    monkeypatch.setattr(resolver, "_ensure_wb_tags", lambda job: None)
    monkeypatch.setattr(resolver, "CONF_FALLBACK_ON", flag_on)

    class _L3:
        temp_delta = tint_delta = 0.0
        def as_debug(self):
            return {}
    monkeypatch.setattr(resolver.layer3, "refine", lambda *a, **k: _L3())
    f = Frame(raw_path="/x/A.CR3", basename="A")
    f.wb.temp_from_raw, f.wb.tint_from_raw, f.cluster_id, f.preview_path = 4900.0, 5.0, 0, None
    job = Job(id="fb", source_folder="/x", frames=[f])
    resolver.resolve_job(job)
    return job.frames[0]


def test_default_off_is_backward_compatible(monkeypatch):
    # Even at 0.002 confidence, with the flag OFF the model delta is applied (no fallback).
    f = _resolve(monkeypatch, flag_on=False)
    assert f.layer3["wb_fallback_used"] is False
    assert f.layer3["wb_fallback_reason"] is None


def test_flag_on_engages_the_fallback(monkeypatch):
    # 0.002 < 0.10 -> hard fallback: model delta skipped, reason recorded.
    f = _resolve(monkeypatch, flag_on=True)
    assert f.layer3["wb_fallback_used"] is True
    assert "RAW neutral" in f.layer3["wb_fallback_reason"]
