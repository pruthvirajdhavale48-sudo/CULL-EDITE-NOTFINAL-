"""Tint must stay PER-PHOTO, not collapse to the cluster median.

REGRESSION for "tint stuck at 15": tint was anchored to the cluster-median and re-blended
to it in pass 2, so every frame in a lighting cluster emitted the same tint — while the
photographer's own tint (and the measured neutral tint) varies std ~7. Temperature escaped
this because the model's per-frame temp delta gave it variation; tint had no such delta.
These tests pin that frames with different measured tints emit different tints.
"""
import statistics

from app.ingest.job_model import Frame, Job
from app.wb import resolver


class _Pred:
    source, temp_delta, tint_delta, confidence, exposure, exposure_delta = "ridge", 0.0, 0.0, 0.5, 0.0, 0.0
    def absolute_sliders(self):
        return {}


class _Predictor:
    def __init__(self):
        from app.training.features import FeatureSchema
        self.schema = FeatureSchema()
    def predict_from_preview(self, *a, **k):
        return _Pred()
    def learned_targets(self):
        return set()


def _resolve(monkeypatch, tints, as_shot_temp=5000.0):
    monkeypatch.setattr(resolver, "StylePredictor", lambda *a, **k: _Predictor())
    monkeypatch.setattr(resolver, "auto_tone", lambda *a, **k: {})
    monkeypatch.setattr(resolver, "_ensure_wb_tags", lambda job: None)

    class _L3:
        temp_delta = tint_delta = 0.0
        def as_debug(self):
            return {}
    monkeypatch.setattr(resolver.layer3, "refine", lambda *a, **k: _L3())
    frames = []
    for i, ti in enumerate(tints):
        f = Frame(raw_path=f"/x/{i}.CR3", basename=str(i))
        f.wb.temp_from_raw = as_shot_temp
        f.wb.color_temp_as_shot = as_shot_temp
        f.wb.tint_from_raw = ti
        f.cluster_id = 0            # SAME cluster — the case that used to collapse
        f.preview_path = None
        frames.append(f)
    job = Job(id="tint", source_folder="/x", frames=frames)
    resolver.resolve_job(job)      # default config
    return [f.resolved_tint for f in job.frames]


def test_tint_is_per_photo_not_constant(monkeypatch):
    src = [2.0, 8.0, 12.0, 15.0, 22.0, 28.0]
    out = _resolve(monkeypatch, src)
    # Each frame keeps its own tint — the spread survives (it used to be ~0).
    assert statistics.pstdev(out) > 5.0
    # And the values track the input, not a single median.
    assert max(out) - min(out) > 15.0


class _PredBias:
    # A model that adds a large CONSTANT tint bias (the "everything -> 15" behaviour).
    source, temp_delta, tint_delta, confidence, exposure, exposure_delta = "ridge", 0.0, 13.0, 0.5, 0.0, 0.0
    def absolute_sliders(self):
        return {}


def test_tint_variation_survives_a_constant_model_bias(monkeypatch):
    # Even when the model wants to push every frame to +13 tint, per-photo variation from the
    # measured anchor must ride through (centred, not flattened).
    monkeypatch.setattr(resolver, "StylePredictor", lambda *a, **k: type(
        "P", (), {"predict_from_preview": lambda self, *a, **k: _PredBias(),
                  "learned_targets": lambda self: set()})())
    out = _resolve(monkeypatch, [2.0, 8.0, 12.0, 15.0, 22.0, 28.0])
    assert statistics.pstdev(out) > 5.0        # variation preserved despite the bias
    assert statistics.median(out) > 12.0       # and re-centred up by the bias


def test_per_photo_tint_flag_off_restores_cluster_median(monkeypatch):
    # With the flag off, the old cluster-median behaviour returns (all ~equal).
    monkeypatch.setattr(resolver, "PER_PHOTO_TINT", False)
    out = _resolve(monkeypatch, [2.0, 8.0, 12.0, 15.0, 22.0, 28.0])
    assert statistics.pstdev(out) < 3.0     # collapsed toward the cluster median
