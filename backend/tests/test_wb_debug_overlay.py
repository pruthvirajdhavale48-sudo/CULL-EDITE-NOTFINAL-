"""The WB debug overlay must record the full decision trail and survive the pass-1 rebuild.

REGRESSION. `resolve_job` REBUILDS `f.layer3 = {...}` at the end of pass 1, so any debug
field stashed before that line is silently wiped — which is exactly what happened the first
time (anchor/model/tier came back null while style/final survived). These tests pin that the
trail is complete after a full resolve, and that an offline frame (no anchor) records a
skip reason instead of crashing pass 3 on a None temperature.
"""
from app.ingest.job_model import Frame, Job, JobState
from app.wb import resolver


class _FakePred:
    def __init__(self, source="ridge", td=-200.0, tid=3.0, conf=0.6):
        self.source, self.temp_delta, self.tint_delta, self.confidence = source, td, tid, conf
        self.exposure = self.exposure_delta = 0.0
    def absolute_sliders(self):
        return {}


class _FakePredictor:
    def __init__(self, pred):
        self._p = pred
        from app.training.features import FeatureSchema
        self.schema = FeatureSchema()
    def predict_from_preview(self, *a, **k):
        return self._p
    def learned_targets(self):
        return set()


def _job_with(frames):
    j = Job(id="wbdbg", source_folder="/x", frames=frames)
    return j


def _frame(basename, temp_from_raw):
    f = Frame(raw_path=f"/x/{basename}.CR3", basename=basename)
    f.wb.temp_from_raw = temp_from_raw
    f.wb.tint_from_raw = 5.0 if temp_from_raw else None
    f.preview_path = None
    f.cluster_id = 0
    return f


def _patch(monkeypatch, pred):
    # Deterministic model + skip the pixel-reading passes (auto_tone, layer3, WB tags).
    monkeypatch.setattr(resolver, "StylePredictor", lambda *a, **k: _FakePredictor(pred))
    monkeypatch.setattr(resolver, "auto_tone", lambda *a, **k: {})
    monkeypatch.setattr(resolver, "_ensure_wb_tags", lambda job: None)

    class _L3:
        temp_delta = 0.0
        tint_delta = 0.0
        def as_debug(self):
            return {}
    monkeypatch.setattr(resolver.layer3, "refine", lambda *a, **k: _L3())


def test_trail_is_complete_after_resolve(monkeypatch):
    _patch(monkeypatch, _FakePred(source="ridge", td=-250.0, conf=0.7))
    # Find the predictor accessor the resolver actually uses; fall back if named differently.
    job = _job_with([_frame("A", 4800.0), _frame("B", 4820.0)])
    resolver.resolve_job(job)
    l3 = job.frames[0].layer3
    # The pass-1 fields must SURVIVE the layer3 rebuild.
    for key in ("wb_anchor_temp", "wb_anchor_source", "wb_model_temp_delta",
                "wb_model_confidence", "wb_tier"):
        assert key in l3, f"{key} missing — layer3 rebuild wiped the debug trail"
    assert l3["wb_anchor_source"] == "raw_neutral"
    assert l3["wb_skip_reason"] is None
    assert job.frames[0].resolved_temp is not None


def test_offline_frame_records_skip_and_does_not_crash(monkeypatch):
    _patch(monkeypatch, _FakePred())
    # No anchor at all -> resolved_temp stays None; pass 3 must skip it, not TypeError.
    job = _job_with([_frame("OFF", None)])
    resolver.resolve_job(job)                 # must not raise
    l3 = job.frames[0].layer3
    assert l3["wb_anchor_source"] == "none"
    assert l3["wb_skip_reason"] and "offline" in l3["wb_skip_reason"].lower()
    assert job.frames[0].resolved_temp is None
    assert (job.clusters or {}).get("wb_skipped_no_anchor") == 1
    # The advisory must NOT be in job.errors (the delivery poller treats those as fatal).
    assert not any("skipped" in e.lower() for e in job.errors)
