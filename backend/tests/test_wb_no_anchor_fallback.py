"""The no-anchor preview-only WB fallback (resolver.py, `has_anchor is False` branch).

REGRESSION CONTEXT. Before this fallback existed, a frame with no camera-neutral reading
(RAW originals offline, reading Lightroom's rendered previews) got `resolved_temp = None`
unconditionally — `catalog_write.py`'s WB block only writes `WhiteBalance="Custom"` when
`frame.resolved_temp is not None`, so the catalog kept the raw camera "As Shot" value
untouched. That's exactly what the RISHI & KHUSHI catalog showed for SHN06235.ARW (Sony
ILCE-7M4): tone was AI-edited but `WhiteBalance` stayed "As Shot" at the camera's own
4600 K/+14, an uncorrected tungsten-venue cast.

The fallback uses EV (aperture/shutter/ISO — present in the catalog regardless of RAW
access) to bucket indoor/outdoor, seeds from that bucket's plausible Kelvin band
(wb_scene_priors.INDOOR/OUTDOOR_TEMP_MIN/MAX_K), and layers Layer 3's preview-pixel
measurement on top. An unclassifiable frame (no EV, no flash signal) keeps the old
behaviour exactly: `resolved_temp` stays None.
"""
from app.ingest.job_model import Frame, Job
from app.wb import resolver
from app.wb.wb_scene_priors import INDOOR_TEMP_MIN_K, INDOOR_TEMP_MAX_K


class _FakePred:
    def __init__(self):
        self.source, self.temp_delta, self.tint_delta, self.confidence = "ridge", -200.0, 3.0, 0.6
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
    return Job(id="wbnoanchor", source_folder="/x", frames=frames)


def _offline_frame(basename, *, aperture=None, shutter=None, iso=None, flash=None):
    """A frame with no camera-neutral reading at all (RAW offline) but real EXIF fields."""
    f = Frame(raw_path=f"/x/{basename}.ARW", basename=basename)
    f.wb.temp_from_raw = None
    f.wb.tint_from_raw = None
    f.wb.color_temp_as_shot = None
    f.preview_path = None
    f.cluster_id = 0
    f.aperture, f.shutter, f.iso = aperture, shutter, iso
    f.flash = flash
    return f


def _patch(monkeypatch, pred):
    monkeypatch.setattr(resolver, "StylePredictor", lambda *a, **k: _FakePredictor(pred))
    monkeypatch.setattr(resolver, "auto_tone", lambda *a, **k: {})
    monkeypatch.setattr(resolver, "_ensure_wb_tags", lambda job: None)

    class _L3:
        temp_delta = 0.0
        tint_delta = 0.0
        method = "none"
        def as_debug(self):
            return {}
    monkeypatch.setattr(resolver.layer3, "refine", lambda *a, **k: _L3())


def test_low_ev_offline_frame_gets_indoor_band_estimate(monkeypatch):
    """f/2.8, 1/125s, ISO 3200 -> EV well below EV_INDOOR_MAX -> indoor bucket."""
    _patch(monkeypatch, _FakePred())
    f = _offline_frame("IN", aperture="2.8", shutter="1/125", iso=3200)
    job = _job_with([f])
    resolver.resolve_job(job)

    assert job.frames[0].resolved_temp is not None
    assert INDOOR_TEMP_MIN_K <= job.frames[0].resolved_temp <= INDOOR_TEMP_MAX_K
    l3 = job.frames[0].layer3
    assert l3["wb_skip_reason"] is None
    assert l3["no_anchor_estimate"]["bucket"] == "indoor"


def test_flash_fired_offline_frame_gets_indoor_band_estimate(monkeypatch):
    _patch(monkeypatch, _FakePred())
    f = _offline_frame("FL", flash=True)
    job = _job_with([f])
    resolver.resolve_job(job)

    assert job.frames[0].resolved_temp is not None
    l3 = job.frames[0].layer3
    assert l3["no_anchor_estimate"]["bucket"] == "indoor"


def test_ambiguous_ev_offline_frame_stays_untouched(monkeypatch):
    """No EXIF at all -> unclassifiable -> old safe behaviour (None), not a guess."""
    _patch(monkeypatch, _FakePred())
    f = _offline_frame("AMBIG")
    job = _job_with([f])
    resolver.resolve_job(job)

    assert job.frames[0].resolved_temp is None
    l3 = job.frames[0].layer3
    assert l3["no_anchor_estimate"] is None
