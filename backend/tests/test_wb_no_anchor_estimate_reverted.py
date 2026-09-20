"""The no-anchor preview-only WB "estimate" (resolver.py, `has_anchor is False` branch)
was tried and REVERTED (2026-09-20). This is a regression guard against silently
reintroducing it, plus the real-data reasoning for why.

WHAT WAS TRIED. An EV(aperture/shutter/ISO)/flash-fired heuristic bucketed a no-anchor
frame indoor/outdoor, seeded from that bucket's plausible Kelvin band
(wb_scene_priors.INDOOR/OUTDOOR_TEMP_MIN/MAX_K), and layered Layer 3's preview-pixel
measurement on top — instead of leaving `resolved_temp`/`resolved_tint` as None.

WHY IT WAS REVERTED. Validated against ~113 real photos with rawpy-verified as-shot
ground truth (4 camera bodies: ILCE-7M4, Canon EOS R6/R6m2, NIKON Z 6_2 — no kishor data
used; see tools/validate_wb_no_anchor_fallback.py, kept for future reuse):
  - 20.4% of classifiable frames landed in the WRONG indoor/outdoor bucket overall
    (40% for Canon EOS R6m2 specifically).
  - Median |estimate - true as-shot temp| = 1325 K across classifiable frames.
  - The flash-fired-implies-indoor heuristic reproduces exactly the mistake
    wb_scene_priors.py's own docstring warns against ("an outdoor fill-flash frame must
    not be pulled toward flash_dominant's close-up INDOOR band") — real outdoor/evening
    flash frames got shoved ~1700 K warm.
  - Checked directly against the RISHI & KHUSHI screenshot frames that motivated this
    whole investigation: SHN06235 (EV=7.6, between the indoor/outdoor thresholds) would
    not have been touched at all — zero benefit for the reported bug — while the other
    two Haldi frames (flash-fired) would have been pulled 1100-1700 K warm away from
    their as-shot values, the wrong direction.

EV is a light-LEVEL signal (how much light), not a light-COLOR signal (what color the
light is) — the two are only loosely correlated, and not reliably enough to write a
value a photographer will trust over their camera's own reading. The existing
`wb_skipped_no_anchor` / `wb_warning` mechanism (resolver.py, near the end of
`resolve_job`) already tells the photographer truthfully that WB was skipped and their
existing value was kept — see test_wb_offline_warning_surfaced below.
"""
from app.ingest.job_model import Frame, Job
from app.wb import resolver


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
    """A frame with no camera-neutral reading at all (RAW offline) but real EXIF fields —
    exactly the shape of frame the reverted estimate would have tried to classify."""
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


def test_low_ev_offline_frame_stays_untouched(monkeypatch):
    """f/2.8, 1/125s, ISO 3200 -> would have been bucketed 'indoor' by the reverted
    estimate. Must now stay None: no code path should write a value here."""
    _patch(monkeypatch, _FakePred())
    f = _offline_frame("IN", aperture="2.8", shutter="1/125", iso=3200)
    job = _job_with([f])
    resolver.resolve_job(job)

    assert job.frames[0].resolved_temp is None
    assert job.frames[0].resolved_tint is None


def test_flash_fired_offline_frame_stays_untouched(monkeypatch):
    """Flash-fired -> would have been bucketed 'indoor' by the reverted estimate, the
    exact heuristic real data showed pulling outdoor/evening flash frames ~1700 K warm."""
    _patch(monkeypatch, _FakePred())
    f = _offline_frame("FL", flash=True)
    job = _job_with([f])
    resolver.resolve_job(job)

    assert job.frames[0].resolved_temp is None
    assert job.frames[0].resolved_tint is None


def test_wb_offline_warning_surfaced(monkeypatch):
    """The truthful, existing warning mechanism must still fire when frames are skipped."""
    _patch(monkeypatch, _FakePred())
    f = _offline_frame("OFF")
    job = _job_with([f])
    job = resolver.resolve_job(job)

    assert job.clusters.get("wb_skipped_no_anchor") == 1
    assert job.clusters.get("wb_warning")
    assert "skipped" in job.clusters["wb_warning"].lower()
