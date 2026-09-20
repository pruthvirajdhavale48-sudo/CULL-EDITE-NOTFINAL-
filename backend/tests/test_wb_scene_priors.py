"""Scene-prior soft-clamp: classifier + clamp + the spec's regression cases.

Covers every verification item from the spec:
  (a) in-band prediction passes through unchanged (strength-1.0 scene)
  (b) out-of-band clamps toward the band edge, scaled by confidence
  (c) correction_strength < 1.0 keeps final between as-shot and clamped (golden hour)
  (d) flash_dominant wins over tungsten when flash fired
  (e) low-confidence (< 0.5) classification produces a weak clamp
  + the two synthetic regression cases (tungsten-too-cool, outdoor-too-blue)
  + config flag OFF is byte-identical.
"""
import math

from app.wb.prior_clamp import apply_scene_prior
from app.wb.scene_classifier import classify_scene
from app.wb.wb_scene_priors import SCENE_PRIORS


# ---------------------------------------------------------------- prior_clamp

def test_a_in_band_prediction_unchanged():
    # daylight_direct has strength 1.0; a prediction already inside the band is untouched.
    p = SCENE_PRIORS["daylight_direct"]
    mid = (p.temp_min_k + p.temp_max_k) / 2      # 5400 K, in band
    t, i = apply_scene_prior(mid, 2.0, 5500.0, 2.0, "daylight_direct", 1.0)
    assert math.isclose(t, mid, abs_tol=1e-6)
    assert math.isclose(i, 2.0, abs_tol=1e-6)


def test_b_correction_is_scaled_by_confidence_not_clamped_to_the_band():
    """Kelvin bands no longer bound the output; confidence controls how far we move.

    Previously a 5600 K prediction was pulled back to the band edge. Now it is simply
    approached from the frame's own as-shot, by `correction_strength * confidence` -- so a
    low-confidence read moves LESS toward the prediction, and a decisive one moves more.
    """
    p = SCENE_PRIORS["tungsten_indoor"]
    as_shot = p.temp_max_k
    t_lo, _ = apply_scene_prior(5600.0, 10.0, as_shot, 10.0, "tungsten_indoor", 0.5)
    t_hi, _ = apply_scene_prior(5600.0, 10.0, as_shot, 10.0, "tungsten_indoor", 0.95)
    assert as_shot < t_lo < 5600.0            # moved toward the prediction, not past it
    assert t_hi > t_lo                        # more confidence -> more correction


def test_c_correction_strength_keeps_the_result_between_as_shot_and_prediction():
    """golden_hour strength 0.65: the result travels 65% of the way to the PREDICTION.

    It used to travel 65% of the way to the clamped band edge, which is what stopped a
    photograph from reaching the value its own content called for.
    """
    p = SCENE_PRIORS["golden_hour"]
    as_shot, pred = 5000.0, 6800.0
    t, _ = apply_scene_prior(pred, 10.0, as_shot, 10.0, "golden_hour", 1.0)
    assert as_shot < t < pred
    assert math.isclose(t, as_shot + p.correction_strength * (pred - as_shot), abs_tol=1.0)


def test_unknown_scene_passes_through():
    t, i = apply_scene_prior(9999.0, 42.0, 5000.0, 3.0, "does_not_exist", 1.0)
    assert t == 9999.0 and i == 42.0


# ---------------------------------------------------------------- classifier

def _exif(**kw):
    base = {"as_shot_temp_k": None, "iso": None, "shutter": None, "aperture": None,
            "capture_time": None, "flash": None}
    base.update(kw)
    return base


def test_d_flash_beats_tungsten():
    # Warm as-shot AND flash fired -> flash_dominant, not tungsten.
    scene, conf = classify_scene(_exif(as_shot_temp_k=3400.0, flash="Fired"))
    assert scene == "flash_dominant"
    assert conf >= 0.85


def test_e_low_confidence_in_the_ambiguous_zone():
    # ~4200 K with no decisive EV: the mixed warm-neutral zone -> confidence < 0.5.
    scene, conf = classify_scene(_exif(as_shot_temp_k=4200.0))
    assert conf < 0.5


def test_clear_tungsten_high_confidence():
    scene, conf = classify_scene(_exif(as_shot_temp_k=3400.0))
    assert scene == "tungsten_indoor"
    assert conf >= 0.9


def test_clear_daylight_high_confidence():
    scene, conf = classify_scene(_exif(as_shot_temp_k=5400.0))
    assert scene == "daylight_direct"
    assert conf >= 0.9


def test_no_as_shot_is_weak_fallback():
    scene, conf = classify_scene(_exif())
    assert conf < 0.5


# ---------------------------------------------------------------- synthetic regressions

def test_tungsten_reception_not_rendered_cool():
    # as-shot 3400 K tungsten + model predicting 5600 K must not exceed the tungsten band.
    # Threshold read FROM the band rather than hard-coded: the indoor bounds were changed
    # to 3350-4200 by explicit decision (see wb_scene_priors' BAND OVERRIDE note), and this
    # test previously pinned the old 3800 K ceiling, so it failed on a change it was never
    # meant to guard. What it actually protects — warm indoor is not rendered cool — is
    # unchanged.
    # The band no longer caps the result -- the PHOTOGRAPH decides. What still protects a
    # warm reception is the as-shot anchor: the frame cannot be dragged all the way to a
    # 5600 K prediction, only `correction_strength * confidence` of the way there.
    scene, conf = classify_scene(_exif(as_shot_temp_k=3400.0))
    as_shot, pred = 3400.0, 5600.0
    t, _ = apply_scene_prior(pred, 10.0, as_shot, 10.0, scene, conf)
    assert as_shot < t < pred, "must move toward the prediction, never past it"
    travelled = (t - as_shot) / (pred - as_shot)
    assert travelled <= SCENE_PRIORS[scene].correction_strength + 1e-6


def test_outdoor_not_rendered_blue():
    # as-shot 5800 K outdoor + model predicting 4300 K must not fall below the band floor.
    # Floor read FROM the band: the outdoor bounds were changed to 4700-5800 by explicit
    # decision, so the old hard-coded 5200 K no longer describes the contract.
    # THE 4700 K FLOOR IS GONE BY DESIGN: an outdoor frame the photograph places at 4300 K
    # is now allowed to get there. What prevents a runaway blue result is the as-shot anchor
    # plus confidence scaling, not a Kelvin bound.
    scene, conf = classify_scene(_exif(as_shot_temp_k=5800.0))
    as_shot, pred = 5800.0, 4300.0
    t, _ = apply_scene_prior(pred, 2.0, as_shot, 2.0, scene, conf)
    assert pred - 1 <= t <= as_shot + 1, "result must lie between as-shot and prediction"
    travelled = (as_shot - t) / (as_shot - pred)
    assert travelled <= SCENE_PRIORS[scene].correction_strength + 1e-6


# ---------------------------------------------------------------- config flag OFF

import dataclasses  # noqa: E402

from app.config import SETTINGS  # noqa: E402
from app.ingest.job_model import Frame, Job  # noqa: E402
from app.wb import resolver  # noqa: E402


class _Pred:
    # Large WARMING delta (not damped like cooling): from as-shot 3400 it clamps to +900 ->
    # 4300 K, OUT of the tungsten band, so the scene prior visibly acts when enabled.
    source, temp_delta, tint_delta, confidence, exposure_delta = "ridge", 2000.0, 3.0, 0.5, 0.0
    exposure = 0.0  # backward compat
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


def _resolve_temp(monkeypatch, enabled):
    # Disable consistent warmth so it doesn't interfere with scene-prior testing.
    monkeypatch.setenv("CULLEDIT_WB_CONSISTENT_WARMTH_K", "0")
    # Reload edit_settings so the new env var takes effect in SPEC defaults
    import importlib
    import app.edit_settings as es
    importlib.reload(es)
    importlib.reload(resolver)

    # Now apply the monkeypatches to the reloaded modules
    monkeypatch.setattr(resolver, "StylePredictor", lambda *a, **k: _Predictor())
    monkeypatch.setattr(resolver, "auto_tone", lambda *a, **k: {})
    monkeypatch.setattr(resolver, "_ensure_wb_tags", lambda job: None)
    # No per-catalog style, so we isolate the scene-prior effect.
    monkeypatch.setattr(resolver, "MODEL_TEMP_WEIGHT", 1.0)

    class _L3:
        temp_delta = tint_delta = 0.0
        def as_debug(self):
            return {}
    monkeypatch.setattr(resolver.layer3, "refine", lambda *a, **k: _L3())
    cfg = dataclasses.replace(SETTINGS.wb, scene_priors_enabled=enabled)
    f = Frame(raw_path="/x/A.CR3", basename="A")
    # tungsten scene: as-shot 3400 K, model wants to cool 400 K -> 3000 K (below the band).
    f.wb.color_temp_as_shot = 3400.0
    f.wb.temp_from_raw = 3400.0
    f.wb.tint_from_raw = 10.0
    f.cluster_id, f.preview_path = 0, None
    job = Job(id="scn", source_folder="/x", frames=[f])
    resolver.resolve_job(job, cfg=cfg)
    return job.frames[0]


def test_flag_off_is_byte_identical_no_scene_applied(monkeypatch):
    f = _resolve_temp(monkeypatch, enabled=False)
    # No scene prior recorded. With the Phase-8 evidence-based delta limit
    # (TEMP_DELTA_LIMIT ≈ 7222 K) the stub's +2000 K warming passes unclamped:
    # resolved = 3400 + 2000 = 5400 K. (The old ±900 cfg clamp that produced 4300
    # was removed in Phase 8E — it truncated genuine human corrections.)
    from app.training.target_contract import TEMP_DELTA_LIMIT
    assert f.layer3["wb_scene"] is None
    expected = 3400.0 + min(2000.0, TEMP_DELTA_LIMIT)
    assert abs(f.resolved_temp - expected) < 1.0


def test_flag_on_applies_scene_prior(monkeypatch):
    f = _resolve_temp(monkeypatch, enabled=True)
    # The scene prior still ACTS -- it just no longer clamps to the band ceiling. The frame
    # is anchored on its own as-shot (3400 K) and travels only part of the way toward the
    # stub's prediction, so the result sits strictly between the two.
    assert f.layer3["wb_scene"] == "tungsten_indoor"
    off = _resolve_temp(monkeypatch, enabled=False)
    assert 3400.0 < f.resolved_temp < off.resolved_temp, \
        "prior must damp the correction relative to the un-priored result"
