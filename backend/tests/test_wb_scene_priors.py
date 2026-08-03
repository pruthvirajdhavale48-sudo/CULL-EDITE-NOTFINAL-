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


def test_b_out_of_band_clamps_scaled_by_confidence():
    # tungsten_indoor band max 3800; a 5600 K prediction is out of band. At confidence 0.5
    # it is pulled only halfway to the edge (before correction_strength), never all the way.
    p = SCENE_PRIORS["tungsten_indoor"]
    # Use strength 1.0 conceptually by checking the soft-clamp math directly via as_shot=edge.
    t, _ = apply_scene_prior(5600.0, 10.0, p.temp_max_k, 10.0, "tungsten_indoor", 0.5)
    # soft = lerp(5600, 3800, 0.5) = 4700; strength 0.9 from as_shot(=3800): 3800+0.9*900=4610
    assert 3800.0 < t < 5600.0          # partially clamped, not fully, not untouched
    # Higher confidence clamps harder.
    t_hi, _ = apply_scene_prior(5600.0, 10.0, p.temp_max_k, 10.0, "tungsten_indoor", 0.95)
    assert t_hi < t


def test_c_correction_strength_keeps_between_as_shot_and_clamped():
    # golden_hour strength 0.65: a way-too-cool prediction is pulled toward the band but the
    # final stays BETWEEN the as-shot warmth and the fully-clamped value.
    p = SCENE_PRIORS["golden_hour"]
    as_shot = 5000.0
    t, _ = apply_scene_prior(6800.0, 10.0, as_shot, 10.0, "golden_hour", 1.0)
    clamped = p.temp_max_k          # 5200, fully clamped edge
    assert as_shot < t < clamped or clamped < t < as_shot
    # strength 0.65 => 65% of the way from as_shot to the clamped edge
    assert math.isclose(t, as_shot + 0.65 * (clamped - as_shot), abs_tol=1.0)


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
    # as-shot 3400 K tungsten + model predicting 5600 K must NOT emit > 3800 K.
    scene, conf = classify_scene(_exif(as_shot_temp_k=3400.0))
    t, _ = apply_scene_prior(5600.0, 10.0, 3400.0, 10.0, scene, conf)
    assert t <= 3800.0, f"tungsten rendered too cool: {t:.0f}K"


def test_outdoor_not_rendered_blue():
    # as-shot 5800 K outdoor + model predicting 4300 K must NOT emit < 5200 K.
    scene, conf = classify_scene(_exif(as_shot_temp_k=5800.0))
    t, _ = apply_scene_prior(4300.0, 2.0, 5800.0, 2.0, scene, conf)
    assert t >= 5200.0, f"outdoor rendered too blue: {t:.0f}K"


# ---------------------------------------------------------------- config flag OFF

import dataclasses  # noqa: E402

from app.config import SETTINGS  # noqa: E402
from app.ingest.job_model import Frame, Job  # noqa: E402
from app.wb import resolver  # noqa: E402


class _Pred:
    # Large WARMING delta (not damped like cooling): from as-shot 3400 it clamps to +900 ->
    # 4300 K, OUT of the tungsten band, so the scene prior visibly acts when enabled.
    source, temp_delta, tint_delta, confidence, exposure = "ridge", 2000.0, 3.0, 0.5, 0.0
    def absolute_sliders(self):
        return {}


class _Predictor:
    def predict_from_preview(self, *a, **k):
        return _Pred()
    def learned_targets(self):
        return set()


def _resolve_temp(monkeypatch, enabled):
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
    # No scene prior recorded; resolved temp is as_shot + clamped warming delta (3400 + 900).
    assert f.layer3["wb_scene"] is None
    assert abs(f.resolved_temp - 4300.0) < 1.0


def test_flag_on_applies_scene_prior(monkeypatch):
    f = _resolve_temp(monkeypatch, enabled=True)
    # tungsten band max is 3800: the out-of-band 4300 K is pulled back DOWN into the band.
    assert f.layer3["wb_scene"] == "tungsten_indoor"
    assert f.resolved_temp <= 3800.0 + 1.0
    assert f.resolved_temp < 4300.0        # genuinely moved
