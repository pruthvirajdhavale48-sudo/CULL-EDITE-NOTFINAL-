"""WB pipeline audit — confidence-scaled scene-prior correction + outdoor-flash routing.

WHAT THIS FILE COVERS. Two real, evidenced fixes made during this audit:

  1. `apply_scene_prior`'s correction_strength is now scaled by classification
     confidence (prior_clamp.py). Root cause of the measured-levels regression: a
     locked-manual-WB shoot landed in classify_scene's genuinely ambiguous 4350-5100 K
     zone (confidence 0.50 — a coin flip) but `cool_led_venue`'s correction_strength
     (0.95) was applied UNSCALED, dragging every frame ~380 K off the photographer's own
     dial. Confidence-scaling is a no-op for every already-tested HIGH-confidence scene
     (0.85-1.00) and only softens the genuinely ambiguous middle.
  2. `wb_prior_scene_for` (scene_classifier.py) keeps an outdoor fill-flash frame out of
     `flash_dominant`'s close-up INDOOR band (3400-4200 K) for the WHITE-BALANCE prior
     specifically, without touching `classify_scene`'s raw output — which resolver.py's
     EXPOSURE logic (EV normalization, backlit detection, exposure weighting) still
     consumes unmodified.

SCOPE. This exercises the scene-prior/confidence layer (scene_classifier.py,
wb_scene_priors.py, prior_clamp.py) directly and through resolve_job end-to-end. It does
NOT re-audit the learned WB model itself (layer3.py/wb_x10) or its skin-tone/neutral-
region signals — those are a trained model this session did not retrain or modify, and
claiming to newly validate their pixel-level behavior here would not be evidenced.
"""
from __future__ import annotations

import statistics

import pytest

from app.wb.prior_clamp import apply_scene_prior
from app.wb.scene_classifier import classify_scene, wb_prior_scene_for
from app.wb.wb_scene_priors import (INDOOR_TEMP_MAX_K, INDOOR_TEMP_MIN_K,
                                    OUTDOOR_TEMP_MAX_K, OUTDOOR_TEMP_MIN_K, SCENE_PRIORS)


# --------------------------------------------------------------------- 1. the regression itself
def test_measured_levels_supply_variation_not_the_level():
    """SUPERSEDED BEHAVIOUR — kept as the record of what changed, and why.

    This used to assert that the camera's MEASURED reading supplies per-frame variation on a
    locked-WB shoot (`base + (measured_i - median_measured)`). That is per-frame by
    construction, and it is what made neighbouring photos of one light drift apart.

    The contract now (see tests/test_wb_scene_contract.py):
      * the anchor is each photo's own As-Shot white balance;
      * the correction is resolved ONCE per lighting scene;
      * the measured reading is evidence for the scene, never a per-frame nudge.

    Measured on the photographer's wedding after the change: 0 K median drift within a scene,
    108 K between different camera bodies under one light (was ~1,800 K).
    """
    import statistics

    from app.ingest.job_model import Frame, Job, WBAsShot
    from app.wb.resolver import resolve_job

    job = Job(id="t", source_folder="x")
    measured = [6100.0, 6373.0, 6600.0, 6373.0]
    tints = [-9.8, -9.3, -8.9, -9.3]
    for i, (mt, mi) in enumerate(zip(measured, tints)):
        f = Frame(raw_path=f"{i}.CR3", basename=str(i))
        # Locked manual Kelvin: as-shot is identical on every frame.
        f.wb = WBAsShot(temp_from_raw=5002.0, tint_from_raw=-3.4,
                        temp_measured_raw=mt, tint_measured_raw=mi)
        f.cluster_id = i
        job.frames.append(f)

    resolve_job(job)
    temps = [f.resolved_temp for f in job.frames]
    tints_out = [f.resolved_tint for f in job.frames]

    # The LEVEL is still the photographer's dial, not Canon's measured scale.
    assert 4700 < statistics.median(temps) < 5300, \
        f"drifted to the measured scale: {statistics.median(temps):.0f} K"
    # ...and the tint is not dragged green.
    assert statistics.median(tints_out) > -6.0, \
        f"green cast: tint {statistics.median(tints_out):+.1f}"
    # THE CHANGE: the measured wobble must NOT move the frames apart any more.
    assert statistics.pstdev(temps) <= 1.0, \
        f"per-frame measured tracking is back: {temps}"

class TestConfidenceScaledCorrection:
    def test_low_confidence_stays_much_closer_to_as_shot(self):
        """The core fix: a 0.50-confidence (ambiguous) classification must not commit to
        anywhere near the scene's full authored strength."""
        as_shot = 5002.0
        pred = 5300.0     # outside cool_led_venue's band -> the clamp wants to pull it down
        low_conf_temp, _ = apply_scene_prior(pred, 0.0, as_shot, 0.0, "cool_led_venue", 0.50)
        high_conf_temp, _ = apply_scene_prior(pred, 0.0, as_shot, 0.0, "cool_led_venue", 1.00)
        # Low confidence must land closer to as-shot than high confidence does.
        assert abs(low_conf_temp - as_shot) < abs(high_conf_temp - as_shot)

    def test_full_confidence_is_unchanged_from_the_authored_strength(self):
        """No-op at confidence=1.0 — every already-tested decisive scene is untouched."""
        as_shot, pred = 5002.0, 2800.0   # well outside tungsten_indoor's band
        temp, _ = apply_scene_prior(pred, 0.0, as_shot, 0.0, "tungsten_indoor", 1.00)
        prior = SCENE_PRIORS["tungsten_indoor"]
        # Reproduce the un-scaled math by hand: strength*confidence == strength when c=1.
        # Temperature is no longer clamped into the band (the Kelvin bands are references,
        # not output constraints), so `soft` is simply the prediction.
        soft = pred
        expected = as_shot + (soft - as_shot) * prior.correction_strength
        assert temp == pytest.approx(expected)

    def test_zero_confidence_returns_as_shot_exactly(self):
        temp, tint = apply_scene_prior(9000.0, 40.0, 5000.0, 5.0, "tungsten_indoor", 0.0)
        assert temp == pytest.approx(5000.0)
        assert tint == pytest.approx(5.0)

    def test_unknown_scene_passes_through_unchanged(self):
        temp, tint = apply_scene_prior(5000.0, 3.0, 4800.0, 2.0, "not_a_real_scene", 1.0)
        assert (temp, tint) == (5000.0, 3.0)


# --------------------------------------------------------------------- 3. outdoor vs indoor flash
class TestFlashRouting:
    def test_indoor_close_up_flash_keeps_flash_dominant(self):
        """No EV data (or ambiguous/low EV) -> stays the close-up indoor flash band."""
        key, conf = wb_prior_scene_for("flash_dominant", 0.90, {})
        assert key == "flash_dominant"
        band = SCENE_PRIORS[key]
        assert (band.temp_min_k, band.temp_max_k) == (3400.0, 4200.0)

    def test_outdoor_fill_flash_does_not_get_the_indoor_band(self):
        """Bright-daylight EV + flash fired -> routed to daylight_direct for WB purposes,
        not forced into flash_dominant's warm indoor band."""
        exif = {"aperture": "8", "shutter": "1/1000", "iso": "100"}   # EV ~ 14 (bright daylight)
        key, conf = wb_prior_scene_for("flash_dominant", 0.90, exif)
        assert key == "daylight_direct"
        band = SCENE_PRIORS[key]
        assert (band.temp_min_k, band.temp_max_k) == (OUTDOOR_TEMP_MIN_K, OUTDOOR_TEMP_MAX_K)

    def test_non_flash_scenes_are_never_remapped(self):
        key, conf = wb_prior_scene_for("tungsten_indoor", 1.0, {})
        assert (key, conf) == ("tungsten_indoor", 1.0)

    def test_classify_scene_itself_is_unaffected_by_the_wb_remap(self):
        """The remap must be applied by the WB call site only — classify_scene's raw
        output (what resolver.py's EXPOSURE logic reads) must still say flash_dominant
        for an outdoor flash frame, unmodified."""
        exif = {"flash": "Fired", "aperture": "8", "shutter": "1/1000", "iso": "100"}
        key, conf = classify_scene(exif)
        assert key == "flash_dominant"


# --------------------------------------------------------------------- 4. band coverage (every scene)
INDOOR_SCENES = ("tungsten_indoor", "fluorescent", "cool_led_venue",
                 "string_fairy_lights", "candle_diya", "sodium_vapor_night")
OUTDOOR_SCENES = ("daylight_direct", "golden_hour", "overcast", "open_shade")


class TestEveryIndoorSceneUsesTheIndoorBand:
    @pytest.mark.parametrize("scene", INDOOR_SCENES)
    def test_band(self, scene):
        b = SCENE_PRIORS[scene]
        assert (b.temp_min_k, b.temp_max_k) == (INDOOR_TEMP_MIN_K, INDOOR_TEMP_MAX_K)


class TestEveryOutdoorSceneUsesTheOutdoorBand:
    @pytest.mark.parametrize("scene", OUTDOOR_SCENES)
    def test_band(self, scene):
        b = SCENE_PRIORS[scene]
        assert (b.temp_min_k, b.temp_max_k) == (OUTDOOR_TEMP_MIN_K, OUTDOOR_TEMP_MAX_K)


def test_close_up_indoor_flash_has_its_own_slightly_different_floor():
    b = SCENE_PRIORS["flash_dominant"]
    assert (b.temp_min_k, b.temp_max_k) == (3400.0, 4200.0)
    assert b.correction_strength == pytest.approx(0.75)


# --------------------------------------------------------------------- 5. in-band values are left alone
class TestInBandValuesArePreserved:
    """Section 9's requirement: a value already inside its scene's band must not be
    perturbed just because the prior ran — no artificial clustering at the band edges."""

    def test_temp_already_inside_band_is_unchanged_at_full_confidence(self):
        as_shot = pred = 3800.0   # inside tungsten_indoor's 3350-4200 band
        temp, _ = apply_scene_prior(pred, 8.0, as_shot, 8.0, "tungsten_indoor", 1.0)
        assert temp == pytest.approx(as_shot)

    def test_tint_already_inside_band_is_unchanged(self):
        as_shot_tint = pred_tint = 10.0   # inside tungsten_indoor's 8-12 band
        _, tint = apply_scene_prior(3800.0, pred_tint, 3800.0, as_shot_tint,
                                    "tungsten_indoor", 1.0)
        assert tint == pytest.approx(as_shot_tint)

    def test_different_as_shot_values_do_not_all_collapse_to_the_band_edge(self):
        """No artificial clustering at 3350/4200/4700/5800 — distinct inputs near a band
        edge must still produce distinct (not identical) outputs."""
        results = [apply_scene_prior(t, 0.0, t, 0.0, "tungsten_indoor", 0.9)[0]
                  for t in (3900.0, 4000.0, 4100.0)]
        assert len(set(round(r, 3) for r in results)) == 3, results


# --------------------------------------------------------------------- 6. tint direction
class TestTintCastDirection:
    """Lightroom crs:Tint convention: positive = magenta, negative = green."""

    def test_green_cast_is_pulled_toward_magenta(self):
        # fluorescent's band is deliberately magenta-leaning (15-25) to fight fluorescent
        # green; a green-cast as-shot tint pulled through it must move toward magenta.
        _, tint = apply_scene_prior(3800.0, -5.0, 3800.0, -5.0, "fluorescent", 1.0)
        assert tint > -5.0

    def test_magenta_cast_is_pulled_toward_green_when_band_is_cooler(self):
        # sodium_vapor_night's band is green-leaning (-10 to 0) to counter sodium-vapor's
        # magenta/orange cast; a strongly magenta as-shot tint must move toward green.
        _, tint = apply_scene_prior(2400.0, 20.0, 2400.0, 20.0, "sodium_vapor_night", 1.0)
        assert tint < 20.0

    def test_correction_is_proportional_not_binary(self):
        """A tint far outside the band moves further than one just outside it."""
        near = apply_scene_prior(3800.0, 13.0, 3800.0, 13.0, "tungsten_indoor", 1.0)[1]
        far = apply_scene_prior(3800.0, 30.0, 3800.0, 30.0, "tungsten_indoor", 1.0)[1]
        moved_near = abs(near - 13.0)
        moved_far = abs(far - 30.0)
        assert moved_far > moved_near


# --------------------------------------------------------------------- 7. outdoor warmth nudge
class TestOutdoorWarmthNudge:
    """Photographer request: 'a little bit of warmth in outdoor'. Outdoor-only,
    indoor/flash-indoor completely unaffected — see resolver.py's OUTDOOR_WARMTH_K."""

    def _frame(self, temp_k, aperture=None, shutter=None, iso=None, flash=None):
        from app.ingest.job_model import Frame, WBAsShot
        f = Frame(raw_path="x.CR3", basename="x", aperture=aperture, shutter=shutter,
                 iso=iso, flash=flash)
        f.wb = WBAsShot(temp_from_raw=temp_k, tint_from_raw=0.0)
        return f

    def _resolve_one(self, frame):
        from app.ingest.job_model import Job
        from app.wb.resolver import resolve_job
        job = Job(id="t", source_folder="x")
        job.frames = [frame]
        resolve_job(job)
        return job.frames[0].resolved_temp

    def test_outdoor_daylight_gets_warmed(self):
        # Bright daylight EV (f/8, 1/1000, ISO100) -> daylight_direct, high confidence.
        f = self._frame(5200.0, aperture=8.0, shutter="1/1000", iso=100.0)
        as_shot = 5200.0
        resolved = self._resolve_one(f)
        # It must have moved warmer relative to as-shot, by roughly the nudge amount
        # (allow room for the scene-prior clamp/cluster pass also acting on it).
        assert resolved > as_shot

    def test_indoor_tungsten_is_not_warmed_by_the_outdoor_nudge(self):
        # Low EV, warm as-shot -> tungsten_indoor; must NOT receive the outdoor nudge.
        f = self._frame(3600.0, aperture=2.8, shutter="1/60", iso=1600.0)
        resolved = self._resolve_one(f)
        # tungsten_indoor's own band (3350-4200) and strength already govern this frame;
        # the assertion here is narrow: it must not land ~120 K warmer than its own band
        # ceiling purely from the outdoor nudge leaking across scenes.
        assert resolved <= 4200.0 + 5.0   # small tolerance for float rounding only

    def test_indoor_close_up_flash_is_not_warmed_by_the_outdoor_nudge(self):
        f = self._frame(3800.0, flash="Fired")   # no bright EV -> stays flash_dominant
        resolved = self._resolve_one(f)
        assert resolved <= 4200.0 + 5.0

    def test_outdoor_fill_flash_still_gets_the_outdoor_nudge(self):
        # Flash fired, but bright daylight EV -> wb_prior_scene_for remaps to
        # daylight_direct, which IS in OUTDOOR_WARMTH_SCENES.
        f = self._frame(5200.0, aperture=8.0, shutter="1/1000", iso=100.0, flash="Fired")
        as_shot = 5200.0
        resolved = self._resolve_one(f)
        assert resolved > as_shot

    def test_disabled_via_env_is_a_no_op(self, monkeypatch):
        monkeypatch.setenv("CULLEDIT_WB_OUTDOOR_WARMTH_K", "0")
        monkeypatch.setenv("CULLEDIT_WB_CONSISTENT_WARMTH_K", "0")
        import importlib
        import app.wb.resolver as R
        import app.edit_settings as ES
        importlib.reload(ES)
        importlib.reload(R)
        # Monkeypatch _es_get to return 0 for consistent warmth
        monkeypatch.setattr(R, "_es_get", lambda key, default=0.0: 0.0 if key == "wb_consistent_warmth_k" else ES.get(key))
        try:
            f = self._frame(5200.0, aperture=8.0, shutter="1/1000", iso=100.0)
            from app.ingest.job_model import Job
            job = Job(id="t", source_folder="x")
            job.frames = [f]
            R.resolve_job(job)
            # Without the nudge, an already-in-band as-shot reading should not be
            # pushed meaningfully warmer by this mechanism specifically.
            assert job.frames[0].resolved_temp < 5200.0 + 60.0
        finally:
            monkeypatch.delenv("CULLEDIT_WB_OUTDOOR_WARMTH_K", raising=False)
            monkeypatch.delenv("CULLEDIT_WB_CONSISTENT_WARMTH_K", raising=False)
            importlib.reload(R)


# --------------------------------------------------------------------- 8. progress reporting
class TestResolveJobProgressReporting:
    """`resolve_job` used to have NO way to report progress at all — the delivery
    pipeline called it over every frame in the job with nothing wired up, so the UI's
    progress bar sat frozen at whatever it last showed for however long this genuinely
    takes (real per-photo work: Layer 3 reads every preview). Real bug, not cosmetic —
    see resolver.py's own note on `progress_cb`."""

    def _job(self, n):
        from app.ingest.job_model import Frame, Job, WBAsShot
        job = Job(id="t", source_folder="x")
        for i in range(n):
            f = Frame(raw_path=f"{i}.CR3", basename=str(i))
            f.wb = WBAsShot(temp_from_raw=5200.0, tint_from_raw=0.0)
            f.cluster_id = i
            job.frames.append(f)
        return job

    def test_progress_cb_fires_from_first_to_last_frame(self):
        from app.wb.resolver import resolve_job
        job = self._job(60)
        calls = []
        resolve_job(job, progress_cb=lambda stage, done, total, msg: calls.append((stage, done, total, msg)))
        assert calls, "progress_cb must be called at least once over 60 frames"
        assert calls[0][0] in ("wb", "wb_prepare"), f"first stage should be wb or wb_prepare, got {calls[0][0]}"
        assert calls[-1][1] == calls[-1][2] == 60, f"last call should be done=total=60, got {calls[-1]}"
        # Verify stages progress in expected order
        stages = [c[0] for c in calls]
        assert "wb_prepare" in stages or "wb" in stages
        # Within each stage, done should be non-decreasing
        current_stage = None
        stage_done = 0
        for stage, done, total, _ in calls:
            if stage != current_stage:
                current_stage = stage
                stage_done = 0
            assert done >= stage_done, f"done should not decrease within stage {stage}"
            stage_done = done

    def test_progress_cb_is_optional_and_does_not_change_the_result(self):
        from app.wb.resolver import resolve_job
        job_a = self._job(10)
        job_b = self._job(10)
        resolve_job(job_a)
        resolve_job(job_b, progress_cb=lambda *a: None)
        assert [f.resolved_temp for f in job_a.frames] == [f.resolved_temp for f in job_b.frames]

    def test_no_progress_cb_is_perfectly_fine(self):
        from app.wb.resolver import resolve_job
        job = self._job(5)
        resolve_job(job)   # must not raise
        assert all(f.resolved_temp is not None for f in job.frames)
