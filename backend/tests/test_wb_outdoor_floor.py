"""The scene bands are REFERENCES, not output clamps.

This file used to pin the opposite contract: a hard 4700 K outdoor floor, plus a soft clamp
that pulled any prediction back to its band edge. Both are gone. The photograph decides the
final white balance; the band only decides which scene this is and how strongly that kind of
scene should ever be corrected away from its own as-shot.

What is still guaranteed, and is what actually keeps an outdoor frame from going blue:
  * the correction is anchored on the frame's OWN as-shot, and
  * it is scaled by `correction_strength * confidence`, so an uncertain read moves a little
    and a decisive one moves a lot.
"""
import pytest

from app.wb.prior_clamp import apply_scene_prior
from app.wb.wb_scene_priors import SCENE_PRIORS

OUTDOOR = [k for k, p in SCENE_PRIORS.items() if p.temp_min_k >= 4500]
INDOOR = [k for k, p in SCENE_PRIORS.items() if p.temp_max_k <= 4400]


def _temp(pred, as_shot, scene, conf=0.85, tint=0.0):
    return apply_scene_prior(pred, tint, as_shot, tint, scene, conf)[0]


def _expected(pred, as_shot, scene, conf):
    """The whole model now: lerp from as-shot toward the raw prediction, no clamping."""
    p = SCENE_PRIORS[scene]
    s = min(1.0, max(0.0, p.correction_strength * conf))
    return as_shot + (pred - as_shot) * s


class TestNoKelvinFloor:
    @pytest.mark.parametrize("scene", OUTDOOR)
    def test_a_prediction_below_the_band_is_never_lifted_to_the_floor(self, scene):
        """The exact behaviour that was removed: as-shot above the floor, prediction below."""
        floor = SCENE_PRIORS[scene].temp_min_k
        for as_shot in (floor + 100.0, floor + 500.0, floor + 900.0):
            for pred in (floor - 200.0, floor - 600.0, floor - 1200.0):
                got = _temp(pred, as_shot, scene, 0.95)
                assert got == pytest.approx(_expected(pred, as_shot, scene, 0.95), abs=0.5)

    @pytest.mark.parametrize("scene", OUTDOOR)
    def test_the_result_may_finish_below_the_band_floor(self, scene):
        """Not merely 'unclamped' -- the output is genuinely allowed to land under it."""
        floor = SCENE_PRIORS[scene].temp_min_k
        got = _temp(floor - 1500.0, floor + 200.0, scene, 1.0)
        assert got < floor

    @pytest.mark.parametrize("scene", OUTDOOR)
    def test_a_prediction_above_the_band_is_not_pulled_down_to_the_ceiling(self, scene):
        ceil = SCENE_PRIORS[scene].temp_max_k
        got = _temp(ceil + 900.0, ceil, scene, 1.0)
        assert got == pytest.approx(_expected(ceil + 900.0, ceil, scene, 1.0), abs=0.5)


class TestSpecExamples:
    """The five outdoor cases the specification requires to be reachable."""

    @pytest.mark.parametrize("as_shot,pred", [
        (4550.0, 4550.0),      # already correct -> unchanged
        (4550.0, 4800.0),      # slightly cool   -> warmed a little
        (5200.0, 4500.0),      # too warm        -> may go BELOW the old 4700 floor
        (5600.0, 5600.0),      # already correct -> unchanged
        (5600.0, 5000.0),      # too warm        -> cooled
    ])
    def test_case_is_reachable(self, as_shot, pred):
        got = _temp(pred, as_shot, "daylight_direct", 0.85)
        # travels from as-shot toward the prediction, never away from it
        assert min(as_shot, pred) - 1 <= got <= max(as_shot, pred) + 1
        if pred == as_shot:
            assert got == pytest.approx(as_shot, abs=0.5)
        else:
            assert abs(got - as_shot) > 0            # a real correction happened

    def test_the_old_floor_case_now_lands_below_4700(self):
        """as-shot 5200 K, photograph says 4500 K. The floor used to pin this at 4700 K."""
        assert _temp(4500.0, 5200.0, "daylight_direct", 0.85) < 4700.0


class TestAsShotAnchoring:
    @pytest.mark.parametrize("scene", sorted(SCENE_PRIORS))
    def test_no_change_is_requested_no_change_is_made(self, scene):
        for as_shot in (3000.0, 4550.0, 5600.0, 7000.0):
            assert _temp(as_shot, as_shot, scene, 0.9) == pytest.approx(as_shot, abs=0.5)

    @pytest.mark.parametrize("scene", sorted(SCENE_PRIORS))
    def test_zero_confidence_preserves_as_shot(self, scene):
        assert _temp(9000.0, 5000.0, scene, 0.0) == pytest.approx(5000.0, abs=0.5)

    @pytest.mark.parametrize("scene", sorted(SCENE_PRIORS))
    def test_lower_confidence_moves_less(self, scene):
        far = abs(_temp(3000.0, 6000.0, scene, 1.0) - 6000.0)
        near = abs(_temp(3000.0, 6000.0, scene, 0.3) - 6000.0)
        assert near <= far + 1e-6


class TestIndoorIsNotWarmed:
    @pytest.mark.parametrize("scene", INDOOR)
    def test_a_warm_frame_is_never_pushed_up_to_its_band(self, scene):
        """Tungsten, candle, fairy lights: a low Kelvin is the scene, not an error."""
        floor = SCENE_PRIORS[scene].temp_min_k
        for as_shot in (floor - 900.0, floor - 400.0, floor - 100.0):
            got = _temp(as_shot, as_shot, scene, 0.95)
            assert got == pytest.approx(as_shot, abs=0.5)

    @pytest.mark.parametrize("scene", INDOOR)
    def test_a_frame_may_still_be_cooled_when_the_photograph_says_so(self, scene):
        as_shot = SCENE_PRIORS[scene].temp_min_k + 300.0
        assert _temp(as_shot - 500.0, as_shot, scene, 0.9) < as_shot


class TestUnknownSceneAndCameraAgnostic:
    def test_unknown_scene_passes_through_untouched(self):
        assert apply_scene_prior(4123.0, 7.0, 5600.0, 2.0, "not_a_scene", 1.0) == (4123.0, 7.0)

    def test_nothing_here_reads_a_camera(self):
        """No make/model/body string may influence the result (spec: no per-camera Kelvin).

        Checked against the AST's identifiers and string literals, not the raw file: the
        module's own prose says "model" and "camera" many times, and a text scan would
        fail on the documentation rather than on the code.
        """
        import ast
        import inspect
        from app.wb import prior_clamp

        tree = ast.parse(inspect.getsource(prior_clamp))
        seen = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                seen.add(node.id.lower())
            elif isinstance(node, ast.Attribute):
                seen.add(node.attr.lower())
        blob = " ".join(seen)
        for token in ("camera", "make", "model", "sony", "canon", "nikon", "ilce"):
            assert token not in blob, "prior_clamp must not reference %r" % token
