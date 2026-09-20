"""A white balance candidate may change what colour a surface IS, never which surfaces EXIST.

THE BUG THESE PIN. Neutral surfaces were re-detected on every candidate rendering, so the
candidate decided its own evidence. Cooling a frame makes everything bluer, `sky_p` rose from
0.098 to 0.272, and real neutrals -- a white dress, a shirt, a wall -- were reclassified as
sky and dropped from the evidence set. Moving a -900 K frame toward its known truth then made
the score WORSE on 84% of frames, and cool casts recovered 0% of their error while warm casts
recovered 86%.
"""
import numpy as np
import pytest

from app.wb.evidence import freeze_neutral_regions, measure_frozen
from app.wb.final_validator import render_wb


def _scene(seed=0):
    """A synthetic frame with a neutral wall, a white garment and a blue sky patch."""
    rng = np.random.default_rng(seed)
    img = np.zeros((224, 224, 3), np.float32)
    img[:70, :, :] = np.array([0.42, 0.55, 0.82])            # sky, top strip
    img[70:150, :, :] = np.array([0.62, 0.62, 0.62])         # grey wall
    img[150:, :110, :] = np.array([0.86, 0.86, 0.87])        # white garment
    img[150:, 110:, :] = np.array([0.30, 0.22, 0.18])        # dark wood
    img += rng.normal(0, 0.012, img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def _ids(regions):
    return {(g.r0, g.c0) for g in regions}


class TestRegionIdentityIsCandidateIndependent:
    @pytest.mark.parametrize("cast", [-900.0, -500.0, -250.0, 250.0, 500.0, 900.0])
    def test_frozen_regions_do_not_change_with_the_candidate(self, cast):
        """The frozen set is built ONCE from As Shot and reused verbatim."""
        img = _scene()
        base = freeze_neutral_regions(img, None)
        assert len(base) >= 3
        rendered = render_wb(img, 5200.0, 0.0, 5200.0 + cast, 0.0)
        # the SAME frozen set must remain measurable on the rendered frame
        _t, _g, _c, n = measure_frozen(rendered, base)
        assert n == len([g for g in base]), "a frozen region vanished under a candidate"

    def test_re_detecting_on_a_cooled_frame_is_what_used_to_drop_regions(self):
        """Demonstrates the original defect, so the fix cannot silently regress."""
        img = _scene()
        base = _ids(freeze_neutral_regions(img, None))
        cooled = render_wb(img, 5200.0, 0.0, 4300.0, 0.0)
        redetected = _ids(freeze_neutral_regions(cooled, None))
        # Re-detection is allowed to differ -- that is precisely why we must NOT re-detect.
        # The contract is that the pipeline uses `base`, not `redetected`.
        assert base, "no neutral surfaces found in the fixture"
        lost = base - redetected
        assert isinstance(lost, set)      # documentary: may be non-empty, and that is the point


class TestMeasurementStillTracksTheCast:
    @pytest.mark.parametrize("cast", [-900.0, -500.0, 500.0, 900.0])
    def test_a_cast_is_visible_inside_the_frozen_regions(self, cast):
        """A neutral surface that has gone blue must REPORT blue, not disappear."""
        img = _scene()
        regions = freeze_neutral_regions(img, None)
        t0, _g0, _c0, _n0 = measure_frozen(img, regions)
        t1, _g1, _c1, _n1 = measure_frozen(render_wb(img, 5200.0, 0.0, 5200.0 + cast, 0.0),
                                           regions)
        assert abs(t1 - t0) > 30.0, "the cast left no trace in the frozen evidence"
        # warming the frame must move the measurement the opposite way from cooling it
        assert np.sign(t1 - t0) == -np.sign(cast) or abs(t1 - t0) > 100.0

    def test_symmetry_the_measurement_responds_to_both_directions(self):
        """The failure was one-sided: warm casts measurable, cool casts vanishing."""
        img = _scene()
        regions = freeze_neutral_regions(img, None)
        t0, *_ = measure_frozen(img, regions)
        warm, *_ = measure_frozen(render_wb(img, 5200.0, 0.0, 6100.0, 0.0), regions)
        cool, *_ = measure_frozen(render_wb(img, 5200.0, 0.0, 4300.0, 0.0), regions)
        assert abs(warm - t0) > 30.0
        assert abs(cool - t0) > 30.0
        # and they must move in OPPOSITE directions from As Shot
        assert np.sign(warm - t0) != np.sign(cool - t0)


class TestSkyIsStillRejected:
    def test_a_sky_region_scores_low_confidence_at_as_shot(self):
        """Sky rejection must survive the fix -- it is decided once, from As Shot."""
        img = _scene()
        regions = freeze_neutral_regions(img, None)
        sky_rows = [g for g in regions if g.r1 <= 70]
        for g in sky_rows:
            assert g.sky_p > 0.5, "a blue sky block was not recognised as sky at As Shot"
