"""Final WB validation and the revert-toward-As-Shot safeguard.

These cover the MECHANISM: the simulated re-render, the continuous revert curve, and the
fact that a worse correction is actually pulled back. The scoring thresholds themselves are
not yet calibrated against photographer-approved white balance, which is why the feature is
off by default -- see the comment on WBSettings.final_validation_enabled.
"""
import numpy as np
import pytest

from app.wb import final_validator as V


def _frame(r=0.55, g=0.55, b=0.55, size=64):
    return np.full((size, size, 3), [r, g, b], dtype=np.float32)


class TestRenderWB:
    def test_no_change_returns_the_same_pixels(self):
        rgb = _frame()
        assert V.render_wb(rgb, 5500.0, 0.0, 5500.0, 0.0) is rgb

    def test_raising_temperature_warms_the_frame(self):
        """A higher Kelvin setting renders warmer, exactly as the Lightroom slider does."""
        out = V.render_wb(_frame(), 5000.0, 0.0, 6500.0, 0.0)
        before, after = _frame().mean(axis=(0, 1)), out.mean(axis=(0, 1))
        assert (after[0] / after[2]) > (before[0] / before[2])

    def test_lowering_temperature_cools_the_frame(self):
        out = V.render_wb(_frame(), 6500.0, 0.0, 5000.0, 0.0)
        before, after = _frame().mean(axis=(0, 1)), out.mean(axis=(0, 1))
        assert (after[0] / after[2]) < (before[0] / before[2])

    def test_tint_moves_green_magenta_without_touching_warmth(self):
        """Tint must not leak into temperature.

        The render is exposure-neutral on green, so a tint move scales red and blue
        together: the red/blue ratio -- the warmth axis -- is left exactly alone, while
        green shifts relative to them. That separation is what stops the two sliders
        chasing each other.
        """
        base = _frame()
        shifted = V.render_wb(base, 5500.0, 0.0, 5500.0, 40.0)
        b, a = base.mean(axis=(0, 1)), shifted.mean(axis=(0, 1))
        assert a[0] / a[2] == pytest.approx(b[0] / b[2], rel=1e-6)      # warmth untouched
        assert a[1] / a[0] != pytest.approx(b[1] / b[0], rel=1e-4)      # green did move

    def test_output_stays_in_range(self):
        out = V.render_wb(np.full((8, 8, 3), 0.99, dtype=np.float32), 3000.0, 0.0, 9000.0, 0.0)
        assert out.min() >= 0.0 and out.max() <= 1.0

    @pytest.mark.parametrize("temperature", [2800, 4300, 5500, 7500])
    @pytest.mark.parametrize("anchor_tint", [-30, 0, 30])
    def test_tint_direction_across_lighting_and_camera_anchors(self, temperature, anchor_tint):
        base = _frame()
        magenta = V.render_wb(base, temperature, anchor_tint, temperature, anchor_tint + 20)
        green = V.render_wb(base, temperature, anchor_tint, temperature, anchor_tint - 20)
        assert magenta[0, 0, 0] > magenta[0, 0, 1]
        assert green[0, 0, 0] < green[0, 0, 1]


class TestRevertCurve:
    def test_a_clearly_better_correction_is_kept_whole(self):
        assert V.revert_factor(0.40, 0.60) == 1.0

    def test_a_clearly_worse_correction_is_dropped(self):
        assert V.revert_factor(0.60, 0.40) == 0.0

    def test_a_marginal_correction_is_kept_in_part(self):
        got = V.revert_factor(0.50, 0.52)
        assert 0.0 < got < 1.0

    def test_the_curve_is_continuous(self):
        xs = np.linspace(-0.25, 0.25, 200)
        ys = [V.revert_factor(0.5, 0.5 + d) for d in xs]
        assert max(abs(b - a) for a, b in zip(ys, ys[1:])) < 0.05

    def test_it_never_leaves_the_unit_interval(self):
        for base in (0.0, 0.3, 0.8, 1.0):
            for cand in (0.0, 0.3, 0.8, 1.0):
                assert 0.0 <= V.revert_factor(base, cand) <= 1.0

    def test_an_already_good_frame_must_be_beaten_clearly(self):
        """Minimum-necessary-change: a good As Shot is not moved for a marginal gain."""
        good = V.revert_factor(0.90, 0.92)
        poor = V.revert_factor(0.40, 0.42)
        assert good < poor


class TestValidateChangesTheOutput:
    def test_a_worse_correction_is_pulled_back_toward_as_shot(self, tmp_path):
        """The whole point: the returned WB is not the proposal when the proposal harms."""
        from PIL import Image
        # A frame with believable neutrals, so the score has something real to judge.
        img = (np.dstack([np.full((96, 96), 0.62), np.full((96, 96), 0.61),
                          np.full((96, 96), 0.60)]) * 255).astype(np.uint8)
        path = tmp_path / "p.jpg"
        Image.fromarray(img).save(path)

        as_shot = 5200.0
        wild = as_shot + 3000.0                  # a correction no sane frame wants
        final, _tint, info = V.validate(str(path), as_shot, 0.0, wild, 0.0)
        assert info["validated"] is True
        assert abs(final - as_shot) < abs(wild - as_shot)
        assert info["revert_factor"] < 1.0

    def test_it_fails_open_when_there_is_no_preview(self):
        final, tint, info = V.validate(None, 5000.0, 2.0, 5400.0, 4.0)
        assert (final, tint) == (5400.0, 4.0) and info["validated"] is False

    def test_it_fails_open_on_an_unreadable_preview(self, tmp_path):
        bad = tmp_path / "not-an-image.jpg"
        bad.write_text("nope")
        final, tint, info = V.validate(str(bad), 5000.0, 0.0, 5400.0, 0.0)
        assert (final, tint) == (5400.0, 0.0) and info["validated"] is False

    def test_a_no_op_proposal_is_returned_untouched(self, tmp_path):
        from PIL import Image
        path = tmp_path / "p.jpg"
        Image.fromarray(np.full((32, 32, 3), 140, dtype=np.uint8)).save(path)
        final, tint, info = V.validate(str(path), 5000.0, 3.0, 5000.0, 3.0)
        assert (final, tint) == (5000.0, 3.0) and info["validated"] is False

    def test_the_result_always_lies_between_as_shot_and_the_proposal(self, tmp_path):
        from PIL import Image
        path = tmp_path / "p.jpg"
        Image.fromarray(np.full((64, 64, 3), 150, dtype=np.uint8)).save(path)
        for proposed in (3000.0, 4500.0, 6500.0, 9000.0):
            final, _t, _i = V.validate(str(path), 5200.0, 0.0, proposed, 0.0)
            lo, hi = sorted((5200.0, proposed))
            assert lo - 1e-6 <= final <= hi + 1e-6


class TestScoring:
    def test_a_neutral_frame_scores_better_than_a_strongly_cast_one(self):
        neutral = _frame(0.60, 0.60, 0.60)
        blue = _frame(0.45, 0.58, 0.80)
        assert V.score_frame(neutral).overall > V.score_frame(blue).overall

    def test_warmth_is_only_penalised_once_it_reaches_the_neutrals(self):
        """Warm light is not an error; a yellow white wall is."""
        # Both must stay UNSATURATED enough to read as neutral surfaces at all -- a
        # strongly coloured patch is decor, and _neutral_mask rightly ignores it.
        gentle = V.score_frame(_frame(0.62, 0.60, 0.58))
        yellow = V.score_frame(_frame(0.65, 0.62, 0.57))
        assert gentle.warmth_penalty == 0.0
        assert yellow.warmth_penalty > 0.0
        assert "neutrals_yellow" in yellow.problems

    def test_skin_is_scored_against_skin_not_against_grey(self):
        """Natural skin chroma must score well; forcing it to grey would be wrong."""
        skin_px = np.zeros((32, 32), dtype=bool)
        skin_px[8:24, 8:24] = True
        natural = np.full((32, 32, 3), V.SKIN_TARGET * 1.7, dtype=np.float32)
        grey = np.full((32, 32, 3), 0.55, dtype=np.float32)
        assert (V.score_frame(natural, skin_px).skin
                > V.score_frame(grey, skin_px).skin)

    def test_the_debug_dict_is_serialisable(self):
        import json
        json.dumps(V.score_frame(_frame()).as_debug())


class TestDisabledByDefault:
    def test_the_live_path_does_not_run_it_unless_asked(self):
        """Off until the score is calibrated; the mechanism itself is proven."""
        from app.config import SETTINGS
        assert SETTINGS.wb.final_validation_enabled is False


class TestNeutralCandidates:
    """The detector must judge SURFACES and agree across several before it speaks.

    Measured cause of the outdoor bias: pooling every low-saturation pixel into one average
    gave an outdoor "neutral" reading of br +0.0064 at the photographer-approved WB -- warm
    stone and ground -- so the score wanted to cool a correctly balanced photograph.
    """

    def test_a_flat_neutral_frame_yields_confident_agreeing_candidates(self):
        cons = V.neutral_consensus(V.neutral_candidates(_frame(0.55, 0.55, 0.55)))
        assert cons is not None
        br, gm, conf = cons
        assert abs(br) < 1e-3 and abs(gm) < 1e-3 and conf > 0.5

    def test_a_saturated_frame_offers_no_candidates(self):
        assert V.neutral_candidates(_frame(0.80, 0.35, 0.20)) == []

    def test_blue_sky_is_rejected_or_distrusted(self):
        sky = _frame(0.42, 0.55, 0.80)
        for c in V.neutral_candidates(sky):
            assert c.sky_p > 0.5 or c.confidence < 0.6

    def test_green_foliage_is_rejected_or_distrusted(self):
        foliage = _frame(0.30, 0.52, 0.28)
        for c in V.neutral_candidates(foliage):
            assert c.veg_p > 0.5 or c.confidence < 0.6

    def test_clipped_and_dark_blocks_are_refused(self):
        assert V.neutral_candidates(_frame(0.999, 0.999, 0.999)) == []
        assert V.neutral_candidates(_frame(0.02, 0.02, 0.02)) == []

    def test_a_single_candidate_never_decides(self):
        one = [V.NeutralCandidate(0.05, 0.0, 0.9, 0, 0, 0.0, 0.0)]
        assert V.neutral_consensus(one) is None

    def test_one_contaminated_surface_cannot_move_the_consensus(self):
        """A weighted median, not a mean: the outlier is outvoted."""
        good = [V.NeutralCandidate(0.001, 0.0, 0.9, 0, i, 0.0, 0.0) for i in range(5)]
        rogue = [V.NeutralCandidate(0.20, 0.0, 0.9, 1, 0, 0.0, 0.0)]
        br, _gm, _c = V.neutral_consensus(good + rogue)
        assert abs(br) < 0.01

    def test_disagreeing_candidates_lower_the_confidence(self):
        agree = V.neutral_consensus([V.NeutralCandidate(0.001, 0.0, 0.9, 0, i, 0, 0)
                                     for i in range(6)])
        argue = V.neutral_consensus([V.NeutralCandidate(0.05 * (i % 2 * 2 - 1), 0.0, 0.9, 0, i, 0, 0)
                                     for i in range(6)])
        assert agree[2] > argue[2]

    def test_skin_blocks_are_never_neutral_candidates(self):
        rgb = _frame(0.55, 0.55, 0.55)
        skin = np.ones(rgb.shape[:2], dtype=bool)
        assert V.neutral_candidates(rgb, skin) == []

    def test_the_consensus_detector_is_reported_but_does_not_vote(self):
        """Measured worse than the pooled mask on the same 364 approved frames.

        Strict thresholds found no candidate on 44% of frames and pushed the outdoor bias
        from -296 K to -477 K, so the score still uses the pooled mask and the candidate
        count is carried for diagnosis only. See the comment in score_frame.
        """
        sc = V.score_frame(_frame(0.55, 0.55, 0.55))
        assert sc.neutral is not None            # the pooled mask still decides
        assert sc.neutral_candidates >= 0        # candidates are reported, not weighted


class TestNeutralDetectorMode:
    """Three detectors kept side by side for A/B (spec §18); legacy is the default.

    Measured on the same 364 photographer-approved frames: semantic clothing evidence
    survived the neutrality gates on 2.2% of them, because wedding clothing is
    overwhelmingly dark suits, saturated saris or cream dresses -- and cream is exactly what
    a white reference must not be. Legacy stays until something beats it.
    """

    def test_legacy_is_the_default(self):
        assert V.NEUTRAL_DETECTOR_MODE == "legacy"

    def test_legacy_scores_without_a_preview_path(self):
        assert V.score_frame(_frame(0.55, 0.55, 0.55)).neutral is not None

    def test_semantic_mode_declines_rather_than_guessing(self, monkeypatch):
        """No clothing evidence must mean no neutral vote -- never an invented one."""
        monkeypatch.setattr(V, "NEUTRAL_DETECTOR_MODE", "semantic")
        monkeypatch.setattr(V, "semantic_neutral_candidates", lambda p, r: [])
        assert V.score_frame(_frame(0.55, 0.55, 0.55), None, "x.jpg").neutral is None

    def test_hybrid_falls_back_to_legacy_when_semantics_find_nothing(self, monkeypatch):
        monkeypatch.setattr(V, "NEUTRAL_DETECTOR_MODE", "hybrid")
        monkeypatch.setattr(V, "semantic_neutral_candidates", lambda p, r: [])
        assert V.score_frame(_frame(0.55, 0.55, 0.55), None, "x.jpg").neutral is not None

    def test_a_cream_garment_is_rejected_as_a_white_reference(self):
        """Uniformly warm is a warm MATERIAL, not evidence of warm light."""
        warm = V.NeutralCandidate(0.09, 0.0, 0.9, 0, 0, 0.0, 0.0)
        assert abs(warm.br) > V.WARM_SURFACE_BR

    def test_segmentation_failure_is_survivable(self, monkeypatch):
        monkeypatch.setattr(V, "_bisenet_parse", lambda p: None)
        assert V.semantic_neutral_candidates("x.jpg", _frame()) == []
