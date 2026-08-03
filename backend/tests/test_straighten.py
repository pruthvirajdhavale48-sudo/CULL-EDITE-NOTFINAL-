"""Unit tests for AI Auto-Straightening.

The core property under test is RECOVERY: synthesise a scene whose true tilt we know,
rotate it by a known angle, and check the estimator gives that angle back. Anything
less than that is just testing that the code runs.

Equally important — and the reason the previous implementation shipped a bug — are the
NEGATIVE cases: a level frame must not be rotated, a photo with no reference geometry
must not be rotated, and nothing that wasn't rotated may ever be cropped.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.straighten import (StraightenSettings, apply_rotation, auto_straighten,
                            aspect_crop, estimate_angle, inscribed_crop,
                            straighten_batch)
from app.straighten.estimators import faces as faces_mod
from app.straighten.estimators import lines as lines_mod
from app.straighten.estimators.faces import FaceObs
from app.straighten.crop import (area_kept, crop_cuts_subject, inscribed_crop as
                                 crop_wh, largest_inscribed_rect)
from app.straighten.fuse import decide, fuse
from app.straighten.result import CropRect, Estimate
from app.straighten.settings import ARCHITECTURE, PORTRAIT

W, H = 1200, 800
TOL = 0.6          # degrees — a correction within 0.6° is visually exact


# --------------------------------------------------------------------------- #
# Synthetic scenes
# --------------------------------------------------------------------------- #
def _room(tilt_deg: float = 0.0) -> np.ndarray:
    """A wall of strong horizontals and verticals, rotated by `tilt_deg`.

    This is the cleanest possible architecture case: if the estimator can't recover
    the tilt here, it can't recover it anywhere.
    """
    img = np.full((H, W, 3), 235, np.uint8)
    for x in range(120, W - 100, 160):                 # verticals (door/window frames)
        cv2.line(img, (x, 60), (x, H - 60), (40, 40, 40), 4)
    for y in range(90, H - 60, 140):                   # horizontals (floor/ceiling/sills)
        cv2.line(img, (60, y), (W - 60, y), (40, 40, 40), 4)
    if abs(tilt_deg) < 1e-9:
        return img
    M = cv2.getRotationMatrix2D((W / 2, H / 2), tilt_deg, 1.0)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _texture() -> np.ndarray:
    """Noise: no lines, no faces, no geometry. There is no right answer here, so the
    only acceptable behaviour is to decline."""
    rng = np.random.default_rng(7)
    return rng.integers(0, 255, (H, W, 3), dtype=np.uint8)


# --------------------------------------------------------------------------- #
# Rotation estimation — the property that matters
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("tilt", [-8.0, -5.0, -3.0, -1.5, 1.5, 3.0, 5.0, 8.0])
def test_recovers_known_tilt(tilt):
    """A scene tilted by `tilt` must be corrected by -`tilt`."""
    r = auto_straighten(_room(tilt))
    assert r.applied != 0.0 or r.confidence > 0, f"declined a clean {tilt}° tilt: {r.reason}"
    assert abs(r.applied_rotation - (-tilt)) < TOL, (
        f"tilt {tilt}° → corrected {r.applied_rotation:+.2f}° ({r.reason})")


@pytest.mark.parametrize("tilt", [-6.0, -2.0, 2.0, 6.0])
def test_rotation_convention_round_trip(tilt):
    """Pins the sign convention: applying `applied_rotation` must LEVEL the frame.

    Getting this backwards doubles the tilt instead of removing it, and the result
    still looks plausible in a unit test that only checks magnitudes — so the check
    here is the physical one. Rotate by what we were told, then re-measure: the
    residual tilt must be ~0.
    """
    img = _room(tilt)
    r = auto_straighten(img)
    assert r.applied, f"declined a clean {tilt}° tilt"

    levelled = apply_rotation(img, r.applied_rotation)
    gray = cv2.cvtColor(levelled, cv2.COLOR_BGR2GRAY)
    residual, _, _ = lines_mod.estimate_from_lines(gray, work_px=900)
    assert abs(residual.angle) < TOL, (
        f"after correcting {tilt}° by {r.applied_rotation:+.2f}° the frame is still "
        f"tilted by {residual.angle:+.2f}° — the sign is inverted")


def test_level_image_is_not_rotated():
    """The failure that shipped: a level frame being 'corrected', and thus cropped."""
    r = auto_straighten(_room(0.0))
    assert r.applied_rotation == 0.0, f"rotated a level frame by {r.applied_rotation}"
    assert r.crop_rectangle is None, "cropped a frame it did not rotate"


def test_no_geometry_declines():
    """No lines and no faces = no evidence. Must not guess."""
    r = auto_straighten(_texture())
    assert r.applied_rotation == 0.0
    assert r.crop_rectangle is None


def test_beyond_max_rotation_is_refused_not_clamped():
    """A 30° estimate is a misread, not a 30° tilt. Clamping it to 15° would apply
    the misread; refusing leaves the photo untouched."""
    s = StraightenSettings(max_rotation=15.0)
    applied, reason = decide(angle=30.0, confidence=0.99, settings=s)
    assert applied == 0.0
    assert "exceeds" in reason


def test_below_min_rotation_is_noise():
    s = StraightenSettings(min_rotation=0.4)
    applied, reason = decide(angle=0.2, confidence=0.99, settings=s)
    assert applied == 0.0
    assert "level" in reason.lower()


def test_low_confidence_does_not_rotate():
    s = StraightenSettings(confidence_threshold=0.80)
    applied, reason = decide(angle=3.0, confidence=0.79, settings=s)
    assert applied == 0.0
    assert "confiden" in reason.lower()

    applied, _ = decide(angle=3.0, confidence=0.81, settings=s)
    assert applied == pytest.approx(3.0)


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
def test_agreeing_estimators_raise_confidence():
    s = StraightenSettings()
    agree = {"face": Estimate(2.0, 0.9), "lines": Estimate(2.1, 0.9),
             "pose": Estimate(), "vp": Estimate()}
    disagree = {"face": Estimate(2.0, 0.9), "lines": Estimate(-6.0, 0.9),
                "pose": Estimate(), "vp": Estimate()}
    _, c_agree, a_agree = fuse(agree, PORTRAIT, s)
    _, c_dis, a_dis = fuse(disagree, PORTRAIT, s)
    assert a_agree > a_dis
    assert c_agree > c_dis, "contradicting estimators must not be as trusted as agreeing ones"


def test_scene_weights_shift_the_answer():
    """The same evidence must resolve differently for a portrait and a cathedral:
    faces lead one, architecture leads the other."""
    s = StraightenSettings()
    est = {"face": Estimate(4.0, 0.9), "lines": Estimate(-4.0, 0.9),
           "pose": Estimate(), "vp": Estimate()}
    a_portrait, _, _ = fuse(est, PORTRAIT, s)
    a_arch, _, _ = fuse(est, ARCHITECTURE, s)
    assert a_portrait > 0, "portrait should follow the face"
    assert a_arch < 0, "architecture should follow the lines"


def test_unreliable_estimator_cannot_veto_a_reliable_one():
    """The bug this guards: a guest tilting their head disagreeing with a confidently
    measured wall is not evidence the wall is wrong.

    Treating that dissent as doubt (rather than rejecting it as an outlier) cut the
    straightening rate by two thirds — the frequent-but-mediocre face estimator was
    vetoing the rare-but-excellent line estimator.
    """
    s = StraightenSettings()
    lines_only = {"lines": Estimate(2.0, 0.9), "face": Estimate(),
                  "pose": Estimate(), "vp": Estimate()}
    with_dissent = {"lines": Estimate(2.0, 0.9), "face": Estimate(-5.0, 0.9),
                    "pose": Estimate(), "vp": Estimate()}

    a_alone, c_alone, _ = fuse(lines_only, ARCHITECTURE, s)
    a_dissent, c_dissent, _ = fuse(with_dissent, ARCHITECTURE, s)

    # The tilted head is discarded, not averaged in.
    assert abs(a_dissent - 2.0) < 0.01, "the outlier was averaged into the answer"
    # It costs some confidence, but must not collapse it.
    assert c_dissent > 0.5 * c_alone, "a weak dissenter gutted a strong estimator"


def test_reliable_estimator_dissenting_does_gut_confidence():
    """The converse: when the estimator we trust MOST is the one dissenting, that is a
    real reason for doubt and confidence must fall hard."""
    s = StraightenSettings()
    agree = {"lines": Estimate(2.0, 0.9), "vp": Estimate(2.0, 0.9),
             "face": Estimate(), "pose": Estimate()}
    conflict = {"lines": Estimate(-6.0, 0.9), "vp": Estimate(2.0, 0.9),
                "face": Estimate(), "pose": Estimate()}
    _, c_agree, _ = fuse(agree, ARCHITECTURE, s)
    _, c_conflict, _ = fuse(conflict, ARCHITECTURE, s)
    assert c_conflict < c_agree


def test_confidence_is_a_calibrated_probability():
    """`confidence_threshold = 0.80` must mean "80% likely to be right", not an
    arbitrary dial — otherwise the setting is unusable and (as measured) an 0.80 gate
    on the raw score straightens nothing at all."""
    s = StraightenSettings()
    perfect = {"lines": Estimate(2.0, 1.0), "vp": Estimate(2.0, 1.0),
               "face": Estimate(2.0, 1.0), "pose": Estimate()}
    weak = {"face": Estimate(2.0, 0.2), "lines": Estimate(),
            "pose": Estimate(), "vp": Estimate()}
    _, c_perfect, _ = fuse(perfect, ARCHITECTURE, s)
    _, c_weak, _ = fuse(weak, PORTRAIT, s)
    assert c_perfect > 0.80, "flawless corroborated evidence must clear the gate"
    assert c_weak < 0.50, "a single weak cue must not"

    # Calibration is monotonic, so a stronger raw signal always reads as more likely.
    from app.straighten.settings import calibrate
    assert calibrate(0.2) < calibrate(0.5) < calibrate(0.9)


def test_no_estimator_means_no_answer():
    a, c, _ = fuse({"face": Estimate(), "lines": Estimate(),
                    "pose": Estimate(), "vp": Estimate()}, PORTRAIT, StraightenSettings())
    assert (a, c) == (0.0, 0.0)


def test_solo_estimator_is_discounted():
    s = StraightenSettings()
    solo = {"face": Estimate(2.0, 0.95), "lines": Estimate(),
            "pose": Estimate(), "vp": Estimate()}
    pair = {"face": Estimate(2.0, 0.95), "lines": Estimate(2.0, 0.95),
            "pose": Estimate(), "vp": Estimate()}
    _, c_solo, _ = fuse(solo, PORTRAIT, s)
    _, c_pair, _ = fuse(pair, PORTRAIT, s)
    assert c_solo < c_pair


# --------------------------------------------------------------------------- #
# Crop
# --------------------------------------------------------------------------- #
def test_inscribed_rect_fits_inside_the_rotated_frame():
    """The whole point of the crop: every corner must land on real pixels."""
    for angle in (1.0, 3.0, 7.0, 12.0):
        cw, ch = largest_inscribed_rect(W, H, angle)
        assert 0 < cw <= W and 0 < ch <= H
        # Aspect preserved — photographers deliver a fixed ratio.
        assert abs((cw / ch) - (W / H)) < 0.02

        # Every corner of the crop must be inside the rotated original.
        th = math.radians(angle)
        cos_t, sin_t = abs(math.cos(th)), abs(math.sin(th))
        for sx in (-1, 1):
            for sy in (-1, 1):
                x, y = sx * cw / 2.0, sy * ch / 2.0
                # Rotate the corner back into the original frame's coordinates.
                rx = abs(x * cos_t) + abs(y * sin_t)
                ry = abs(x * sin_t) + abs(y * cos_t)
                assert rx <= W / 2.0 + 1e-6, f"corner escapes width at {angle}°"
                assert ry <= H / 2.0 + 1e-6, f"corner escapes height at {angle}°"


def test_crop_grows_with_angle():
    a1 = area_kept(crop_wh(W, H, 1.0))
    a5 = area_kept(crop_wh(W, H, 5.0))
    a10 = area_kept(crop_wh(W, H, 10.0))
    assert a1 > a5 > a10, "a bigger rotation must cost more of the frame"
    assert a1 > 0.90, "a 1° correction should be nearly free"


def test_zero_rotation_yields_no_crop():
    assert crop_wh(W, H, 0.0) is None
    assert inscribed_crop(0.0) is None


def test_subject_protection_detects_a_cut_face():
    tight = CropRect(top=0.1, left=0.1, bottom=0.9, right=0.9)
    safe_face = [(int(0.4 * W), int(0.4 * H), 100, 100)]
    cut_face = [(2, 2, 100, 100)]                      # hard against the frame edge
    assert not crop_cuts_subject(tight, W, H, safe_face)
    assert crop_cuts_subject(tight, W, H, cut_face)


def test_face_in_the_corner_blocks_the_rotation(monkeypatch):
    """If levelling would slice into someone's head, we don't level at all. Better a
    6° tilt than a beheaded bride.

    The face is injected rather than drawn, because a real detector would (rightly)
    never report a painted grey box — and the unit under test is the safety gate, not
    YuNet.
    """
    # The face agrees with the scene's tilt, and the confidence gate is opened, so the
    # ONLY thing that can stop the rotation here is subject protection.
    corner_face = FaceObs(box=(4, 4, 130, 130), roll=-6.0, area_frac=0.02, score=0.95)
    monkeypatch.setattr(faces_mod, "detect_faces", lambda *a, **k: [corner_face])
    s = StraightenSettings(protect_subject=True, auto_crop=True, confidence_threshold=0.0)

    r = auto_straighten(_room(6.0), s)
    assert r.applied_rotation == 0.0, "rotated even though the crop would cut a face"
    assert r.crop_rectangle is None
    assert "face" in r.reason.lower()

    # Same photo, protection off: the user has explicitly accepted the crop.
    s.protect_subject = False
    r2 = auto_straighten(_room(6.0), s)
    assert r2.applied
    assert r2.crop_rectangle is not None


def test_lone_portrait_head_tilt_is_not_trusted():
    """A single person tilting their head is NOT evidence the camera was rolled —
    photographers tilt heads on purpose. This is the exact failure the user reported
    (portraits being rotated, and therefore cropped, for no reason), so it gets a test.
    """
    face = faces_mod.estimate_from_faces(
        [FaceObs(box=(500, 300, 200, 200), roll=4.0, area_frac=0.04, score=0.95)])
    _, conf, _ = fuse({"face": face, "pose": Estimate(), "lines": Estimate(),
                       "vp": Estimate()}, PORTRAIT, StraightenSettings())
    assert conf < 0.80, ("a lone tilted head cleared the confidence gate — portraits "
                         "will be rotated and cropped for no reason")


# --------------------------------------------------------------------------- #
# Settings, batch, API surface
# --------------------------------------------------------------------------- #
def test_disabled_does_nothing():
    r = auto_straighten(_room(5.0), StraightenSettings(enabled=False))
    assert r.applied_rotation == 0.0
    assert r.crop_rectangle is None


def test_threshold_is_honoured():
    tilted = _room(4.0)
    assert auto_straighten(tilted, StraightenSettings(confidence_threshold=0.0)).applied
    assert not auto_straighten(tilted, StraightenSettings(confidence_threshold=1.01)).applied


def test_auto_crop_off_rotates_without_cropping():
    r = auto_straighten(_room(5.0), StraightenSettings(auto_crop=False))
    assert r.applied
    assert r.crop_rectangle is None


def test_settings_from_dict_clamps():
    s = StraightenSettings.from_dict({"confidence_threshold": 5.0, "max_rotation": -3})
    assert s.confidence_threshold == 1.0
    assert s.max_rotation == 0.0


def test_batch_preserves_order_and_reports_progress(tmp_path):
    paths, tilts = [], [0.0, 3.0, -4.0, 0.0]
    for i, t in enumerate(tilts):
        p = tmp_path / f"{i}.jpg"
        cv2.imwrite(str(p), _room(t))
        paths.append(str(p))

    seen = []
    out = straighten_batch(paths, workers=2,
                           progress_cb=lambda d, n, r: seen.append((d, n)))
    assert len(out) == len(paths)
    assert len(seen) == len(paths)
    assert out[0].applied_rotation == 0.0                       # level
    assert abs(out[1].applied_rotation - (-3.0)) < TOL          # order preserved
    assert abs(out[2].applied_rotation - 4.0) < TOL


def test_unreadable_file_does_not_raise():
    r = auto_straighten("/definitely/not/a/file.jpg")
    assert r.applied_rotation == 0.0
    assert r.reason


def test_result_serialises():
    d = auto_straighten(_room(3.0)).as_dict()
    for k in ("rotation_angle", "confidence", "scene_type", "applied_rotation",
              "crop_rectangle", "reason", "face_angle", "line_angle",
              "vanishing_point_angle", "body_angle"):
        assert k in d


def test_legacy_api_still_works(tmp_path):
    """delivery/service.py imports these — they must keep their old signatures."""
    p = tmp_path / "t.jpg"
    cv2.imwrite(str(p), _room(4.0))

    assert abs(estimate_angle(str(p)) - (-4.0)) < TOL
    assert estimate_angle(None) == 0.0

    rect = inscribed_crop(-4.0, aspect=1.5)
    assert rect and rect["angle"] == -4.0 and rect["left"] > 0

    ar = aspect_crop(str(p), "1:1", orientation=1, angle_deg=-4.0)
    assert ar and ar["angle"] == -4.0
    assert ar["left"] > 0 and ar["top"] == 0.0        # 3:2 → 1:1 trims the sides
    assert aspect_crop(str(p), "bogus", 1) is None
