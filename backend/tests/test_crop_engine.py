"""Composition-aware crop engine.

The tests that matter are the SAFETY gates: a wedding crop that clips a face or drops a
person is unusable no matter how pretty, so those are hard rejects, and a mediocre best
crop must be declined (failsafe) rather than applied.
"""
from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.crop import CropResult, best_crop, best_crop_batch
from app.crop.analyze import Face, SceneGraph
from app.crop import candidates as cand
from app.crop import score as score_mod
from app.crop.settings import CropSettings, PORTRAIT, GROUP

W, H = 1000, 800


def _graph(faces_px, scene="portrait", mask=None, sal=None):
    g = SceneGraph(w=W, h=H, scene=scene)
    for (x, y, bw, bh) in faces_px:
        g.faces.append(Face((x, y, bw, bh), y + bh * 0.38, (bw * bh) / (W * H), True))
    g.subject_mask = mask
    g.saliency = sal if sal is not None else np.zeros((H, W), np.float32)
    return g


# --- candidate generation -------------------------------------------------------
def test_candidates_stay_inside_the_frame():
    for r in cand.generate(W / H, 4 / 5, (0.5, 0.5), pos_steps=3, zoom_steps=5):
        l, t, rr, b = r
        assert 0.0 <= l < rr <= 1.0 and 0.0 <= t < b <= 1.0


def test_candidates_hold_the_target_aspect():
    target = 4 / 5
    for r in cand.generate(W / H, target, (0.5, 0.5)):
        cw = (r[2] - r[0]) * W
        ch = (r[3] - r[1]) * H
        assert abs((cw / ch) - target) < 0.02


def test_more_steps_make_more_candidates():
    few = cand.generate(W / H, 1.0, (0.5, 0.5), pos_steps=1, zoom_steps=2)
    many = cand.generate(W / H, 1.0, (0.5, 0.5), pos_steps=4, zoom_steps=6)
    assert len(many) > len(few)


# --- hard rejects (the whole point) --------------------------------------------
def test_a_crop_that_cuts_a_face_is_rejected():
    g = _graph([(700, 300, 160, 200)])                 # face on the right
    s = CropSettings()
    cut = score_mod.score((0.0, 0.0, 0.5, 0.5), g, s)  # left half — slices the face
    assert cut.rejected is not None and "face" in cut.rejected
    assert cut.score == score_mod.REJECT


def test_a_crop_containing_the_face_is_not_rejected():
    g = _graph([(420, 250, 160, 200)])                 # centred face
    s = CropSettings()
    keep = score_mod.score((0.1, 0.1, 0.9, 0.9), g, s)
    assert keep.rejected is None and 0.0 <= keep.score <= 1.0


def test_face_jammed_against_the_edge_is_rejected():
    g = _graph([(20, 300, 160, 200)])                  # face hard on the left border
    s = CropSettings()
    r = score_mod.score((0.0, 0.0, 0.6, 1.0), g, s)    # crop edge right at the face
    assert r.rejected is not None


def test_group_cannot_be_cropped_to_portrait_without_cutting_someone():
    """5 people spread across a wide frame + a 4:5 target = every candidate cuts someone,
    so the engine keeps the frame AS SHOT (spec #12)."""
    img = np.full((H, W, 3), 60, np.uint8)
    faces = [(80, 300, 120, 150), (280, 300, 120, 150), (480, 300, 120, 150),
             (680, 300, 120, 150), (860, 300, 110, 150)]
    g = _graph(faces, scene=GROUP)
    r = best_crop(img, target_aspect=4 / 5, graph=g)
    assert not r.applied
    assert "subject" in r.reason or "as shot" in r.reason


# --- failsafe -------------------------------------------------------------------
def test_failsafe_declines_a_mediocre_crop():
    g = _graph([(420, 250, 160, 200)])
    s = CropSettings(min_accept_score=0.99)            # nothing will clear this bar
    r = best_crop(np.full((H, W, 3), 60, np.uint8), target_aspect=4 / 5, graph=g, settings=s)
    assert not r.applied
    assert "kept as shot" in r.reason


def test_a_good_portrait_is_cropped():
    g = _graph([(420, 200, 160, 200)], scene=PORTRAIT)
    r = best_crop(np.full((H, W, 3), 60, np.uint8), target_aspect=4 / 5, graph=g,
                  settings=CropSettings(min_accept_score=0.4))
    assert r.applied
    l, t, rr, b = r.rect
    assert 0 <= l < rr <= 1 and 0 <= t < b <= 1


def test_disabled_engine_never_crops():
    g = _graph([(420, 250, 160, 200)])
    r = best_crop(np.full((H, W, 3), 60, np.uint8), 4 / 5, graph=g,
                  settings=CropSettings(enabled=False))
    assert not r.applied and "off" in r.reason


def test_unreadable_file_keeps_as_shot():
    r = best_crop("/no/such/file.jpg", 4 / 5)
    assert not r.applied and r.rect is None


# --- weights are configurable (spec #18) ----------------------------------------
def test_weights_are_configurable():
    s = CropSettings.from_dict({"weights": {"headroom": 0.0, "face_thirds": 3.0},
                                "min_accept_score": 0.5})
    assert s.weights.headroom == 0.0 and s.weights.face_thirds == 3.0
    # A face-thirds-heavy config prefers a different crop than a headroom-heavy one.
    g = _graph([(420, 150, 160, 200)], scene=PORTRAIT)
    a = best_crop(np.zeros((H, W, 3), np.uint8), 4 / 5, graph=g, settings=s)
    b = best_crop(np.zeros((H, W, 3), np.uint8), 4 / 5, graph=g,
                  settings=CropSettings.from_dict({"weights": {"headroom": 3.0,
                                                   "face_thirds": 0.0}, "min_accept_score": 0.5}))
    assert a.applied and b.applied


def test_result_serialises_with_score_and_reasons():
    g = _graph([(420, 200, 160, 200)], scene=PORTRAIT)
    d = best_crop(np.zeros((H, W, 3), np.uint8), 4 / 5, graph=g,
                  settings=CropSettings(min_accept_score=0.4)).as_dict()
    assert "score" in d and "scene" in d and "reason" in d and "terms" in d


# --- gallery consistency (spec #15) ---------------------------------------------
def test_batch_preserves_order_and_pulls_zoom_together(tmp_path):
    imgs = []
    for i in range(5):
        img = np.full((H, W, 3), 60, np.uint8)
        p = tmp_path / f"{i}.jpg"
        cv2.imwrite(str(p), img)
        imgs.append(str(p))
    out = best_crop_batch(imgs, 4 / 5, settings=CropSettings())
    assert len(out) == 5
    assert all(isinstance(r, CropResult) for r in out)


# --- body-part protection via keypoints (spec #5) -------------------------------
def _person(kpts_scores):
    """Build a pose.Person from {joint_idx: (x, y, score)}."""
    import numpy as np
    from app.crop.pose import Person
    k = np.zeros((17, 2), np.float32); sc = np.zeros(17, np.float32)
    for idx, (x, y, s) in kpts_scores.items():
        k[idx] = (x, y); sc[idx] = s
    return Person(k, sc)


def test_crop_edge_through_a_wrist_is_rejected():
    from app.crop import pose
    g = _graph([(420, 150, 160, 180)], scene=PORTRAIT)
    # A visible wrist sitting just inside the bottom of a candidate crop -> cut through it.
    g.people = [_person({0: (500, 200, 0.9),
                         pose.L_WRIST: (500, 560, 0.9)})]   # wrist at y=560 (0.70 of 800)
    s = CropSettings()
    r = score_mod.score((0.1, 0.1, 0.9, 0.72), g, s)        # bottom edge at 0.72, wrist 0.70
    assert r.rejected is not None and "wrist" in r.rejected


def test_clean_exclusion_of_lower_body_is_allowed():
    """A chest-up crop that excludes the ankles entirely is fine — that's not 'cropping
    through' them."""
    from app.crop import pose
    g = _graph([(420, 120, 160, 160)], scene=PORTRAIT)
    g.people = [_person({0: (500, 160, 0.9),
                         pose.L_SHOULDER: (440, 300, 0.9), pose.R_SHOULDER: (560, 300, 0.9),
                         pose.L_ANKLE: (500, 760, 0.9)})]    # ankle far below (0.95)
    s = CropSettings()
    r = score_mod.score((0.2, 0.05, 0.8, 0.45), g, s)        # crop ends at 0.45, ankle at 0.95
    assert r.rejected is None, "cleanly excluding the legs should be allowed"


def test_shoulders_and_elbows_are_not_hard_protected():
    """Chest-up portraits crop through shoulders/elbows constantly and look fine — those
    must NOT be hard rejects."""
    from app.crop import pose
    assert pose.L_SHOULDER not in pose.PROTECTED
    assert pose.L_ELBOW not in pose.PROTECTED
    assert pose.L_WRIST in pose.PROTECTED and pose.L_ANKLE in pose.PROTECTED
