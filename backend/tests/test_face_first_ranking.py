"""Face-first ranking for portrait & group bursts.

Pins the spec's core promise: within a burst of PEOPLE, eyes-open / looking-at-camera beat
raw sharpness, and a group frame with more people looking wins — while faceless (scene)
bursts keep the existing quality ranking untouched. Deterministic.
"""
from __future__ import annotations

import numpy as np

from app.culling.classifier import classify
from app.culling.detectors import FaceObs, FrameSignals


def face(eyes_open=True, eye=0.9, front=0.9, area=0.1, sharp=0.8, expr=0.7, cropped=False):
    return FaceObs(box=(0, 0, 10, 10), sharpness=sharp, eyes_open=eyes_open,
                   expression=expr, eye_score=eye, area_frac=area, cropped=cropped,
                   frontality=front)


def sig(q=0.9, faces=None, sharp=0.5, exposure_ok=True, blink=False, focus=False):
    return FrameSignals(
        quality_score=q, blink_flag=blink, focus_flag=focus, exposure_ok=exposure_ok,
        embedding=np.ones(64, dtype=np.float32), sharp_norm=sharp,
        faces=faces or [], n_faces=len(faces or []),
    )


def _bucket(res):
    return {i: r.bucket for i, r in res.items()}


def test_open_eyes_beats_sharper_closed_eyes():
    # Feature 4 example: Photo A razor-sharp but eyes CLOSED, Photo B softer but eyes OPEN +
    # looking at camera. Keep 1 -> B must be Selected, A demoted.
    a = sig(q=0.9, sharp=0.99, faces=[face(eyes_open=False, eye=0.05, front=0.9)])   # sharp, shut
    b = sig(q=0.9, sharp=0.80, faces=[face(eyes_open=True, eye=0.95, front=0.9)])    # soft, open
    res = classify([0, 1], {0: a, 1: b}, {0: 1, 1: 1}, per_group=1, extras_per_group=1)
    assert res[1].bucket == "Selected"        # open eyes wins
    assert res[0].bucket == "Extra"           # the sharper shut-eye frame is demoted


def test_group_more_people_engaged_wins():
    # Feature 5 (candid-aware): 20 faces. The 2 "disengaged" faces are turned away AND not
    # smiling (expr low), so image 2 (all engaged) beats image 1 despite being softer.
    look18 = [face(front=0.9) for _ in range(18)] + [face(front=0.2, expr=0.2) for _ in range(2)]
    look20 = [face(front=0.9) for _ in range(20)]
    img1 = sig(q=0.9, sharp=0.95, faces=look18)   # sharper, 18/20 engaged
    img2 = sig(q=0.9, sharp=0.80, faces=look20)   # softer, 20/20 engaged
    res = classify([0, 1], {0: img1, 1: img2}, {0: 1, 1: 1}, per_group=1, extras_per_group=1)
    assert res[1].bucket == "Selected"        # 20/20 beats 18/20 despite less sharpness


def test_candid_smiling_counts_as_engaged():
    # A family candid: everyone SMILING but looking AT EACH OTHER (not the camera) must rank as
    # engaged — it beats a stiff frame where two people are turned away and blank.
    candid = [face(front=0.3, expr=0.8) for _ in range(4)]          # smiling, not at camera
    stiff = [face(front=0.9, expr=0.5) for _ in range(2)] + \
            [face(front=0.2, expr=0.2) for _ in range(2)]           # 2 blank + turned away
    a = sig(q=0.9, sharp=0.9, faces=candid)
    b = sig(q=0.9, sharp=0.9, faces=stiff)
    res = classify([0, 1], {0: a, 1: b}, {0: 1, 1: 1}, per_group=1, extras_per_group=1)
    assert res[0].bucket == "Selected"        # the all-engaged candid wins


def test_group_more_eyes_open_wins():
    open20 = [face(eyes_open=True, eye=0.9) for _ in range(20)]
    open17 = [face(eyes_open=True, eye=0.9) for _ in range(17)] + \
             [face(eyes_open=False, eye=0.05) for _ in range(3)]
    a = sig(q=0.9, sharp=0.98, faces=open17)   # sharper, 3 blinking
    b = sig(q=0.9, sharp=0.82, faces=open20)   # softer, all eyes open
    res = classify([0, 1], {0: a, 1: b}, {0: 1, 1: 1}, per_group=1, extras_per_group=1)
    assert res[1].bucket == "Selected"


def test_scene_burst_unchanged_uses_quality():
    # No faces -> the existing quality-first ranking decides; the higher quality_score wins
    # regardless of the face-first path.
    a = sig(q=0.95, sharp=0.4, faces=[])
    b = sig(q=0.80, sharp=0.99, faces=[])
    res = classify([0, 1], {0: a, 1: b}, {0: 1, 1: 1}, per_group=1, extras_per_group=1)
    assert res[0].bucket == "Selected"        # quality_score 0.95 wins (existing behaviour)


def test_face_first_is_deterministic():
    faces_a = [face(eyes_open=True, eye=0.9, front=0.9) for _ in range(3)]
    faces_b = [face(eyes_open=True, eye=0.9, front=0.5) for _ in range(3)]
    signals = {0: sig(q=0.9, faces=faces_a), 1: sig(q=0.9, faces=faces_b),
               2: sig(q=0.9, faces=faces_a)}
    groups = {0: 1, 1: 1, 2: 1}
    meta = {i: (1000.0 + i, f"IMG_{i}") for i in range(3)}
    r1 = classify([0, 1, 2], signals, groups, per_group=1, extras_per_group=1, meta=meta)
    r2 = classify([2, 1, 0], signals, groups, per_group=1, extras_per_group=1, meta=meta)
    assert _bucket(r1) == _bucket(r2)


def test_ties_fall_through_to_sharpness_then_time():
    # Everything face-equal -> face sharpness, then overall sharpness, then time break it.
    fa = [face(eyes_open=True, eye=0.9, front=0.9, sharp=0.9)]
    fb = [face(eyes_open=True, eye=0.9, front=0.9, sharp=0.6)]
    a = sig(q=0.9, sharp=0.7, faces=fa)   # sharper FACE
    b = sig(q=0.9, sharp=0.7, faces=fb)
    res = classify([0, 1], {0: a, 1: b}, {0: 1, 1: 1}, per_group=1, extras_per_group=0)
    assert res[0].bucket == "Selected"    # sharper face wins the tie
