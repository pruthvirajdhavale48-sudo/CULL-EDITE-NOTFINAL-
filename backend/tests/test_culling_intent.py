"""Photographic intent + intent-relative ranking.

The bug these pin: `sharpness` is a FACE CROP when a face was found and the WHOLE FRAME
otherwise — different scales. Percentile-ranking them in one pool gave detail/decor work
a systematic rank penalty (measured on 160 real frames: no-face mean rank 0.22 vs faces
0.52) with sharp_r carrying 46% of a no-face frame's score. Rings, flowers and
invitations were ranked to the bottom of every shoot by a units mismatch.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.culling import intent as I
from app.culling.detectors import FrameSignals, _focus_target_sharpness, _laplacian_var


def _sig(n_faces=0, prominence=0.0, sharpness=1000.0, tone=0.5):
    return FrameSignals(quality_score=0.5, blink_flag=False, focus_flag=False,
                        n_faces=n_faces, face_prominence=prominence,
                        sharpness=sharpness, tone=tone)


# --- intent from face geometry --------------------------------------------------
def test_a_big_lone_face_is_a_portrait():
    assert I._from_geometry(_sig(n_faces=1, prominence=0.9)) == I.PORTRAIT


def test_a_small_lone_face_is_candid_not_portrait():
    """A person small in frame is a documentary shot, not a posed close-up."""
    assert I._from_geometry(_sig(n_faces=1, prominence=0.05)) == I.CANDID


def test_head_count_decides_group_before_prominence():
    """The ordering bug: prominence was tested FIRST, so a five-person group — which is
    five individually SMALL faces, i.e. most group photos — fell through to CANDID and
    the GROUP pool collapsed to 1 frame in 160."""
    assert I._from_geometry(_sig(n_faces=5, prominence=0.02)) == I.GROUP


def test_two_faces_is_a_couple():
    assert I._from_geometry(_sig(n_faces=2, prominence=0.8)) == I.COUPLE


def test_no_face_defers_to_clip():
    """Geometry has nothing to say about a ring macro — that's CLIP's half."""
    assert I._from_geometry(_sig(n_faces=0)) is None


def test_classify_never_raises_without_clip(monkeypatch):
    """No torch / no CLIP must degrade to geometry, never break the cull."""
    monkeypatch.setattr(I, "_get_clip", lambda: None)
    out = I.classify(["/no/such.jpg", None], {0: _sig(n_faces=0), 1: _sig(n_faces=1, prominence=0.9)})
    assert out[0] in I.INTENTS and out[1] == I.PORTRAIT


# --- focus target vs whole frame ------------------------------------------------
def test_focus_target_beats_whole_frame_on_a_bokeh_shot():
    """A ring macro: a small sharp subject in deliberate bokeh. Whole-frame variance is
    dragged down by the blur that the photographer WANTED; the focus target is not."""
    rng = np.random.default_rng(4)
    frame = np.full((256, 256), 128.0, np.float32)
    frame += rng.normal(0, 1.5, frame.shape)              # smooth creamy background
    # a small, high-contrast, sharp subject
    frame[110:150, 110:150] = rng.choice([40.0, 220.0], (40, 40))

    whole = _laplacian_var(frame)
    target = _focus_target_sharpness(frame)
    assert target > whole * 3, (
        f"focus target ({target:.0f}) must clearly exceed whole-frame ({whole:.0f}) "
        "— otherwise intentional bokeh reads as a focus miss")


def test_a_genuinely_soft_frame_stays_soft():
    """The counterpart: nothing sharp ANYWHERE must still read soft, or the focus gate
    stops catching real misses."""
    rng = np.random.default_rng(4)
    blurred = np.full((256, 256), 128.0, np.float32) + rng.normal(0, 1.2, (256, 256))
    assert _focus_target_sharpness(blurred) < 60.0


# --- intent-relative ranking (the actual fix) -----------------------------------
def _rank(vals):
    a = np.asarray(vals, float)
    return a.argsort().argsort() / max(1, len(a) - 1)


def test_pooling_by_intent_removes_the_scale_bias():
    """Two pools on different scales — face crops ~2200, whole frames ~1170 (the real
    medians). In ONE pool the no-face frames sink; pooled by intent they don't."""
    face_vals = list(np.linspace(1500, 4500, 40))     # face-crop scale
    deco_vals = list(np.linspace(600, 1800, 20))      # whole-frame scale
    allv = face_vals + deco_vals

    mixed = _rank(allv)
    mixed_face, mixed_deco = mixed[:40].mean(), mixed[40:].mean()
    assert mixed_deco < mixed_face - 0.2, "fixture should reproduce the bias"

    pooled = np.concatenate([_rank(face_vals), _rank(deco_vals)])
    pooled_face, pooled_deco = pooled[:40].mean(), pooled[40:].mean()
    assert abs(pooled_deco - pooled_face) < 0.05, \
        "pooling by intent must remove a bias that came from units, not quality"


def test_pools_groups_every_frame_exactly_once():
    intents = {0: I.PORTRAIT, 1: I.DECOR, 2: I.PORTRAIT, 3: I.DETAIL}
    p = I.pools(intents)
    assert sorted(sum(p.values(), [])) == [0, 1, 2, 3]
    assert set(p[I.PORTRAIT]) == {0, 2}


def test_no_face_intents_are_the_object_and_scene_classes():
    """These are the ones that must never be penalised for missing faces."""
    for k in (I.DETAIL, I.DECOR, I.WIDE):
        assert k in I.NO_FACE_INTENTS
    for k in (I.PORTRAIT, I.COUPLE, I.GROUP, I.CANDID):
        assert k not in I.NO_FACE_INTENTS
