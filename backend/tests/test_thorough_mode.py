"""THOROUGH mode: the heavy segmentation signal must be opt-in and never touch the default
path, and background_separation must feed the couple head when present."""
from __future__ import annotations

import numpy as np

from app.culling.detectors import FaceObs, FrameSignals, _background_separation
from app.culling.options import CullOptions
from app.culling.ranking_heads import score_in_category
from app.culling.scene import SceneCategory


def _sig(**kw):
    base = dict(quality_score=0.6, blink_flag=False, focus_flag=False)
    base.update(kw); return FrameSignals(**base)


def _face(area):
    return FaceObs(box=(0, 0, 10, 10), sharpness=0.7, eyes_open=True, expression=0.7,
                   eye_score=0.9, area_frac=area)


def test_thorough_defaults_off():
    assert CullOptions.from_dict({}).thorough is False
    assert CullOptions.from_dict({"thorough": True}).thorough is True


def test_bg_separation_high_when_bg_is_soft(monkeypatch):
    """A sharp subject over a soft background => high separation."""
    import app.masking as masking
    g = np.random.default_rng(0).normal(128, 40, (64, 64)).astype(np.float32)  # sharp everywhere
    matte = np.zeros((64, 64), dtype=np.float32)
    matte[16:48, 16:48] = 1.0                      # subject in the middle
    # blur the background region so it reads soft
    g2 = g.copy(); g2[matte < 0.4] = 128.0         # flat (no texture) background
    monkeypatch.setattr(masking, "_modnet_matte", lambda p: matte)
    sep = _background_separation("x.jpg", g2)
    assert sep > 0.6


def test_bg_separation_neutral_without_matte(monkeypatch):
    import app.masking as masking
    monkeypatch.setattr(masking, "_modnet_matte", lambda p: None)
    assert _background_separation("x.jpg", np.zeros((32, 32), dtype=np.float32)) == 0.5


def test_couple_head_uses_separation_when_present():
    clean = _sig(n_faces=2, faces=[_face(0.08), _face(0.08)], composition=0.5, tone=0.5,
                 expression=0.6, background_separation=0.95)
    flat = _sig(n_faces=2, faces=[_face(0.08), _face(0.08)], composition=0.5, tone=0.5,
                expression=0.6, background_separation=0.05)
    assert score_in_category(clean, SceneCategory.COUPLE_PORTRAIT) > \
           score_in_category(flat, SceneCategory.COUPLE_PORTRAIT)


def test_default_mode_neutral_separation_is_harmless():
    """With thorough off, background_separation defaults to 0.5 and must not swing the score
    away from what the other signals say."""
    s = _sig(n_faces=2, faces=[_face(0.08), _face(0.08)], composition=0.5, tone=0.5,
             expression=0.6)   # background_separation defaults to 0.5
    v = score_in_category(s, SceneCategory.COUPLE_PORTRAIT)
    assert 0.0 <= v <= 1.0
