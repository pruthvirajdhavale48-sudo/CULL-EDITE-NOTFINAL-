"""Stage 5 — preference learning + global/personal blend.

Pins the properties that keep this honest: unrated is not a reject, a new user gets 100%
global, the blend weight is respected, the within-burst relative signal produces real
negatives, and the model actually learns a separable preference.
"""
from __future__ import annotations

import numpy as np

from app.culling.detectors import FrameSignals
from app.culling.preference import (BlendedPreference, PreferenceModel, feature_dim,
                                     feature_vector, keep_label, relative_labels)


def _sig(**kw):
    base = dict(quality_score=0.5, blink_flag=False, focus_flag=False)
    base.update(kw)
    return FrameSignals(**base)


# --- labels ---------------------------------------------------------------------
def test_unrated_is_not_a_reject():
    assert keep_label(0, None).keep is None
    assert keep_label(None, None).keep is None


def test_flags_and_ratings_map_as_expected():
    assert keep_label(1, None).keep == 1.0 and keep_label(1, None).source == "pick"
    assert keep_label(-1, 5).keep == 0.0 and keep_label(-1, 5).source == "reject"   # reject wins
    assert keep_label(0, 5).keep == 1.0 and keep_label(0, 5).source == "rating"
    assert keep_label(0, 3).keep == 0.6


def test_relative_labels_find_the_burst_winner_and_loser():
    group_of = {0: 1, 1: 1, 2: 1, 3: 2}          # frames 0-2 one burst, 3 alone
    keeps = {0: 1.0, 1: 0.6, 2: 0.0, 3: 1.0}
    rel = relative_labels(group_of, keeps)
    assert rel[0] == 1.0 and rel[2] == 0.0        # winner / loser
    assert 3 not in rel                           # singletons carry no relative signal


def test_relative_labels_skip_flat_groups():
    rel = relative_labels({0: 1, 1: 1}, {0: 1.0, 1: 1.0})   # everyone equal
    assert rel == {}


# --- feature vector -------------------------------------------------------------
def test_feature_vector_is_fixed_length():
    v = feature_vector(_sig(sharpness=0.5, n_faces=2))
    assert v.shape[0] == feature_dim()
    assert np.all(np.isfinite(v))


# --- model + blend --------------------------------------------------------------
def _model_that_likes_sharp():
    rng = np.random.default_rng(0)
    sigs, ys = [], []
    for _ in range(200):
        s = rng.uniform(0, 1)
        sigs.append(_sig(sharpness=s, subject_sharpness=s, eye_score=s,
                         expression=s, composition=0.5, tone=0.5))
        ys.append(1.0 if s > 0.5 else 0.0)
    X = np.stack([feature_vector(s) for s in sigs])
    return PreferenceModel.fit(X, np.asarray(ys)), sigs


def test_model_learns_a_separable_preference():
    m, _ = _model_that_likes_sharp()
    hi = m.predict_one(feature_vector(_sig(sharpness=0.95, subject_sharpness=0.95,
                                           eye_score=0.95, expression=0.95)))
    lo = m.predict_one(feature_vector(_sig(sharpness=0.05, subject_sharpness=0.05,
                                           eye_score=0.05, expression=0.05)))
    assert hi > 0.7 and lo < 0.3


def test_new_user_is_100_percent_global():
    g, _ = _model_that_likes_sharp()
    blend = BlendedPreference(global_model=g, personal_model=None)
    s = _sig(sharpness=0.9, subject_sharpness=0.9, eye_score=0.9, expression=0.9)
    assert blend.score(s) == g.predict_one(feature_vector(s))


def test_blend_weight_moves_the_score():
    g, _ = _model_that_likes_sharp()
    # personal model with the OPPOSITE taste (likes soft)
    rng = np.random.default_rng(1)
    sigs, ys = [], []
    for _ in range(200):
        sv = rng.uniform(0, 1)
        sigs.append(_sig(sharpness=sv, subject_sharpness=sv, eye_score=sv, expression=sv))
        ys.append(0.0 if sv > 0.5 else 1.0)
    p = PreferenceModel.fit(np.stack([feature_vector(s) for s in sigs]), np.asarray(ys))

    sharp = _sig(sharpness=0.95, subject_sharpness=0.95, eye_score=0.95, expression=0.95)
    only_global = BlendedPreference(g, None).score(sharp)
    w30 = BlendedPreference(g, p, personal_weight=0.30).score(sharp)
    w70 = BlendedPreference(g, p, personal_weight=0.70).score(sharp)
    # personal disagrees (likes soft), so more personal weight pulls the sharp score DOWN.
    assert only_global > w30 > w70


def test_schema_mismatch_disables_personal():
    g, _ = _model_that_likes_sharp()
    p, _ = _model_that_likes_sharp()
    p.schema_version = 999
    blend = BlendedPreference(g, p)
    assert blend.personal_model is None      # refused, not fed a wrong vector


def test_save_load_roundtrip(tmp_path):
    m, _ = _model_that_likes_sharp()
    path = str(tmp_path / "pref.npz")
    m.save(path)
    m2 = PreferenceModel.load(path)
    x = feature_vector(_sig(sharpness=0.8, eye_score=0.8))
    assert abs(m.predict_one(x) - m2.predict_one(x)) < 1e-9
