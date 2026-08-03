"""Per-aspect training: teaching one part of the model must not move the others.

The photographer asked to train Temperature & Tint, Exposure and AI Profile separately,
because a catalog is rarely uniformly good — its WB may be exactly right while the tone
was rushed to a client's taste. That only means anything if an untrained aspect is
provably UNTOUCHED; otherwise "train WB only" quietly drags the catalog's colour in too.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.training.admin_train import (ASPECTS, _merge_models, aspect_choices,
                                      aspect_targets)
from app.training.develop_params import TARGET_NAMES
from app.training.regressor_numpy import HeteroscedasticRidge


# --- the mapping ----------------------------------------------------------------
def test_the_three_aspects_partition_the_model_exactly():
    """No target may be unreachable, and none may belong to two aspects — otherwise
    training one would silently move the other."""
    u = aspect_targets(["wb", "exposure", "profile"])
    assert sorted(u) == sorted(TARGET_NAMES), "aspects do not cover every target"
    assert len(u) == len(set(u)), "a target belongs to more than one aspect"


def test_wb_is_exactly_temperature_and_tint():
    assert aspect_targets(["wb"]) == ["temp_delta", "tint_delta"]


def test_exposure_is_not_swallowed_by_the_profile():
    """`exposure` lives in the model's 'tone' group, so AI Profile must exclude it or
    ticking Profile alone would retrain exposure behind the photographer's back."""
    assert aspect_targets(["exposure"]) == ["exposure"]
    assert "exposure" not in aspect_targets(["profile"])


def test_no_aspect_means_train_everything():
    """Back-compat: older clients send no aspects and must keep the old behaviour."""
    assert aspect_targets(None) == list(TARGET_NAMES)
    assert aspect_targets([]) == list(TARGET_NAMES)


def test_an_unknown_aspect_is_ignored_not_fatal():
    assert aspect_targets(["wb", "not_a_thing"]) == ["temp_delta", "tint_delta"]


def test_choices_are_offered_for_the_ui():
    keys = {c["key"] for c in aspect_choices()}
    assert keys == {"wb", "exposure", "straighten", "crop", "profile"}
    # Every aspect needs a label and a hint. `n_targets > 0` only applies to the SLIDER
    # aspects — Crop & Straightening trains no sliders by design (it tunes the geometric
    # engines), so requiring a positive count here would forbid exactly that design.
    assert all(c["label"] and c["hint"] for c in aspect_choices())
    assert all(c["n_targets"] > 0 for c in aspect_choices()
               if c["key"] not in ("crop", "straighten"))


def test_crop_and_straighten_are_offered_but_train_no_slider_targets():
    """This assertion is INVERTED from what it used to be.

    It previously required crop/straightening NOT to be offered, on the grounds that there
    is no crop/angle column in this model — and that was right for a REGRESSION head:
    measured, a ridge on the 48 colour features predicts crop geometry no better than the
    mean. It is now offered as a different KIND of training: it learns the photographer's
    crop/straighten tolerances and feeds the geometric engines in app/straighten/ and
    app/crop/. The original concern survives as the second assertion — it must still claim
    no slider columns, so it can never overwrite tone or colour weights."""
    # Split into TWO controls (2026-07-22): a photographer may trust their straightening
    # and not their cropping, and training one must leave the other untouched.
    assert "crop" in ASPECTS and "straighten" in ASPECTS
    assert aspect_targets(["crop"]) == []
    assert aspect_targets(["straighten"]) == []
    assert not any("angle" in t or "crop" in t for t in TARGET_NAMES)


# --- the merge (where selectivity actually happens) ------------------------------
def _model(seed, d=6, t=None):
    t = t or len(TARGET_NAMES)
    rng = np.random.default_rng(seed)
    m = HeteroscedasticRidge(l2=1.0)
    m.mu, m.sd = np.zeros(d), np.ones(d)
    m.W = rng.normal(0, 1, (d + 1, t))
    m.Wv = rng.normal(0, 1, (d + 1, t))
    return m


def test_merging_one_aspect_leaves_every_other_target_bit_identical():
    """The property the whole feature rests on."""
    old, new = _model(1), _model(2)
    cols = [TARGET_NAMES.index(n) for n in aspect_targets(["wb"])]
    merged = _merge_models(old, 40000, new, 500, cols=cols)

    untouched = [i for i in range(len(TARGET_NAMES)) if i not in cols]
    assert np.allclose(merged.W[:, untouched], old.W[:, untouched]), \
        "training WB moved targets outside WB"
    assert np.allclose(merged.Wv[:, untouched], old.Wv[:, untouched])


def test_the_trained_aspect_actually_moves():
    """...and the counterpart: the ticked aspect must genuinely change, or the feature
    is a no-op that only LOOKS safe."""
    old, new = _model(1), _model(2)
    cols = [TARGET_NAMES.index(n) for n in aspect_targets(["wb"])]
    merged = _merge_models(old, 500, new, 500, cols=cols)
    assert not np.allclose(merged.W[:, cols], old.W[:, cols]), "the WB columns didn't move"


def test_merging_with_no_cols_moves_everything():
    """cols=None must stay exactly the pre-aspects behaviour."""
    old, new = _model(1), _model(2)
    merged = _merge_models(old, 500, new, 500, cols=None)
    assert not np.allclose(merged.W, old.W)


def test_the_merge_stays_photo_count_weighted():
    """42,230 existing photos vs 500 new: the new catalog must move the model ~1%, not
    half of it. This is what stops one small catalog rewriting the style."""
    old, new = _model(1), _model(2)
    cols = [TARGET_NAMES.index(n) for n in aspect_targets(["wb"])]
    merged = _merge_models(old, 42230, new, 500, cols=cols)
    w_new = 500 / (42230 + 500)
    expect = old.W[:, cols] * (1 - w_new) + new.W[:, cols] * w_new
    assert np.allclose(merged.W[:, cols], expect)


# --- rebuild: the escape hatch from a drifted model ------------------------------
def test_rebuild_is_offered_and_defaults_to_off():
    """Rebuild DISCARDS the model, so it must never be the accident."""
    import inspect
    from app.training.admin_train import train_from_catalogs
    sig = inspect.signature(train_from_catalogs)
    assert "rebuild" in sig.parameters
    assert sig.parameters["rebuild"].default is False


def test_the_router_passes_rebuild_through():
    from app.training.router import TrainCatalogBody
    b = TrainCatalogBody(catalogs=["/a.lrcat"], aspects=["wb"], rebuild=True)
    assert b.rebuild is True
    assert TrainCatalogBody(catalogs=["/a.lrcat"]).rebuild is False   # off by default


def test_a_constant_target_is_learned_as_a_bias():
    """The measured symptom that motivated rebuild: the photographer's parametric curve is
    a CONSTANT 35 across all three trained catalogs, yet the shipped model predicts 0 for
    it (and 6.36 for vibrance, which is a constant 0). A ridge fits a constant with its
    BIAS and ~zero weights — this proves the PIPELINE does that correctly, which is what
    localised the fault to the merged model rather than the trainer.
    """
    import numpy as np, shutil, tempfile
    from pathlib import Path
    from app.training.dataset import Sample
    from app.training.train import train, NUMPY_MODEL
    from app.training.regressor_numpy import HeteroscedasticRidge
    from app.training.develop_params import TARGET_NAMES

    bak = Path(tempfile.mkdtemp()) / "bak.npz"
    had = Path(NUMPY_MODEL).exists()
    if had:
        shutil.copy(NUMPY_MODEL, bak)
    try:
        rng = np.random.default_rng(0)
        S = []
        for i in range(300):
            v = {n: 0.0 for n in TARGET_NAMES}
            v["param_darks"] = 35.0                    # a constant, like the real catalogs
            v["temp_delta"] = float(rng.normal(0, 300))
            S.append(Sample(basename=str(i), cluster_key=f"c{i % 8}",
                            features=rng.normal(0, 1, 48), as_shot_temp=5500.0,
                            as_shot_tint=0.0, values=v, crop=None))
        train(S)
        m = HeteroscedasticRidge.load(Path(NUMPY_MODEL))
        i = TARGET_NAMES.index("param_darks")
        bias = float(m.W[-1, i])
        assert abs(bias - 35.0) < 2.0, \
            f"a constant target must be learned as a bias; got {bias:.2f} for a constant 35"
        j = TARGET_NAMES.index("vibrance")
        assert abs(float(m.W[-1, j])) < 1.0, "a constant-zero target must predict ~0"
    finally:
        if had:
            shutil.copy(bak, NUMPY_MODEL)
