"""The ridge must never regularize its intercept.

The design matrix is [standardised features | 1], so the last column is the bias.
Penalising it shrinks predictions toward ZERO instead of toward the target mean, which is
wrong for every slider in this app — highlights -62, shadows +62, whites -54, blacks +70,
contrast -21.

MEASURED with the bug, highlights on a held-out camera: l2=5 gave MAE 12.97, l2=500 gave
17.59, and l2=5000 gave 49.34 against a mean baseline of 13.75. A ridge driven to
l2 -> infinity must CONVERGE on that baseline; diverging past it is the signature of an
intercept being pulled to zero while the targets sit near -62.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.training.regressor_numpy import HeteroscedasticRidge, _penalty


def _data(offset: float, n: int = 400, d: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = X @ rng.normal(size=d) + offset + rng.normal(scale=2.0, size=n)
    return X, y, np.stack([y] * 3, 1)


def test_the_penalty_leaves_the_bias_column_free():
    P = _penalty(500.0, 7)
    assert P[-1, -1] == 0.0, "the intercept is being regularized"
    assert np.allclose(np.diag(P)[:-1], 500.0)
    assert np.allclose(P - np.diag(np.diag(P)), 0.0)      # diagonal only


@pytest.mark.parametrize("offset", [-62.0, 0.0, 70.0])
def test_infinite_regularization_converges_on_the_mean_not_on_zero(offset):
    """The property the bug violated. With l2 enormous every feature weight is crushed,
    so the model can only predict its intercept — which must be the target's mean."""
    X, y, Y = _data(offset)
    m = HeteroscedasticRidge(l2=1e10).fit(X, Y)
    pred, _ = m.predict(X)
    assert m.W[-1, 0] == pytest.approx(y.mean(), abs=1e-6)
    assert float(np.mean(np.abs(y - pred[:, 0]))) == pytest.approx(
        float(np.mean(np.abs(y - y.mean()))), rel=1e-6)


def test_heavier_regularization_never_diverges_past_the_mean_baseline():
    """Monotone degradation toward the baseline, never past it — l2=5000 scoring 49 on a
    baseline of 13.7 is what exposed the bug."""
    X, y, Y = _data(-62.0)
    baseline = float(np.mean(np.abs(y - y.mean())))
    prev = 0.0
    for l2 in (1, 10, 100, 1e4, 1e7, 1e10):
        pred, _ = HeteroscedasticRidge(l2=l2).fit(X, Y).predict(X)
        mae = float(np.mean(np.abs(y - pred[:, 0])))
        assert mae <= baseline + 1e-6, f"l2={l2:g} diverged past the mean baseline"
        assert mae >= prev - 1e-9, f"l2={l2:g} improved as regularization grew"
        prev = mae


def test_near_zero_regularization_matches_ordinary_least_squares():
    X, y, Y = _data(-62.0)
    m = HeteroscedasticRidge(l2=1e-9).fit(X, Y)
    Xb = np.concatenate([(X - X.mean(0)) / (X.std(0) + 1e-6),
                         np.ones((len(X), 1))], axis=1)
    ols = np.linalg.lstsq(Xb, y, rcond=None)[0]
    assert np.abs(m.W[:, 0] - ols).max() < 1e-8


def test_the_masked_path_gets_the_same_treatment_as_the_unmasked_one():
    """Two separate solves in fit(); a fix applied to only one would be invisible until a
    catalog with missing targets came along."""
    X, y, Y = _data(-62.0)
    a = HeteroscedasticRidge(l2=5.0).fit(X, Y)
    b = HeteroscedasticRidge(l2=5.0).fit(X, Y, mask=np.ones_like(Y, dtype=bool))
    assert np.abs(a.W - b.W).max() == pytest.approx(0.0, abs=1e-12)
    m = HeteroscedasticRidge(l2=1e10).fit(X, Y, mask=np.ones_like(Y, dtype=bool))
    assert m.W[-1, 0] == pytest.approx(y.mean(), abs=1e-6)


def test_loading_a_saved_model_is_unaffected_by_the_fix(tmp_path):
    """The fix is forward-looking: it changes how a model is FIT, never how one already
    trained is read or evaluated. Shipped predictions must be byte-identical."""
    X, y, Y = _data(-62.0)
    m = HeteroscedasticRidge(l2=5.0).fit(X, Y)
    before, _ = m.predict(X)
    p = tmp_path / "m.npz"
    m.save(p)
    after, _ = HeteroscedasticRidge.load(p).predict(X)
    assert np.array_equal(before, after)
