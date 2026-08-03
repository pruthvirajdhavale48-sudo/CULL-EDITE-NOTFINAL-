"""Unit tests for the V4 white-balance system (Task 8).

Runnable with pytest, or directly:  python -m app.wb.v4.tests.test_wbv4
Covers the pieces that do NOT need a catalog: feature extraction + layout, config
round-trips, scaler math, both models' fit/predict/save/load, metrics, importance,
the exact MLP architecture, and leakage-safe cluster splitting.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from app.wb.v4 import (FeatureConfig, FeatureExtractor, FeatureGroups, TrainConfig,
                       make_model, wb_metrics)
from app.wb.v4.config import TARGETS
from app.wb.v4.dataset import V4Dataset, V4Sample
from app.wb.v4.importance import permutation_importance
from app.wb.v4.model import Scaler, WBMLPModel, WBRidgeModel, build_mlp
from app.training.camera import CameraRegistry, LensRegistry


def _rgb(seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((48, 48, 3)) * 255).astype(np.uint8)


# --- feature extraction ------------------------------------------------------------------
def test_extractor_dim_matches_names():
    fx = FeatureExtractor(FeatureConfig(hist_bins=8))
    vec, names = fx.extract(_rgb(), meta=None, face_boxes=[(5, 5, 20, 20)])
    assert vec.shape[0] == len(names) == fx.dim
    assert np.isfinite(vec).all()


def test_disabling_groups_shrinks_vector():
    full = FeatureExtractor(FeatureConfig(groups=FeatureGroups())).dim
    no_hist = FeatureExtractor(
        FeatureConfig(groups=FeatureGroups(use_histograms=False))).dim
    assert no_hist < full


def test_extractor_deterministic():
    fx = FeatureExtractor(FeatureConfig(hist_bins=6))
    a, _ = fx.extract(_rgb(1), None, None)
    b, _ = fx.extract(_rgb(1), None, None)
    assert np.array_equal(a, b)


def test_face_group_zero_when_no_face():
    fx = FeatureExtractor(FeatureConfig(groups=FeatureGroups(
        use_metadata=False, use_histograms=False, use_illuminant=False,
        use_neutral_detector=False, use_scene_brightness=False)))
    vec, names = fx.extract(_rgb(), None, face_boxes=None)
    assert names[0] == "face_present" and vec[0] == 0.0


# --- config round-trips ------------------------------------------------------------------
def test_feature_config_roundtrip():
    c = FeatureConfig(groups=FeatureGroups(use_faces=False), hist_bins=10, include_lens=True)
    c2 = FeatureConfig.from_dict(c.to_dict())
    assert c2.hist_bins == 10 and c2.include_lens and not c2.groups.use_faces


def test_train_config_roundtrip():
    t = TrainConfig(model_type="mlp", hidden=(256, 128), lr=5e-4, patience=9)
    t2 = TrainConfig.from_dict(t.to_dict())
    assert t2.hidden == (256, 128) and t2.lr == 5e-4 and t2.patience == 9


# --- scaler ------------------------------------------------------------------------------
def test_scaler_roundtrip_and_constant_column():
    X = np.c_[np.random.randn(50), np.full(50, 3.0)].astype(np.float32)  # 2nd col constant
    s = Scaler().fit(X)
    assert np.allclose(s.inverse_transform(s.transform(X)), X, atol=1e-4)
    assert s.sd[1] == 1.0                              # constant column not divided by ~0


# --- architecture (spec) -----------------------------------------------------------------
def test_mlp_architecture_is_spec():
    import torch.nn as nn
    net = build_mlp(80, (512, 256, 128), 0.2)
    lins = [m for m in net if isinstance(m, nn.Linear)]
    drops = [m for m in net if isinstance(m, nn.Dropout)]
    assert [(l.in_features, l.out_features) for l in lins] == \
        [(80, 512), (512, 256), (256, 128), (128, 2)]
    assert len(drops) == 2 and all(abs(d.p - 0.2) < 1e-9 for d in drops)


# --- models ------------------------------------------------------------------------------
def _linear_task(n=300, d=24, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    w = rng.standard_normal((d, 2)).astype(np.float32)
    Y = (X @ w) * np.array([300.0, 8.0]) + np.array([100.0, 2.0])
    return X[:240], Y[:240], X[240:], Y[240:], [f"f{i}" for i in range(d)]


def test_ridge_fit_predict_save_load():
    Xtr, Ytr, Xte, Yte, names = _linear_task()
    m = make_model(names, FeatureConfig(), TrainConfig(model_type="ridge"))
    m.fit(Xtr, Ytr, Xte, Yte)
    p = m.predict(Xte)
    assert p.shape == (Xte.shape[0], 2)
    with tempfile.TemporaryDirectory() as d:
        sp = m.save(Path(d) / "m")
        p2 = WBRidgeModel.load(sp).predict(Xte)
    assert np.allclose(p, p2, atol=1e-3)


def test_mlp_fit_predict_save_load():
    Xtr, Ytr, Xte, Yte, names = _linear_task()
    m = make_model(names, FeatureConfig(),
                   TrainConfig(model_type="mlp", max_epochs=30, patience=8,
                               batch_size=64, device="cpu"))
    m.fit(Xtr, Ytr, Xte, Yte)
    p = m.predict(Xte)
    assert p.shape == (Xte.shape[0], 2) and np.isfinite(p).all()
    with tempfile.TemporaryDirectory() as d:
        sp = m.save(Path(d) / "m")
        p2 = WBMLPModel.load(sp).predict(Xte)
    assert np.allclose(p, p2, atol=1e-3)


# --- metrics -----------------------------------------------------------------------------
def test_metrics_perfect_prediction():
    t = np.array([10.0, -20.0, 300.0]); n = np.array([1.0, -2.0, 3.0])
    m = wb_metrics(t, t, n, n)
    assert m.temp["median"] == 0 and m.within[50] == 1.0 and m.n == 3


def test_metrics_within_buckets_monotonic():
    true = np.zeros(100); pred = np.linspace(0, 500, 100)
    m = wb_metrics(pred, true, np.zeros(100), np.zeros(100))
    ks = sorted(m.within)
    fr = [m.within[k] for k in ks]
    assert all(fr[i] <= fr[i + 1] for i in range(len(fr) - 1))     # non-decreasing in K


# --- importance --------------------------------------------------------------------------
def test_permutation_importance_ranks_all_features():
    Xtr, Ytr, Xte, Yte, names = _linear_task(d=16)
    m = make_model(names, FeatureConfig(), TrainConfig(model_type="ridge"))
    m.fit(Xtr, Ytr)
    imp = permutation_importance(m, Xte, Yte, names, target="temp", n_repeats=2)
    assert len(imp.ranked) == len(names)
    scores = [s for _, s in imp.ranked]
    assert scores == sorted(scores, reverse=True)                  # ranked descending


# --- dataset split -----------------------------------------------------------------------
def test_split_by_cluster_no_leakage():
    samples = [V4Sample(np.zeros(4, np.float32), 0.0, 0.0, f"shoot{i % 5}", "cam",
                        5000.0, 0.0, f"f{i}") for i in range(60)]
    ds = V4Dataset(samples, ["a", "b", "c", "d"], FeatureConfig(),
                   CameraRegistry(), LensRegistry())
    tr, va = ds.split_by_cluster(val_frac=0.4, seed=1)
    tr_keys = {s.cluster_key for s in tr}
    va_keys = {s.cluster_key for s in va}
    assert tr_keys.isdisjoint(va_keys) and len(tr) + len(va) == 60


def test_targets_constant():
    assert TARGETS == ("temp_delta", "tint_delta")


if __name__ == "__main__":
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:                           # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
