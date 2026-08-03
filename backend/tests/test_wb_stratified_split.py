"""Tests for the WB evaluation harness: shoot-level grouped split + V7 stratified gate."""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pytest

from wb_x10.evaluation.stratified import (
    STRATUM_BOUNDS, SplitLeakError, assert_no_shoot_leak, classify_stratum,
    grouped_split, stratified_metrics,
)


@dataclass
class FakeSample:
    cluster_key: str
    as_shot_temp: float
    temp_delta: float = 0.0
    tint_delta: float = 0.0


def _dataset(n_shoots=10, per_shoot=20, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n_shoots):
        k = float(rng.uniform(2800, 7500))
        for _ in range(per_shoot):
            out.append(FakeSample(cluster_key=f"shoot{s}", as_shot_temp=k,
                                  temp_delta=float(rng.normal(0, 200))))
    return out


def test_grouped_split_no_shoot_overlap():
    samples = _dataset()
    tr, val = grouped_split(samples, val_frac=0.2, seed=1)
    tr_keys = {s.cluster_key for s in tr}
    va_keys = {s.cluster_key for s in val}
    assert tr_keys and va_keys
    assert not (tr_keys & va_keys)          # zero overlap — the whole point
    assert len(tr) + len(val) == len(samples)


def test_grouped_split_deterministic():
    samples = _dataset()
    a = grouped_split(samples, 0.2, seed=7)[1]
    b = grouped_split(samples, 0.2, seed=7)[1]
    assert {s.cluster_key for s in a} == {s.cluster_key for s in b}


def test_grouped_split_refuses_single_shoot():
    samples = [FakeSample("only", 5000.0) for _ in range(50)]
    with pytest.raises(SplitLeakError):
        grouped_split(samples, 0.2, seed=0)


def test_leak_assertion_fires_on_deliberate_leak():
    """NEGATIVE test (verification #1): feed a deliberately leaking split; the guard MUST raise."""
    shared = FakeSample("shoot_shared", 5000.0)
    train = [shared, FakeSample("shoot_a", 3000.0)]
    val = [shared, FakeSample("shoot_b", 6000.0)]     # shoot_shared on BOTH sides = leak
    with pytest.raises(SplitLeakError):
        assert_no_shoot_leak(train, val)


def test_classify_stratum_thresholds():
    assert classify_stratum(3000.0) == "indoor"
    assert classify_stratum(4200.0) == "mixed"      # boundary is inclusive-low
    assert classify_stratum(5000.0) == "mixed"
    assert classify_stratum(5200.0) == "outdoor"
    assert classify_stratum(None) == "mixed"         # missing EXIF -> mixed, never dropped
    assert classify_stratum(6000.0, has_exif_wb=False) == "mixed"


def test_v7_sees_sign_flip():
    # indoor predicts +300 too high, outdoor -300 too low -> opposite signs, must be flagged
    ast, pred, true = [], [], []
    for _ in range(50):
        ast.append(3000.0); true.append(0.0); pred.append(300.0)      # indoor +300
    for _ in range(50):
        ast.append(6000.0); true.append(0.0); pred.append(-300.0)     # outdoor -300
    res = stratified_metrics(pred, true, ast, train_mean_delta=0.0)
    assert res.sign_flip is True
    assert res.bucket_spread >= 500
    strata = {r.stratum: r for r in res.rows}
    assert strata["indoor"].signed_mean > 0 and strata["outdoor"].signed_mean < 0
