"""Module 2 tests — the three-bucket design guardrails.

These tests encode the non-negotiable rules:
  - 'Similar' (near-duplicate) NEVER routes a frame to Rejected.
  - A quality FAILURE is the ONLY path to Rejected.
  - A delivery cap constrains Selected only; overflow -> Extra, never Rejected.
"""
from __future__ import annotations

import numpy as np

from app.culling.classifier import CullResult, QualityGate, classify, quality_passes
from app.culling.detectors import FrameSignals


def sig(q=0.9, blink=False, focus=False, exposure_ok=True, phash=0, emb=None):
    return FrameSignals(
        quality_score=q, blink_flag=blink, focus_flag=focus,
        exposure_ok=exposure_ok, phash=phash,
        embedding=emb if emb is not None else np.ones(64, dtype=np.float32),
    )


def test_similar_never_routes_to_rejected():
    # Two near-identical, high-quality frames in the SAME group. With the default
    # Keep 2 / Extra 1, both are keepers — the per-burst counts are honored literally,
    # so a pair keeps BOTH rather than demoting one. Neither is ever rejected.
    signals = {0: sig(q=0.95), 1: sig(q=0.90)}
    groups = {0: 1, 1: 1}  # same duplicate group == 'Similar'
    res = classify([0, 1], signals, groups)
    buckets = {res[0].bucket, res[1].bucket}
    assert "Rejected" not in buckets
    assert buckets == {"Selected"}


def test_per_burst_keep_and_extra_counts_are_honored_literally():
    """Keep N / Extra M means the best N of a burst are Selected, the next M Extra, the
    rest Rejected — exactly. The old logic capped keepers at 2 (so Keep 3 did nothing) and
    dropped the 2nd keeper unless within a 0.06 quality margin, so bursts kept too few."""
    signals = {i: sig(q=0.9 - 0.05 * i) for i in range(6)}
    groups = {i: 1 for i in range(6)}   # one burst of 6

    def counts(keep, extra):
        res = classify(list(range(6)), signals, groups,
                       per_group=keep, extras_per_group=extra)
        b = [res[i].bucket for i in range(6)]
        return b.count("Selected"), b.count("Extra"), b.count("Rejected")

    assert counts(2, 1) == (2, 1, 3)
    assert counts(1, 1) == (1, 1, 4)
    assert counts(3, 1) == (3, 1, 2)      # Keep 3 now actually keeps 3
    assert counts(2, 0) == (2, 0, 4)


def test_a_singleton_is_always_selected_regardless_of_keep_count():
    res = classify([0], {0: sig(q=0.2)}, {0: 1}, per_group=2, extras_per_group=1)
    assert res[0].bucket == "Selected"


def test_only_quality_failure_is_rejected():
    signals = {
        0: sig(q=0.95),                 # good -> Selected
        1: sig(q=0.10, focus=True),     # hard blur -> Rejected
        2: sig(q=0.20, blink=True),     # blink -> Rejected
        3: sig(q=0.05, exposure_ok=False),  # blown -> Rejected
    }
    groups = {0: 1, 1: 2, 2: 3, 3: 4}
    res = classify([0, 1, 2, 3], signals, groups)
    assert res[0].bucket == "Selected"
    assert res[1].bucket == "Rejected"
    assert res[2].bucket == "Rejected"
    assert res[3].bucket == "Rejected"


def test_quality_gate_ignores_grouping():
    # A blinking frame fails regardless of being alone or grouped.
    assert quality_passes(sig(q=0.9)) is True
    assert quality_passes(sig(q=0.9, blink=True)) is False
    assert quality_passes(sig(q=0.9, focus=True)) is False
    assert quality_passes(sig(q=0.9, exposure_ok=False)) is False

    # ONLY hard defects reject. A merely low aesthetic score does not: the score is a
    # ranking signal, and rejecting on it is what was throwing away good photos. A weak
    # frame competes for a keeper slot within its group and loses there — it is never
    # binned outright just for scoring low.
    assert quality_passes(sig(q=0.10)) is True


def test_cap_constrains_selected_only_never_rejects():
    # 5 singleton high-quality frames, cap = 2. Expect 2 Selected, 3 Extra, 0 Rejected.
    signals = {i: sig(q=0.9 - i * 0.05) for i in range(5)}
    groups = {i: i + 1 for i in range(5)}  # all distinct groups
    res = classify(list(range(5)), signals, groups, delivery_cap=2)
    counts = {"Selected": 0, "Extra": 0, "Rejected": 0}
    for i in range(5):
        counts[res[i].bucket] += 1
    assert counts["Selected"] == 2
    assert counts["Rejected"] == 0
    assert counts["Extra"] == 3
    # The two highest-quality frames are the Selected ones.
    selected = [i for i in range(5) if res[i].bucket == "Selected"]
    assert selected == [0, 1]


def test_cap_does_not_touch_actual_rejects():
    signals = {0: sig(q=0.9), 1: sig(q=0.8), 2: sig(q=0.1, focus=True)}
    groups = {0: 1, 1: 2, 2: 3}
    res = classify([0, 1, 2], signals, groups, delivery_cap=1)
    assert res[2].bucket == "Rejected"           # quality failure stays rejected
    assert {res[0].bucket, res[1].bucket} == {"Selected", "Extra"}
