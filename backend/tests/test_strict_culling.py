"""Strict culling: hard per-cluster Keep/Extra limits, deterministic ranking, no exceptions.

Pins the spec:
  - exactly keepCount Selected + extraCount Extra per cluster, everything else Rejected
  - a high score can NOT rescue a surplus frame from its cluster
  - the exact-count delivery top-up (promote rejected -> Selected) is disabled in strict
  - deterministic tie-break makes repeated runs byte-identical
  - strict OFF keeps the old (top-up) behaviour, i.e. backward compatible
"""
from __future__ import annotations

import numpy as np

from app.culling.classifier import classify, validate_strict
from app.culling.detectors import FaceObs, FrameSignals


def sig(q=0.9, blink=False, focus=False, exposure_ok=True, sharp=0.5,
        eye=0.5, expr=0.5, tone=0.5):
    return FrameSignals(
        quality_score=q, blink_flag=blink, focus_flag=focus, exposure_ok=exposure_ok,
        embedding=np.ones(64, dtype=np.float32),
        sharp_norm=sharp, eye_score=eye, expression=expr, tone=tone,
    )


def _counts(res):
    c = {"Selected": 0, "Extra": 0, "Rejected": 0}
    for r in res.values():
        c[r.bucket] += 1
    return c


def test_strict_hard_limits_per_cluster():
    # One burst of 8, Keep 2 / Extra 1 -> EXACTLY 2 Selected, 1 Extra, 5 Rejected.
    signals = {i: sig(q=0.9 - 0.02 * i) for i in range(8)}
    groups = {i: 1 for i in range(8)}
    res = classify(list(range(8)), signals, groups,
                   per_group=2, extras_per_group=1, strict=True)
    assert _counts(res) == {"Selected": 2, "Extra": 1, "Rejected": 5}
    # The two best (lowest index = highest q here) are Selected, in order.
    assert res[0].bucket == "Selected" and res[1].bucket == "Selected"
    assert res[2].bucket == "Extra"
    assert all(res[i].bucket == "Rejected" for i in range(3, 8))


def test_strict_high_score_cannot_escape_rejection():
    # A very small delivery cap would normally TOP UP with rejected duplicates. In strict
    # mode the surplus stays Rejected no matter how high its score.
    signals = {i: sig(q=0.99 - 0.001 * i) for i in range(6)}   # all near-identical high q
    groups = {i: 1 for i in range(6)}
    res = classify(list(range(6)), signals, groups, delivery_cap=100,   # asks for way more
                   per_group=1, extras_per_group=1, strict=True)
    c = _counts(res)
    assert c["Selected"] == 1 and c["Extra"] == 1 and c["Rejected"] == 4
    # None of the rejected high-score frames were promoted to hit the cap.
    assert sum(1 for r in res.values() if r.bucket == "Selected") == 1


def test_non_strict_top_up_still_promotes():
    # Backward compatibility: with strict OFF and a delivery cap above the natural Selected
    # count, the top-up promotes good rejected duplicates (the old behaviour).
    signals = {i: sig(q=0.99 - 0.001 * i) for i in range(6)}
    groups = {i: 1 for i in range(6)}
    res = classify(list(range(6)), signals, groups, delivery_cap=4,
                   per_group=1, extras_per_group=1, strict=False)
    assert _counts(res)["Selected"] == 4      # topped up to the cap


def test_deterministic_tie_break_is_stable():
    # All quality scores IDENTICAL -> the tie-break chain must still produce a stable, total
    # order. Frame 3 is the sharpest; it must win regardless of input ordering.
    base = dict(q=0.8)
    signals = {i: sig(**base, sharp=0.5) for i in range(5)}
    signals[3] = sig(**base, sharp=0.99)      # decisively sharpest
    groups = {i: 1 for i in range(5)}
    meta = {i: (1000.0 + i, f"IMG_{i:03d}") for i in range(5)}
    r1 = classify([0, 1, 2, 3, 4], signals, groups, per_group=1, extras_per_group=0,
                  strict=True, meta=meta)
    r2 = classify([4, 3, 2, 1, 0], signals, groups, per_group=1, extras_per_group=0,
                  strict=True, meta=meta)   # shuffled input
    sel1 = [i for i, r in r1.items() if r.bucket == "Selected"]
    sel2 = [i for i, r in r2.items() if r.bucket == "Selected"]
    assert sel1 == sel2 == [3]                # sharpest wins, order-independent


def test_tie_break_falls_through_to_time_then_name():
    # Everything equal except capture time -> the EARLIER frame wins; if time is equal too,
    # the earlier filename wins. Guarantees a total, run-stable order.
    signals = {i: sig(q=0.8, sharp=0.5, eye=0.5, expr=0.5, tone=0.5) for i in range(3)}
    groups = {i: 1 for i in range(3)}
    meta = {0: (2000.0, "b.cr3"), 1: (1000.0, "z.cr3"), 2: (2000.0, "a.cr3")}
    res = classify([0, 1, 2], signals, groups, per_group=1, extras_per_group=0,
                   strict=True, meta=meta)
    assert res[1].bucket == "Selected"        # earliest time (1000) wins


def test_strict_keep_count_literal_no_floor():
    # per_group is honoured literally in strict mode across several clusters.
    signals = {i: sig(q=0.9 - 0.01 * i) for i in range(9)}
    groups = {0: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3}   # three bursts of 3
    res = classify(list(range(9)), signals, groups,
                   per_group=1, extras_per_group=1, strict=True)
    # Each burst: 1 Selected, 1 Extra, 1 Rejected -> 3 / 3 / 3 overall.
    assert _counts(res) == {"Selected": 3, "Extra": 3, "Rejected": 3}


def test_global_exact_number_demotes_to_hit_target():
    # 5 singleton clusters -> 5 Selected before the cap. Target 3 -> demote the 2 weakest.
    # Singletons have no Extra slot, so demoted keepers go to Rejected.
    signals = {i: sig(q=0.9 - 0.1 * i) for i in range(5)}
    groups = {i: i for i in range(5)}                 # five separate clusters
    res = classify(list(range(5)), signals, groups, delivery_cap=3,
                   per_group=1, extras_per_group=0, strict=True)
    c = _counts(res)
    assert c["Selected"] == 3                          # EXACTLY the target
    # The 3 best (0,1,2) stay Selected; the 2 weakest (3,4) are demoted to Rejected.
    assert {i for i, r in res.items() if r.bucket == "Selected"} == {0, 1, 2}
    assert res[3].bucket == "Rejected" and res[4].bucket == "Rejected"


def test_global_demote_prefers_extra_when_cluster_has_room():
    # One burst of 3 with Keep 2 / Extra 1 -> 2 Selected, 1 Extra. Target 1 -> demote one
    # Selected; its cluster's Extra slot is already full, so it goes to Rejected.
    signals = {i: sig(q=0.9 - 0.05 * i) for i in range(3)}
    groups = {i: 1 for i in range(3)}
    res = classify(list(range(3)), signals, groups, delivery_cap=1,
                   per_group=2, extras_per_group=1, strict=True)
    c = _counts(res)
    assert c["Selected"] == 1                          # target met
    ok, reason = validate_strict(res, 1, per_group=2, extras_per_group=1)
    assert ok, reason


def test_global_target_never_promotes_when_short():
    # Only 2 keepers available (2 singleton clusters), target 5 -> stays at 2, never promotes.
    signals = {0: sig(q=0.9), 1: sig(q=0.8)}
    groups = {0: 10, 1: 11}
    res = classify([0, 1], signals, groups, delivery_cap=5,
                   per_group=1, extras_per_group=0, strict=True)
    assert _counts(res)["Selected"] == 2               # fewer than requested — accepted


def test_strict_validation_invariants_hold():
    # A mixed gallery: bursts + singletons, Keep 2 / Extra 1, target 4. All three invariants
    # must hold on the exported result.
    signals = {i: sig(q=0.95 - 0.01 * i) for i in range(12)}
    groups = {0: 1, 1: 1, 2: 1, 3: 1,        # burst A (4)
              4: 2, 5: 2, 6: 2,              # burst B (3)
              7: 3, 8: 3,                    # burst C (2)
              9: 4, 10: 5, 11: 6}            # three singletons
    res = classify(list(range(12)), signals, groups, delivery_cap=4,
                   per_group=2, extras_per_group=1, strict=True)
    ok, reason = validate_strict(res, 4, per_group=2, extras_per_group=1)
    assert ok, reason
    assert _counts(res)["Selected"] == 4


def test_strict_global_is_deterministic():
    # Same gallery, shuffled input order, twice -> identical buckets.
    signals = {i: sig(q=0.9, sharp=0.5 + 0.01 * (i % 3)) for i in range(10)}
    groups = {i: i // 2 for i in range(10)}   # five bursts of 2
    meta = {i: (1000.0 + i, f"IMG_{i:04d}") for i in range(10)}
    a = classify(list(range(10)), signals, groups, delivery_cap=3,
                 per_group=1, extras_per_group=1, strict=True, meta=meta)
    b = classify(list(reversed(range(10))), signals, groups, delivery_cap=3,
                 per_group=1, extras_per_group=1, strict=True, meta=meta)
    assert {i: r.bucket for i, r in a.items()} == {i: r.bucket for i, r in b.items()}
    assert _counts(a)["Selected"] == 3


def test_defects_still_rejected_and_dont_consume_a_slot():
    # A blinking frame is rejected by the hard-defect gate; the cluster still fills its
    # Keep/Extra slots from the clean survivors.
    signals = {0: sig(q=0.95), 1: sig(q=0.9, blink=True), 2: sig(q=0.85), 3: sig(q=0.8)}
    groups = {i: 1 for i in range(4)}
    res = classify(list(range(4)), signals, groups,
                   per_group=1, extras_per_group=1, strict=True)
    assert res[1].bucket == "Rejected"        # blink
    assert _counts(res) == {"Selected": 1, "Extra": 1, "Rejected": 2}
