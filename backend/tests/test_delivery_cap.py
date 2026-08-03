"""'Cull to exact number' — the delivery cap.

The photographer sets a number because a client contracted for it. The cap must keep the
BEST N (ranked by quality) and push the rest to EXTRA, never Rejected — an overflow photo
is a fine photo that simply didn't fit the count, and binning it would lose a keeper.
"""
from __future__ import annotations

import collections

from app.culling.classifier import classify
from app.culling.detectors import FrameSignals


def _sig(q):
    return FrameSignals(quality_score=q, blink_flag=False, focus_flag=False, exposure_ok=True)


def _run(n, cap):
    idx = list(range(n))
    signals = {i: _sig(0.9 - i * 0.001) for i in idx}   # descending quality
    groups = {i: i for i in idx}                        # each its own group (no dedup demotion)
    res = classify(idx, signals, groups, delivery_cap=cap, per_group=2, extras_per_group=1)
    return res, collections.Counter(r.bucket for r in res.values())


def test_cap_keeps_exactly_that_many_selected():
    _, c = _run(20, 5)
    assert c["Selected"] == 5


def test_overflow_goes_to_extra_never_rejected():
    res, c = _run(20, 5)
    assert c["Rejected"] == 0, "an overflow photo is a keeper that didn't fit — never reject it"
    assert c["Extra"] == 15


def test_the_cap_keeps_the_BEST_ones():
    res, _ = _run(20, 5)
    kept = [i for i, r in res.items() if r.bucket == "Selected"]
    assert kept == [0, 1, 2, 3, 4], "the cap must keep the highest-quality frames"


def test_a_cap_above_the_supply_is_not_padded():
    """It is a MAXIMUM. With fewer keepers than the number asked for you get fewer — the
    culler will not promote a blinked/blurred frame just to hit a count."""
    _, c = _run(20, 50)
    assert c["Selected"] == 20


def test_no_cap_selects_everything_that_passes():
    _, c = _run(20, None)
    assert c["Selected"] == 20


# --- "Cull to exact number" must be EXACT, not a maximum --------------------------
def _mixed(n, cap, defective=0):
    """n photos in bursts of 3 (so some land in Extra); the last `defective` have shut
    eyes — a hard defect that must never be delivered."""
    idx = list(range(n))
    signals = {}
    for i in idx:
        bad = i >= n - defective
        signals[i] = FrameSignals(quality_score=0.9 - i * 0.001, blink_flag=bad,
                                  focus_flag=False, exposure_ok=not bad)
    groups = {i: i // 3 for i in idx}
    res = classify(idx, signals, groups, delivery_cap=cap, per_group=1, extras_per_group=1)
    sel = [i for i, r in res.items() if r.bucket == "Selected"]
    return res, signals, sel


def test_tops_up_from_extras_to_hit_the_exact_number():
    """Fewer keepers than asked for used to silently deliver short — a client who
    contracted 25 could receive 20."""
    _, _, sel = _mixed(30, 25)
    assert len(sel) == 25


def test_tops_up_using_duplicates_rather_than_delivering_short():
    """A duplicate-rejected frame is a real photo (a near-identical one was preferred),
    so it may fill the count."""
    _, _, sel = _mixed(30, 30)
    assert len(sel) == 30


def test_never_promotes_a_defective_photo_to_hit_the_number():
    """The line that must not move: padding a delivery with shut eyes / destroyed
    exposure / genuine blur is worse than delivering fewer."""
    _, signals, sel = _mixed(30, 28, defective=6)
    assert all(not signals[i].blink_flag for i in sel), "a defective photo was delivered"
    assert len(sel) == 24, "delivers what is genuinely usable, and no more"
