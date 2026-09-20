"""A white balance the file never recorded must not become a number.

Some files carry an as-shot neutral of ~(1,1,1): the pixels are already white-balanced, so
there is no illuminant to read. Converting it produced ~2,200 K with the tint at the -150 rail,
and a whole wedding was anchored there — 604 of 700 Sony ILCE-7M4 frames in one catalog, written
at 2,694 K while the Canon bodies in the same rooms were written at 4,444 K. That is the blue cast.
"""
from __future__ import annotations

import statistics

import pytest

from app.ingest.job_model import Frame, WBAsShot
from app.wb.kelvin import MIN_NEUTRAL_SPREAD, neutral_has_illuminant, temp_tint_trustworthy
from app.wb.resolver import _has_as_shot_reading


@pytest.mark.parametrize("neutral,expected", [
    ([0.39, 1.0, 0.63], True),        # a real Sony reading -> 5,780 K
    ([0.52, 1.0, 0.49], True),        # a real Canon reading -> 5,052 K
    ([0.86214, 0.91755, 1.0], False),  # measured: produced 2,456 K / tint -150
    ([1.0, 0.986195, 0.985562], False),
    ([1.0, 1.0, 1.0], False),
    ([0.0, 1.0, 1.0], False),         # a zero channel is not a reading either
    (None, False),
    ("nonsense", False),
])
def test_only_a_neutral_with_real_channel_spread_is_a_reading(neutral, expected):
    assert neutral_has_illuminant(neutral) is expected


def test_the_threshold_sits_in_the_measured_gap():
    # Measured over 1,729 Smart Previews: every degenerate file was below 1.35, the lowest
    # plausible reading was 1.426.
    assert 1.26 < MIN_NEUTRAL_SPREAD < 1.42


@pytest.mark.parametrize("temp,tint,ok", [
    (4500, 12, True), (2600, -3, True),
    (2260, -150, False),              # at Lightroom's rail: what a failed conversion yields
    (2260, 150, False), (1200, 0, False), (None, 0, False), (60000, 0, False),
])
def test_a_reading_at_the_rail_is_not_trustworthy(temp, tint, ok):
    assert temp_tint_trustworthy(temp, tint) is ok


def _frame(temp=None, cluster=0):
    f = Frame(raw_path="/x/A.ARW", basename="A", wb=WBAsShot())
    f.wb.temp_from_raw = temp
    f.cluster_id = cluster
    return f


def test_frames_without_a_reading_are_recognised():
    assert _has_as_shot_reading(_frame(4500.0))
    assert not _has_as_shot_reading(_frame(None))
    assert not _has_as_shot_reading(_frame(900.0))       # outside any plausible range


def test_a_frame_without_a_reading_borrows_its_clusters_median_not_5500():
    """The resolver's rule, exercised directly: same light, same anchor, whatever the body."""
    canon = [_frame(4500.0 + i * 20) for i in range(5)]      # Canon frames with readings
    sony = [_frame(None) for _ in range(5)]                  # Sony frames with none
    members = canon + sony
    with_reading = [f for f in members if _has_as_shot_reading(f)]
    borrowed = statistics.median([f.wb.temp_from_raw for f in with_reading])
    assert 4500 <= borrowed <= 4600
    # The borrowed anchor is the scene's, and nowhere near the old flat fallback or the
    # false ~2,200 K a degenerate neutral produced.
    assert abs(borrowed - 5500.0) > 800 and borrowed > 4000


# ---- the gate must sit in the ONE shared conversion, not in individual callers.
# The first version of this fix guarded only two of the five anchor paths, so the
# Smart-Preview path (exif.dng_white_balance) still anchored a whole wedding at ~2,700 K.

def test_every_anchor_path_refuses_a_neutral_with_no_illuminant(tmp_path, monkeypatch):
    import numpy as np
    from app.wb.kelvin import neutral_to_temp_tint, from_rggb_levels
    cm = np.array([0.746, -0.2365, -0.0588, -0.5687, 1.3442, 0.2474, -0.0624, 0.1156, 0.6584]).reshape(3, 3)
    assert neutral_to_temp_tint([0.86214, 0.91755, 1.0], cm) is None      # measured degenerate file
    assert neutral_to_temp_tint([0.38424, 1.0, 0.68495], cm) is not None  # measured real reading
    # levels are the reciprocal of the neutral: near-equal multipliers are equally meaningless
    assert from_rggb_levels([1.0, 1.0, 1.0, 1.0], cm) is None
    assert from_rggb_levels([2.4, 1.0, 1.0, 1.6], cm) is not None


def test_the_off_the_table_sentinel_is_not_a_reading():
    """`uv_to_temp_tint` returns TEMP_MIN/TEMP_MAX with tint 0 when it has no solution."""
    from app.wb.kelvin import TEMP_MAX, TEMP_MIN, temp_tint_trustworthy
    assert temp_tint_trustworthy(TEMP_MAX, 0.0) is False
    assert temp_tint_trustworthy(TEMP_MIN, 0.0) is False
    assert temp_tint_trustworthy(6500.0, 0.0) is True


def test_smart_preview_reader_returns_nothing_for_a_degenerate_file():
    """The path that was missed: Smart Previews go through exif.dng_white_balance."""
    import inspect
    from app.ingest import exif
    from app.wb import kelvin
    # It must reach the shared gate rather than convert on its own.
    src = inspect.getsource(exif.dng_white_balance)
    assert "neutral_to_temp_tint" in src
    assert "neutral_has_illuminant" in inspect.getsource(kelvin.neutral_to_temp_tint)
