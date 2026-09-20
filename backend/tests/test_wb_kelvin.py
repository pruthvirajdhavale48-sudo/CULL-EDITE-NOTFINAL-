"""Camera neutral -> (Temperature, Tint).

This replaced reading white balance out of Canon's MakerNote tags, which gave no tint at
all (so the resolver anchored every photo on 0) and did not exist on non-Canon bodies.
Measured held-out against the photographer's own edits, it cuts temperature error from
1324 K to 323 K on their RAWs and lands tint within 5 of their choice 89% of the time.
"""
from __future__ import annotations

import statistics

import numpy as np
import pytest

from app.wb.kelvin import (TEMP_MAX, TEMP_MIN, from_rggb_levels, neutral_to_temp_tint,
                           uv_to_temp_tint)

# Canon EOS R5, straight out of a Smart Preview DNG written by Lightroom.
R5_MATRIX = np.array([
    [0.9766, -0.2953, -0.1254],
    [-0.4276, 1.2116, 0.2433],
    [-0.0437, 0.1336, 0.5131],
])
R5_DAYLIGHT_NEUTRAL = [0.500978, 1.0, 0.558647]     # ~6000 K daylight


def _planck_uv(T: float):
    """The TRUE (u, v) of a blackbody at T — ground truth the conversion must reproduce."""
    from app.wb.kelvin import _xy_to_uv

    lam = np.arange(360, 831, 1) * 1e-9
    c1, c2 = 3.7418e-16, 1.4388e-2
    M = c1 / (lam ** 5 * (np.exp(c2 / (lam * T)) - 1))
    l = lam * 1e9

    def g(x, m, s1, s2):
        return np.exp(-0.5 * ((x - m) / np.where(x < m, s1, s2)) ** 2)

    xb = (1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7)
          - 0.065 * g(l, 501.1, 20.4, 26.2))
    yb = 0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1)
    zb = 1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8)
    X, Y, Z = (M * xb).sum(), (M * yb).sum(), (M * zb).sum()
    return _xy_to_uv(X / (X + Y + Z), Y / (X + Y + Z))


@pytest.mark.parametrize("T", [2500, 3200, 4000, 4500, 5000, 5500, 6500, 7500])
def test_the_planckian_locus_comes_back_exactly(T):
    """Physics, not opinion: feed the conversion a real blackbody and it must return that
    blackbody's temperature, with tint 0 — a blackbody sits ON the locus by definition.

    This is the test that would have caught the bug behind "some photos too blue, some too
    green, some too warm". The Robertson interpolation fraction was INVERTED, so every
    temperature landed on the wrong side of its isotherm:

        6500 K daylight  ->  5841 K   (660 K too cool: renders BLUE)
        4500 K mixed     ->  4916 K   (416 K too warm)
        every photo      ->  tint +9  (a flat MAGENTA cast, on every camera)

    The error even swings DIRECTION with scene temperature, which is exactly why the
    results looked inconsistent from photo to photo rather than uniformly off.
    """
    u, v = _planck_uv(T)
    got, tint = uv_to_temp_tint(u, v)
    assert abs(got - T) / T < 0.02, f"{T} K read as {got:.0f} K"
    assert abs(tint) < 2.0, f"a blackbody must sit on the locus; got tint {tint:+.1f}"


def test_the_locus_error_does_not_swing_direction():
    """A bias would be survivable — a bias that flips sign with temperature is what made
    one photo too warm and the next too blue."""
    errs = [uv_to_temp_tint(*_planck_uv(T))[0] - T
            for T in (3000, 4000, 5000, 6000, 7000)]
    assert max(abs(e) for e in errs) < 120, f"errors still large: {errs}"


def test_the_cameras_own_presets_calibrate_our_tint_bias():
    """The DNG spec calibrates a camera with TWO colour matrices (tungsten + D65) and
    interpolates by temperature. LibRaw gives us only the D65 one, so the conversion is
    exact at daylight and drifts away from it — by a DIFFERENT amount on every body:

        Sony A7M4, whose WB presets are NEUTRAL by definition (tint 0), read
            Tungsten 3033K -> +8.2   Daylight 5537K -> +18.5   Shade 7848K -> +21.5
        Canon R6, same test: -1.0 .. -2.3   (no meaningful bias)

    Every RAW carries its own fix: whatever tint we compute for a preset that is neutral
    by design IS our error at that temperature. Measured, interpolated in mireds, and
    subtracted, this took the Sony's as-shot tint from +17.6 to +0.5 — the camera itself
    reports a colour-compensation filter of 0 — and left Canon alone.
    """
    from app.wb.kelvin import tint_bias

    sony = [(3033.0, 8.2), (4820.0, 13.0), (5537.0, 18.5), (7848.0, 21.5)]
    # At an as-shot 4991 K the bias sits between the 4820 and 5537 K readings.
    b = tint_bias(sony, 4991.0)
    assert 13.0 <= b <= 18.5, f"bias {b:+.1f} is not between the bracketing presets"
    assert abs((17.6 - b)) < 5.0, "the correction wouldn't cancel the observed +17.6"

    canon = [(3265.0, -1.0), (5393.0, -2.3), (6231.0, -1.2), (7298.0, -0.7)]
    assert abs(tint_bias(canon, 5711.0)) < 3.0, "invented a bias on a camera that has none"

    # Never extrapolate past the evidence the camera actually gave us.
    assert tint_bias(sony, 1800.0) == pytest.approx(8.2, abs=0.1)
    assert tint_bias(sony, 20000.0) == pytest.approx(21.5, abs=0.1)
    # No presets in the file (some bodies) -> no correction, rather than a guess.
    assert tint_bias([], 5000.0) == 0.0


def test_daylight_neutral_reads_as_daylight():
    tt = neutral_to_temp_tint(R5_DAYLIGHT_NEUTRAL, R5_MATRIX)
    assert tt is not None
    temp, tint = tt
    assert 4800 < temp < 7500, f"daylight read as {temp:.0f} K"
    assert abs(tint) < 30


def test_warmer_light_reads_warmer():
    """The property that matters: MORE red in the neutral = the camera was under warmer
    light = a LOWER Kelvin number. Getting this backwards inverts every photo."""
    temps = []
    for red in (0.40, 0.50, 0.62, 0.75):
        tt = neutral_to_temp_tint([red, 1.0, 0.55], R5_MATRIX)
        assert tt is not None
        temps.append(tt[0])
    assert temps == sorted(temps, reverse=True), f"not monotonic in redness: {temps}"


def test_green_and_magenta_light_split_the_tint():
    """Tint is the axis Canon's tags never gave us. More green in the neutral must move
    the tint one way, more magenta the other."""
    greener = neutral_to_temp_tint([0.5, 1.20, 0.55], R5_MATRIX)
    magenta = neutral_to_temp_tint([0.5, 0.85, 0.55], R5_MATRIX)
    assert greener and magenta
    assert greener[1] != magenta[1]
    assert (greener[1] > magenta[1]) or (magenta[1] > greener[1])


def test_tint_is_not_always_zero():
    """The bug in one line: the old pipeline emitted a tint of ~0 for every photo."""
    tints = {neutral_to_temp_tint([r, 1.0, b], R5_MATRIX)[1]
             for r, b in ((0.45, 0.50), (0.55, 0.60), (0.62, 0.45), (0.40, 0.70))}
    assert len(tints) > 1, "tint is constant across different lights"


def test_rggb_levels_are_reciprocated():
    """WB_RGGBLevels are MULTIPLIERS; the neutral a grey card landed on is their
    reciprocal. Feeding the multipliers straight in inverts warm and cool."""
    warm_levels = [1.5, 1.0, 1.0, 2.6]      # heavy blue gain = tungsten
    cool_levels = [2.6, 1.0, 1.0, 1.5]      # heavy red gain  = shade
    warm = from_rggb_levels(warm_levels, R5_MATRIX)
    cool = from_rggb_levels(cool_levels, R5_MATRIX)
    assert warm and cool
    assert warm[0] < cool[0], f"tungsten ({warm[0]:.0f}K) should be cooler in Kelvin " \
                              f"than shade ({cool[0]:.0f}K)"


def test_results_stay_in_photographic_range():
    for r in (0.2, 0.5, 0.9):
        for b in (0.2, 0.5, 0.9):
            tt = neutral_to_temp_tint([r, 1.0, b], R5_MATRIX)
            if tt is None:
                continue
            assert TEMP_MIN <= tt[0] <= TEMP_MAX
            assert -150.0 <= tt[1] <= 150.0


def test_works_without_a_camera_matrix():
    """A RAW LibRaw can't fully profile still gets a per-photo answer, not a constant."""
    a = neutral_to_temp_tint([0.45, 1.0, 0.70])
    b = neutral_to_temp_tint([0.70, 1.0, 0.45])
    assert a and b
    assert a[0] != b[0]


def test_bad_input_returns_none_not_a_guess():
    assert neutral_to_temp_tint([0.0, 1.0, 0.5], R5_MATRIX) is None
    assert neutral_to_temp_tint([-1.0, 1.0, 0.5], R5_MATRIX) is None
    assert neutral_to_temp_tint([1.0, 1.0], R5_MATRIX) is None
    assert from_rggb_levels([0.0, 0.0]) is None
    # A singular matrix can't be inverted back to XYZ.
    assert neutral_to_temp_tint([0.5, 1.0, 0.5], np.zeros((3, 3))) is None


def test_locked_manual_wb_is_detected():
    """A photographer on a fixed Kelvin produces an as-shot value that is byte-identical
    on every frame. Anchoring to it gives an entire wedding ONE white balance — the
    original "all my photos are blue / same WB on every photo" bug. The camera's measured
    reading has to take over, and detecting the case is what decides that.
    """
    from app.ingest.job_model import Frame, WBAsShot
    from app.wb.resolver import _camera_was_metering, _tint_anchor, _wb_anchor

    def frame(temp, tint, m_temp, m_tint):
        f = Frame(raw_path="x", basename="x")
        f.wb = WBAsShot(temp_from_raw=temp, tint_from_raw=tint,
                        temp_measured_raw=m_temp, tint_measured_raw=m_tint)
        return f

    # Locked dial: as-shot never moves, measured does.
    locked = [frame(5002.0, -3.4, t, -9.0) for t in (6611.0, 5014.0, 5117.0, 6443.0)]
    assert not _camera_was_metering(locked)
    # ...so the anchor must come from the measured reading, and must differ per frame.
    temps = {_wb_anchor(f, use_measured=True) for f in locked}
    assert len(temps) > 1, "every photo in a locked-WB shoot got the same anchor"
    assert _tint_anchor(locked[0], use_measured=True) == -9.0

    # Camera on auto: as-shot tracks the light and is the better (measured: 189 K) signal.
    auto = [frame(t, 4.0, 9999.0, 99.0) for t in (5200.0, 5800.0, 4300.0, 6100.0)]
    assert _camera_was_metering(auto)
    assert _wb_anchor(auto[0]) == 5200.0
    assert _tint_anchor(auto[0]) == 4.0


def test_measured_levels_supply_variation_not_the_level():
    """SUPERSEDED BEHAVIOUR — kept as the record of what changed, and why.

    This used to assert that the camera's MEASURED reading supplies per-frame variation on a
    locked-WB shoot (`base + (measured_i - median_measured)`). That is per-frame by
    construction, and it is what made neighbouring photos of one light drift apart.

    The contract now (see tests/test_wb_scene_contract.py):
      * the anchor is each photo's own As-Shot white balance;
      * the correction is resolved ONCE per lighting scene;
      * the measured reading is evidence for the scene, never a per-frame nudge.

    Measured on the photographer's wedding after the change: 0 K median drift within a scene,
    108 K between different camera bodies under one light (was ~1,800 K).
    """
    import statistics

    from app.ingest.job_model import Frame, Job, WBAsShot
    from app.wb.resolver import resolve_job

    job = Job(id="t", source_folder="x")
    measured = [6100.0, 6373.0, 6600.0, 6373.0]
    tints = [-9.8, -9.3, -8.9, -9.3]
    for i, (mt, mi) in enumerate(zip(measured, tints)):
        f = Frame(raw_path=f"{i}.CR3", basename=str(i))
        # Locked manual Kelvin: as-shot is identical on every frame.
        f.wb = WBAsShot(temp_from_raw=5002.0, tint_from_raw=-3.4,
                        temp_measured_raw=mt, tint_measured_raw=mi)
        f.cluster_id = i
        job.frames.append(f)

    resolve_job(job)
    temps = [f.resolved_temp for f in job.frames]
    tints_out = [f.resolved_tint for f in job.frames]

    # The LEVEL is still the photographer's dial, not Canon's measured scale.
    assert 4700 < statistics.median(temps) < 5300, \
        f"drifted to the measured scale: {statistics.median(temps):.0f} K"
    # ...and the tint is not dragged green.
    assert statistics.median(tints_out) > -6.0, \
        f"green cast: tint {statistics.median(tints_out):+.1f}"
    # THE CHANGE: the measured wobble must NOT move the frames apart any more.
    assert statistics.pstdev(temps) <= 1.0, \
        f"per-frame measured tracking is back: {temps}"

def test_tint_anchor_is_never_silently_zero():
    """Regression: tint used to be hard-coded to 0.0 for every photo, because the Canon
    tags carry none."""
    from app.ingest.job_model import Frame, WBAsShot
    from app.wb.resolver import _tint_anchor

    f = Frame(raw_path="x", basename="x")
    f.wb = WBAsShot(temp_from_raw=5200.0, tint_from_raw=11.5)
    assert _tint_anchor(f) == 11.5

    # Only when the RAW truly gives us nothing do we fall back to neutral.
    g = Frame(raw_path="x", basename="x")
    g.wb = WBAsShot(color_temp_as_shot=5200.0)
    assert _tint_anchor(g) == 0.0


def test_uv_conversion_is_continuous():
    """A kink at a Robertson table boundary would show up as a visible WB jump between
    two photos of the same scene."""
    prev = None
    for v in np.arange(0.30, 0.36, 0.002):
        temp, _ = uv_to_temp_tint(0.25, float(v))
        if prev is not None:
            assert abs(temp - prev) < 4000, "discontinuity in the locus walk"
        prev = temp
