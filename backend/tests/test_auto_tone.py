"""Content-aware auto-tone: every photo must get its OWN numbers.

The failure these guard against: the style model returns a confident 0.00 for
highlights, shadows and whites on every photo (it never learned them), so every photo
came out identically toned — and with a preset selected, that 0.00 overwrote the
preset's Tone panel outright.
"""
from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.delivery.catalog_write import _layer_tone
from app.tone import TONE_KEYS, auto_tone

W, H = 640, 480


def _write(tmp_path, name, img):
    p = tmp_path / name
    cv2.imwrite(str(p), img)
    return str(p)


def _blown(tmp_path):
    """A third of the frame is pure white — a blown window/sky."""
    img = np.full((H, W, 3), 110, np.uint8)
    img[:, : W // 3] = 255
    return _write(tmp_path, "blown.jpg", img)


def _crushed(tmp_path):
    """A third of the frame is pure black — crushed shadows."""
    img = np.full((H, W, 3), 140, np.uint8)
    img[:, : W // 3] = 0
    return _write(tmp_path, "crushed.jpg", img)


def _flat(tmp_path):
    """Low contrast, no true white, no true black — a hazy, grey frame."""
    rng = np.random.default_rng(4)
    img = rng.integers(100, 150, (H, W, 3), dtype=np.uint8)
    return _write(tmp_path, "flat.jpg", img)


def _well_exposed(tmp_path):
    """A full, healthy tonal range: reaches white and black without clipping."""
    ramp = np.linspace(6, 246, W, dtype=np.float32)
    img = np.repeat(ramp[None, :], H, axis=0)
    img = np.stack([img] * 3, axis=-1).astype(np.uint8)
    return _write(tmp_path, "good.jpg", img)


def test_blown_highlights_are_recovered(tmp_path):
    t = auto_tone(_blown(tmp_path))
    assert t["highlights"] < -20, "did not pull back a badly blown frame"


def test_crushed_shadows_are_lifted(tmp_path):
    t = auto_tone(_crushed(tmp_path))
    assert t["shadows"] > 20, "did not lift crushed shadows"


def test_a_merely_dark_photo_gets_its_shadows_lifted(tmp_path):
    """The gap that left dark photos untouched.

    A dim reception frame has nothing CRUSHED at 0 and nothing BLOWN at 255, so a rule that
    only looks at clipping finds nothing wrong and leaves Shadows at zero — while the photo
    is plainly too dark. Judging where the shadow BODY sits (p20) is what fixes it.

    The fixture is a real dim frame — a dark room with a lit subject — so it HAS a shadow
    region to lift, as opposed to the uniformly dark rectangle below.
    """
    rng = np.random.default_rng(9)
    img = rng.normal(26, 7, (H, W))                 # dark room, nothing clipped
    img[120:300, 140:260] = rng.normal(120, 22, (180, 120))   # the lit subject
    img = np.dstack([np.clip(img, 0, 255)] * 3).astype(np.uint8)
    assert (img <= 5).mean() < 0.01, "the fixture is meant to have NO crushed pixels"

    t = auto_tone(_write(tmp_path, "dark.jpg", img))
    assert t["shadows"] > 10, "a dark photo got no shadow lift"


def test_a_uniformly_dark_frame_is_left_to_exposure(tmp_path):
    """The counterpart, and the reason TARGET_SHADOW is the corpus median (52) and not 62.

    A frame that is uniformly dark has no shadow REGION distinct from its midtones — the
    whole photo is underexposed. Lifting Shadows there is using the wrong slider to fix
    exposure, and the old target did it to every photo in the shoot (real median p20 is
    52, so a target of 62 meant a blanket lift even on well-lit frames).
    """
    rng = np.random.default_rng(9)
    img = rng.integers(18, 70, (H, W, 3), dtype=np.uint8)     # flat, dark, nothing clipped
    t = auto_tone(_write(tmp_path, "flat_dark.jpg", img))
    assert t["shadows"] < 6, "a uniformly dark frame is an exposure problem, not a shadows one"


def test_a_hot_photo_gets_its_highlights_pulled_without_clipping(tmp_path):
    """The mirror image: bright but not actually blown."""
    rng = np.random.default_rng(9)
    img = rng.integers(215, 245, (H, W, 3), dtype=np.uint8)   # hot, but nothing clipped
    assert (img >= 250).mean() == 0

    t = auto_tone(_write(tmp_path, "hot.jpg", img))
    assert t["highlights"] < -10, "a hot photo got no highlight recovery"


def test_flat_photo_gets_contrast_and_endpoints(tmp_path):
    t = auto_tone(_flat(tmp_path))
    assert t["contrast"] > 5, "a flat, hazy frame should gain contrast"
    assert t["whites"] > 5, "a frame that never reaches white should have whites raised"
    assert t["blacks"] < 0, "a frame that never reaches black should have blacks deepened"


def test_well_exposed_photo_is_left_alone(tmp_path):
    """The whole design rests on this: a healthy photo gets ~0, so the corrections can
    be laid on top of ANY base (a preset, the model's style, nothing) without disturbing
    a frame that didn't need help."""
    t = auto_tone(_well_exposed(tmp_path))
    for k in TONE_KEYS:
        assert abs(t[k]) < 12, f"{k} moved {t[k]:+.1f} on an already well-toned photo"


def test_different_photos_get_different_tone(tmp_path):
    """The actual bug: every photo came out with identical tone."""
    tones = [auto_tone(f(tmp_path)) for f in (_blown, _crushed, _flat, _well_exposed)]
    for k in ("highlights", "shadows", "whites"):
        vals = [t[k] for t in tones]
        assert len(set(vals)) > 1, f"{k} is the same on every photo — nothing adapted"


def test_unreadable_photo_is_neutral():
    """A file we can't read must not invent tone."""
    t = auto_tone("/no/such/file.jpg")
    assert all(t[k] == 0.0 for k in TONE_KEYS)
    assert all(auto_tone(None)[k] == 0.0 for k in TONE_KEYS)


def test_corrections_are_bounded(tmp_path):
    """This refines; it does not rescue. A frame needing 90 points of lift has an
    exposure problem, and exposure is handled upstream."""
    for f in (_blown, _crushed, _flat):
        t = auto_tone(f(tmp_path))
        for k in TONE_KEYS:
            assert abs(t[k]) <= 45.0


def test_contrast_reads_the_midtones_not_the_endpoints(tmp_path):
    """The double-count bug: Contrast used to be a pure restatement of the full spread
    (p95-p5) — the exact range Whites and Blacks already own — so one flat photo was
    corrected three times over and came out harsh.

    Two frames with the SAME midtone slope but very different endpoints must get
    (near) the same contrast: the endpoints are not contrast's business.
    """
    rng = np.random.default_rng(3)
    mid = rng.normal(128, 34, (H, W))                  # identical midtone structure
    narrow = np.dstack([np.clip(mid, 0, 255)] * 3).astype(np.uint8)
    wide = mid.copy()
    wide[0, :40] = 255                                 # a few specular pixels -> p99 jumps
    wide[1, :40] = 0                                   # ...and a few crushed -> p1 drops
    wide = np.dstack([np.clip(wide, 0, 255)] * 3).astype(np.uint8)

    a = auto_tone(_write(tmp_path, "narrow.jpg", narrow))
    b = auto_tone(_write(tmp_path, "wide.jpg", wide))
    assert abs(a["contrast"] - b["contrast"]) < 3.0, \
        "contrast moved because of the ENDPOINTS — that's Whites/Blacks' job"


def test_a_worse_photo_always_gets_a_stronger_correction(tmp_path):
    """No two photos may collapse onto the same number.

    A hard clamp handed a blown-window backlit frame and a merely-bright frame the
    identical highlights -45, which is exactly 'it doesn't adjust per photo'. Soft
    saturation is strictly monotonic, so worse ALWAYS means stronger.
    """
    rng = np.random.default_rng(5)
    out = []
    for blown_frac in (0.10, 0.25, 0.45, 0.70):
        img = rng.normal(120, 25, (H, W))
        n = int(W * blown_frac)
        img[:, :n] = 255                                # progressively more blown
        img = np.dstack([np.clip(img, 0, 255)] * 3).astype(np.uint8)
        out.append(auto_tone(_write(tmp_path, f"b{blown_frac}.jpg", img))["highlights"])
    for prev, nxt in zip(out, out[1:]):
        assert nxt < prev, f"more blown got the same-or-weaker recovery: {out}"


# --- layering onto a preset ------------------------------------------------------
def test_preset_value_survives_when_the_photo_needs_nothing():
    """A correction of 0 must leave the photographer's preset exactly as they made it."""
    assert _layer_tone(-66.0, 0.0) == -66.0


def test_preset_already_pulling_hard_absorbs_part_of_the_correction():
    """A preset at -66 highlights will itself recover most of a blown sky. Adding the
    full -41 correction on top double-counts the same problem and pins the slider to
    -100 — that's how a subtle preset becomes a crushed one."""
    out = _layer_tone(-66.0, -41.0)
    assert out > -100.0, "the slider was pinned"
    assert out < -66.0, "the blown frame must still be pulled further than the preset"
    assert -66.0 + -41.0 < out, "the correction was double-counted"


def test_preset_pulling_the_other_way_spends_none_of_the_correction():
    """If the preset LIFTS highlights but the photo is blown, the photo still needs the
    full fix — the preset has done nothing toward it."""
    assert _layer_tone(20.0, -41.0) == pytest.approx(-21.0)


def test_layering_never_leaves_the_slider_range():
    for base in (-100.0, -66.0, 0.0, 40.0, 100.0):
        for corr in (-45.0, 0.0, 45.0):
            assert -100.0 <= _layer_tone(base, corr) <= 100.0
