"""AI Highlight Recovery.

The tests that matter here are the REFUSALS. Pulling exposure off a bride's face makes her
grey; off her dress kills the lace; off a catchlight kills her eyes. In wedding work the
brightest thing in the frame is very often the thing you must never touch.
"""
from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.highlights import HighlightRecovery, Settings, recover, recover_batch
from app.highlights.analyze import analyze
from app.highlights.lrmask import _LOCAL_FIELDS, build_correction
from app.highlights.strength import (DRESS, EXPOSURE_MEDIUM, EXPOSURE_SMALL,
                                     EXPOSURE_STRONG, SKIN, strength_for)

H, W = 600, 900


def _scene(bright_val=255, bright_box=(0.0, 0.0, 0.45, 0.5), base=90):
    """A photo with a blown rectangle in it."""
    img = np.full((H, W, 3), base, np.uint8)
    l, t, r, b = bright_box
    img[int(t * H):int(b * H), int(l * W):int(r * W)] = bright_val
    return img


# --------------------------------------------------------------------------- #
# The strength ladder — this is the specified contract
# --------------------------------------------------------------------------- #
def test_exposure_steps_are_exactly_the_spec():
    assert strength_for(0.10).exposure == EXPOSURE_SMALL == -0.20
    assert strength_for(0.50).exposure == EXPOSURE_MEDIUM == -0.50
    assert strength_for(0.90).exposure == EXPOSURE_STRONG == -1.00


def test_highlights_and_whites_stay_in_range():
    for s in np.linspace(0, 1, 21):
        st = strength_for(float(s))
        assert -100.0 <= st.highlights <= -30.0
        assert -80.0 <= st.whites <= -10.0


def test_strength_is_monotonic_in_severity():
    """A worse blowout must never be pulled down LESS than a milder one."""
    prev = None
    for s in np.linspace(0, 1, 15):
        st = strength_for(float(s))
        if prev:
            assert st.highlights <= prev.highlights + 1e-6
            assert st.whites <= prev.whites + 1e-6
            assert st.exposure <= prev.exposure + 1e-6
        prev = st


def test_highlights_and_whites_ramp_continuously():
    """Exposure steps, but Highlights/Whites must NOT — otherwise two photos either side of
    a step boundary come out visibly different."""
    a = strength_for(0.449)
    b = strength_for(0.451)
    assert a.exposure != b.exposure          # the step is real
    assert abs(a.highlights - b.highlights) < 1.0   # ...but the rest is smooth
    assert abs(a.whites - b.whites) < 1.0


# --------------------------------------------------------------------------- #
# Only three sliders may move
# --------------------------------------------------------------------------- #
def _corr(severity=0.8, label="window", blown_share=1.0, has_people=True):
    an = analyze(_scene())
    assert an.regions
    r = an.regions[0]
    r.label = label
    r.mask_blown_share = blown_share
    return build_correction(r, strength_for(severity), an.shape, has_people=has_people)


def test_only_exposure_highlights_and_whites_are_touched():
    corr = _corr()
    assert corr is not None

    allowed = {"LocalExposure2012", "LocalHighlights2012", "LocalWhites2012",
               "LocalCurveRefineSaturation"}
    for field in _LOCAL_FIELDS:
        if field in allowed:
            continue
        assert corr[field] == 0, f"{field} was modified — only Basic-panel amounts allowed"

    assert corr["LocalExposure2012"] == pytest.approx(-1.0)
    # Lightroom stores Local highlights/whites as -1..1, not -100..100.
    assert -1.0 <= corr["LocalHighlights2012"] < 0
    assert -1.0 <= corr["LocalWhites2012"] < 0


def test_people_are_subtracted_from_every_mask():
    corr = _corr()
    subtracted = [m for m in corr["CorrectionMasks"] if m.get("MaskBlendMode") == 1]
    assert subtracted, "the subject was not subtracted — recovery could land on a face"
    assert subtracted[0]["MaskValue"] == 0
    assert subtracted[0]["What"] == "Mask/Image"


def test_no_brush_dabs_are_ever_emitted():
    """The bug that put a POLKA-DOT PATTERN into a real photo.

    Painting a region as a grid of brush dabs normalised the centres by x/W and y/H —
    different scales on a non-square image — while the radius is a single scalar. The dabs
    could not line up, never merged, and each one darkened its own circle.

    Only masks Lightroom draws for itself are allowed now. They cannot produce a dot
    pattern, and we cannot render Lightroom's brush from here to prove any dab arithmetic
    actually works.
    """
    corr = _corr()
    for m in corr["CorrectionMasks"]:
        assert "Dabs" not in m, "brush dabs are back — this is what dotted the photo"
        assert m["What"] == "Mask/Image", f"non-AI mask emitted: {m['What']}"


def test_exposure_is_scaled_down_when_the_mask_is_mostly_not_blown():
    """Exposure is NOT tone-selective: inside a mask it darkens the blown window AND the
    dim wall next to it. The mask Lightroom gives us is the whole background, which is far
    bigger than the blown part — so the full -1.00 EV there crushes a photo that only had a
    hot window. Highlights and Whites, which only bite on bright pixels, carry it instead.
    """
    mostly_blown = _corr(blown_share=0.95)
    mostly_dim = _corr(blown_share=0.30)

    assert mostly_blown["LocalExposure2012"] < -0.8, "a truly blown background wasn't pulled"
    assert -0.15 < mostly_dim["LocalExposure2012"] <= 0.0, \
        "a mostly-dim background got a heavy exposure pull — this darkens the room"

    # ...but the tone-selective sliders stay at full strength in BOTH cases.
    assert mostly_dim["LocalHighlights2012"] == mostly_blown["LocalHighlights2012"]
    assert mostly_dim["LocalWhites2012"] == mostly_blown["LocalWhites2012"]


def test_nothing_is_emitted_when_no_mask_can_isolate_the_region():
    """No people and no sky: Lightroom has no semantic class for a bright wall, and we will
    NOT paint one ourselves. Leaving the photo alone is the right answer."""
    assert _corr(label="window", has_people=False) is None


def test_regions_sharing_a_mask_are_merged_not_stacked():
    """Two blown window panes both resolve to the SAME background mask. One correction each
    would STACK them — two -1 EV corrections on one mask is -2 EV."""
    img = np.full((H, W, 3), 70, np.uint8)
    img[40:200, 60:260] = 255
    img[40:200, 400:600] = 255            # a second, separate blown pane
    img[40:200, 700:860] = 255            # and a third

    r = recover(img, Settings(protect_faces=False, protect_dress=False))
    masks = [m["MaskName"] for c in r.corrections for m in c["CorrectionMasks"]]
    assert masks.count("Background 1") <= 1, "background corrections stacked"


# --------------------------------------------------------------------------- #
# Refusals — the whole point
# --------------------------------------------------------------------------- #
def test_protection_is_subtracted_before_regions_are_found(monkeypatch):
    """The bug this guards, and it is the one that would have shipped: a blown window
    directly behind a groom in a white kurta is ONE connected bright blob.

    Judge that blob by its AVERAGE protection and it comes out ~50% — under any veto — so
    -1 EV lands on the groom's chest. The protection has to be cut out BEFORE regions
    exist, so the blob becomes 'a window' and 'a kurta', separately.
    """
    img = _scene(bright_box=(0.0, 0.0, 0.9, 0.6))    # one big bright blob

    # The right half of that blob is a person.
    person = np.zeros((H, W), np.float32)
    person[:, int(0.45 * W):] = 1.0

    an_unprotected = analyze(img)
    an_protected = analyze(img, protection=person)

    big_before = max(r.area_frac for r in an_unprotected.regions)
    big_after = max(r.area_frac for r in an_protected.regions)
    assert big_after < big_before * 0.75, "the person was not cut out of the blown region"

    # Nothing we act on may overlap the person.
    for r in an_protected.regions:
        assert float(person[r.mask].mean()) < 0.25


def test_a_bright_dress_is_never_recovered(monkeypatch):
    """A wedding dress is genuinely near-white, large and flat. Every luminance rule on
    earth says 'blown'. Only knowing where the PERSON is can save it."""
    from app.highlights import protect as protect_mod

    img = _scene(bright_val=252, bright_box=(0.2, 0.2, 0.8, 1.0))
    dress = np.zeros((H, W), np.float32)
    dress[int(0.2 * H):, int(0.2 * W):int(0.8 * W)] = 1.0

    monkeypatch.setattr(protect_mod, "build", lambda *a, **k: protect_mod.Protection(
        mask=dress, sources=["portrait_matte"], person_frac=0.4))

    r = recover(img, Settings())
    assert not r.applied, f"recovered the dress: {r.reason}"
    assert r.protected_blown_frac > 0.1
    assert "subject" in r.reason.lower()


def test_specular_glints_are_left_alone():
    """Sequins, rings and catchlights are SUPPOSED to be pure white. Recovering them turns
    jewellery grey and eyes dead."""
    img = np.full((H, W, 3), 60, np.uint8)
    rng = np.random.default_rng(3)
    for _ in range(60):                       # scatter tiny blown specks
        y, x = rng.integers(10, H - 10), rng.integers(10, W - 10)
        img[y:y + 3, x:x + 3] = 255

    an = analyze(img)
    assert not an.regions, "a field of specular glints was treated as a blown region"


def test_a_correctly_exposed_photo_is_left_alone():
    img = np.full((H, W, 3), 120, np.uint8)
    r = recover(img, Settings(protect_faces=False, protect_dress=False))
    assert not r.applied
    assert not r.corrections


def test_saturated_colour_is_not_mistaken_for_a_blowout():
    """A bright, saturated red uplighter or a red lehenga is a COLOUR, not a clipped
    highlight."""
    img = np.full((H, W, 3), 60, np.uint8)
    img[0:int(0.5 * H), 0:int(0.5 * W)] = (40, 40, 240)     # vivid red (BGR)
    an = analyze(img)
    assert not an.regions, "a saturated colour was read as a blown highlight"


# --------------------------------------------------------------------------- #
# Plumbing
# --------------------------------------------------------------------------- #
def test_disabled_does_nothing():
    r = recover(_scene(), Settings(enabled=False))
    assert not r.applied and not r.corrections


def test_unreadable_file_does_not_raise():
    r = recover("/definitely/not/a/file.jpg")
    assert not r.applied
    assert r.reason


def test_batch_preserves_order(tmp_path):
    paths = []
    for i, box in enumerate([(0, 0, 0.5, 0.5), None, (0.1, 0.1, 0.6, 0.6)]):
        img = _scene(bright_box=box) if box else np.full((H, W, 3), 110, np.uint8)
        p = tmp_path / f"{i}.jpg"
        cv2.imwrite(str(p), img)
        paths.append(str(p))

    s = Settings(protect_faces=False, protect_dress=False)
    out = recover_batch(paths, s, workers=2)
    assert len(out) == 3
    assert out[0].applied and out[2].applied
    assert not out[1].applied            # the flat one


def test_result_serialises():
    d = recover(_scene(), Settings(protect_faces=False, protect_dress=False)).as_dict()
    for k in ("applied", "blown_frac", "protected_blown_frac", "reason", "regions"):
        assert k in d


def test_correction_count_is_capped():
    """A busy reception can have a dozen hot spots; we don't stack a dozen corrections."""
    img = np.full((H, W, 3), 70, np.uint8)
    for i in range(8):
        x = 40 + i * 100
        img[40:180, x:x + 80] = 255
    r = recover(img, Settings(protect_faces=False, protect_dress=False, max_corrections=3))
    assert len(r.corrections) <= 3
