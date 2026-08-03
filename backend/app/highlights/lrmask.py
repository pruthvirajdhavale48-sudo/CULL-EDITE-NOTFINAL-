"""Turn a detected highlight region into a Lightroom local adjustment.

The single most important fact about this feature, and the one that decides its whole
architecture:

    **A Lightroom catalog cannot store a raster mask.**

Every mask in a .lrcat is PARAMETRIC — verified across 41 of the photographer's own
catalogs and ~50,000 masks, the only kinds that exist are:

    Mask/Image             an AI mask (subject / sky / person-part). Lightroom stores a
                           TYPE, not pixels, and recomputes the cut-out itself at full
                           resolution when the catalog opens.
    Mask/Paint             brush dabs (centre + radius + flow).
    Mask/CircularGradient  radial.  Mask/Gradient  linear.
    Mask/Aggregate         a container that combines the above.

There is nowhere to put a per-pixel array. So a SAM 2.1 boundary — however precise —
cannot be written into a catalog. It would have to be approximated as thousands of brush
dabs, which is enormous, slow, and produces exactly the stair-stepped edges and halos this
feature is supposed to avoid.

The good news is that this constraint points at a BETTER answer. Lightroom already
segments sky, subject and person-parts natively, on the photographer's machine, at full
resolution, with edges Adobe tuned for exactly this. So:

    our job    decide WHERE the blown region is, WHAT it is, and HOW HARD to pull it —
               using the luminance/clipping/contrast/saturation analysis and the face and
               person models, all on a fast preview.
    LrC's job  draw the actual boundary.

That division is why the result has no halos: we never rasterise an edge at all.

Masks are emitted as an ADD (the blown thing) with the people SUBTRACTED — the same
`MaskBlendMode = 1, MaskValue = 0` pattern Lightroom itself writes.
"""
from __future__ import annotations

import uuid
from typing import List, Optional

from .strength import BACKGROUND, DRESS, OTHER, SKIN, SKY, WINDOW, Strength

# Every Local* slider Lightroom knows. The spec is explicit: ONLY Exposure, Highlights
# and Whites may move, so every other one is pinned to 0 rather than left absent.
_LOCAL_FIELDS = (
    "LocalBlacks2012", "LocalBrightness", "LocalClarity", "LocalClarity2012",
    "LocalContrast", "LocalContrast2012", "LocalDefringe", "LocalDehaze",
    "LocalExposure", "LocalExposure2012", "LocalGrain", "LocalHighlights2012",
    "LocalHue", "LocalLuminanceNoise", "LocalMoire", "LocalSaturation",
    "LocalShadows2012", "LocalSharpness", "LocalTemperature", "LocalTexture",
    "LocalTint", "LocalToningHue", "LocalToningSaturation", "LocalWhites2012",
)

# Lightroom's AI mask subtypes, read off the photographer's catalogs.
SUBTYPE_SUBJECT = 1
SUBTYPE_SKY = 2
SUBTYPE_PERSON = 3
SUBTYPE_BACKGROUND = 0
BACKGROUND_SUBCATEGORY = 22   # MaskSubCategoryID for "Background 1"
PERSON_FACE_SKIN = 2

BLEND_ADD = 0
BLEND_SUBTRACT = 1


def _ids() -> dict:
    return {"MaskID": str(uuid.uuid4()).upper(),
            "MaskSyncID": uuid.uuid4().hex.upper()}


def _ai_mask(name: str, subtype: int, subcategory: Optional[int] = None,
             subtract: bool = False, ref=(0.5, 0.5)) -> dict:
    """An AI mask Lightroom recomputes for itself.

    We hand it a type and a reference point; it produces the boundary. `ModelVersion` and
    the digests are deliberately omitted — Lightroom fills them in when it builds the
    mask, and inventing them is how you get a mask that silently never renders.
    """
    m = {
        "MaskActive": True,
        "MaskBlendMode": BLEND_SUBTRACT if subtract else BLEND_ADD,
        "MaskInverted": False,
        "MaskName": name,
        "MaskSubType": subtype,
        "MaskValue": 0 if subtract else 1,
        "MaskVersion": 1,
        "ReferencePoint": f"{ref[0]:.6f} {ref[1]:.6f}",
        "What": "Mask/Image",
        **_ids(),
    }
    if subcategory is not None:
        m["MaskSubCategoryID"] = subcategory
    return m


# Brush dabs are GONE, and it is worth saying why so nobody brings them back.
#
# Painting a region as a grid of dabs put a visible polka-dot pattern into a real photo:
# the dab centres were normalised x/W and y/H — different scales on a non-square image —
# while the radius is a single scalar, so the dabs could not line up and never merged into
# one region. Each one darkened its own circle.
#
# It is fixable arithmetic, but it is not worth fixing: we cannot render Lightroom's brush
# from here to prove any change actually works, and a wrong guess damages the
# photographer's photos. Lightroom's own AI masks have boundaries Adobe drew, cost us
# nothing, and cannot produce a dot pattern. Use those.


def build_correction(region, strength: Strength, shape, protect_people: bool = True,
                     has_people: bool = False) -> Optional[dict]:
    """One Lightroom local correction for one blown region, or None if we can't do it safely.

    The mask is always one Lightroom drew for itself — Background or Sky. That is a
    coarser target than the blown region we measured, which forces the important decision
    below.
    """
    if region.label in (SKIN, DRESS):
        return None                      # the subject — never recovered

    cx, cy = region.centroid
    masks: List[dict] = []

    if has_people:
        # Everything behind the people: the window, the wall, the blown doorway — AND the
        # sky, which is part of the background too. Preferring Background whenever there is
        # a person also sidesteps a misclassification we cannot avoid from a preview: a tall
        # curtained window behind a groom is high in the frame, large and desaturated, and
        # reads as "sky" every time. Ask Lightroom for a sky indoors and it finds none, the
        # mask comes back empty, and the recovery silently does nothing.
        #
        # Lightroom excludes the subject from this mask itself, so the groom is safe by
        # construction.
        masks.append(_ai_mask("Background 1", SUBTYPE_BACKGROUND,
                              subcategory=BACKGROUND_SUBCATEGORY, ref=(cx, cy)))
    elif region.label == SKY:
        masks.append(_ai_mask("Sky 1", SUBTYPE_SKY, ref=(cx, cy)))
    else:
        # Nobody in frame and no sky: Lightroom has no semantic class that isolates this
        # region, and we will NOT paint one ourselves. Leaving the photo alone is the right
        # answer — see the note above about brush dabs.
        return None

    if protect_people and has_people:
        masks.append(_ai_mask("Subject 1", SUBTYPE_SUBJECT, subtract=True, ref=(cx, cy)))

    locals_ = {k: 0 for k in _LOCAL_FIELDS}
    locals_["LocalCurveRefineSaturation"] = 100

    # Highlights and Whites are TONE-selective: inside the mask they act on the bright
    # pixels and leave the midtones and shadows where they are. They can be applied at full
    # strength over a whole background without touching the dark wall behind the groom.
    locals_["LocalHighlights2012"] = round(strength.highlights / 100.0, 6)
    locals_["LocalWhites2012"] = round(strength.whites / 100.0, 6)

    # Exposure is NOT tone-selective. It darkens every pixel in the mask equally — the
    # blown window AND the dim curtain beside it AND the shadowed wall. The mask Lightroom
    # gives us is the whole background, which is far larger than the blown part of it, so
    # applying the full -1.00 EV there is how you crush a photo that only had a hot window.
    #
    # So it is scaled by how much of that background is ACTUALLY blown — and SQUARED,
    # deliberately. Scaling linearly still put -0.42 EV across a background that was 58%
    # dim wall. Squaring keeps the full pull for a background that really is one big blown
    # window (share 0.9 -> -0.81 EV) while collapsing it to almost nothing when the hot
    # patch is a minority of the mask (share 0.4 -> -0.16 EV). In that case Highlights and
    # Whites carry the recovery on their own, which is exactly what they are for.
    blown_share = float(getattr(region, "mask_blown_share", 1.0) or 1.0)
    blown_share = max(0.0, min(1.0, blown_share))
    locals_["LocalExposure2012"] = round(strength.exposure * blown_share ** 2, 6)

    correction = {
        "CorrectionActive": True,
        "CorrectionAmount": 1,
        "CorrectionID": str(uuid.uuid4()).upper(),
        "CorrectionMasks": masks,
        "CorrectionName": f"Highlight Recovery ({strength.tier})",
        "CorrectionReferenceX": round(cx, 6),
        "CorrectionReferenceY": round(cy, 6),
        "CorrectionSyncID": uuid.uuid4().hex.upper(),
        "What": "Correction",
    }
    correction.update(locals_)
    return correction
