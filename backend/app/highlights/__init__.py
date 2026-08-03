"""AI Highlight Recovery.

    from app.highlights import recover
    r = recover("photo.jpg")
    r.corrections      # Lightroom local adjustments, ready to write into the catalog
    r.reason           # why it did (or didn't) act

Pipeline:

    1. analyze    luminance map, per-channel RGB clipping, local contrast, saturation
                  -> a per-pixel severity map and a set of blown REGIONS
    2. protect    faces / eyes / teeth (BiSeNet CelebAMask-HQ face parsing), people and
                  dresses (MODNet matting), skin. Speculars are rejected in step 1.
    3. classify   sky / window / background / skin / dress
    4. strength   severity -> Exposure (-0.20 / -0.50 / -1.00), Highlights (-30..-100),
                  Whites (-10..-80). Nothing else moves.
    5. lrmask     emit a NATIVE Lightroom mask (its own Sky/Subject AI masks, or brush),
                  with the people subtracted.

Two things worth understanding before changing any of it.

**Why there is no SAM 2.1 / Florence-2 in the hot path.** A Lightroom catalog cannot store
a raster mask — every mask in a .lrcat is parametric (see lrmask.py). A per-pixel boundary
therefore has nowhere to go: it would have to be approximated as thousands of brush dabs,
which is huge, slow, and produces the exact stair-stepped edges and halos this feature
exists to avoid. Meanwhile Lightroom already segments sky, subject and person-parts
natively, at full resolution, with edges Adobe tuned. So we decide WHERE and HOW MUCH;
Lightroom draws the boundary. That is also why the output has no halo: we never rasterise
an edge at all. The heavy models plug in behind `refine()` if that ever changes.

**Why it refuses often.** Pulling exposure off skin makes it grey, off a dress kills the
lace, off a catchlight kills the eyes. In wedding work the brightest thing in frame is
frequently the thing you must not touch. Every gate here fails closed.
"""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

import numpy as np

from . import analyze as analyze_mod
from . import lrmask, protect, strength as strength_mod
from .analyze import Analysis, Region
from .strength import DRESS, SKIN, SKY, Strength, classify, strength_for

log = logging.getLogger("cullandedit.highlights")

__all__ = ["recover", "recover_batch", "HighlightRecovery", "RecoveredRegion",
           "Settings"]

# Longest edge the analysis runs at. Highlights are large, low-frequency things; a 1024px
# preview finds them exactly as well as a 6000px original and is ~30x cheaper.
WORK_PX = int(os.environ.get("CULLEDIT_HL_WORK_PX", "1024"))
# Below this severity a region is not worth a correction the photographer will never see.
MIN_SEVERITY = float(os.environ.get("CULLEDIT_HL_MIN_SEVERITY", "0.30"))
# Below this share of the frame, ditto.
MIN_AREA = float(os.environ.get("CULLEDIT_HL_MIN_AREA", "0.010"))
# Never stack more than this many corrections on one photo.
MAX_CORRECTIONS = 3


@dataclass
class Settings:
    enabled: bool = True
    protect_people: bool = True          # subtract Lightroom's subject mask
    protect_faces: bool = True           # BiSeNet face parsing
    protect_dress: bool = True           # MODNet matting (costs ~450 ms)
    min_severity: float = MIN_SEVERITY
    min_area: float = MIN_AREA
    max_corrections: int = MAX_CORRECTIONS
    work_px: int = WORK_PX
    debug: bool = False

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "Settings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k) and v is not None:
                setattr(s, k, v)
        return s


@dataclass
class RecoveredRegion:
    label: str
    severity: float
    area_frac: float
    protected_frac: float
    strength: Optional[Strength] = None
    applied: bool = False
    reason: str = ""


@dataclass
class HighlightRecovery:
    corrections: List[dict] = field(default_factory=list)
    regions: List[RecoveredRegion] = field(default_factory=list)
    blown_frac: float = 0.0
    protected_blown_frac: float = 0.0    # blown, but it's the subject — deliberately kept
    protection_sources: List[str] = field(default_factory=list)
    reason: str = ""
    debug_image: Optional[str] = None

    @property
    def applied(self) -> bool:
        return bool(self.corrections)

    def as_dict(self) -> dict:
        return {
            "applied": self.applied,
            "blown_frac": round(self.blown_frac, 4),
            "protected_blown_frac": round(self.protected_blown_frac, 4),
            "reason": self.reason,
            "protection": self.protection_sources,
            "regions": [
                {"label": r.label, "severity": round(r.severity, 3),
                 "area_frac": round(r.area_frac, 4),
                 "protected_frac": round(r.protected_frac, 3),
                 "applied": r.applied, "reason": r.reason,
                 "exposure": r.strength.exposure if r.strength else None,
                 "highlights": r.strength.highlights if r.strength else None,
                 "whites": r.strength.whites if r.strength else None,
                 "tier": r.strength.tier if r.strength else None}
                for r in self.regions
            ],
            "debug_image": self.debug_image,
        }


def _load(image, work_px: int) -> Optional[np.ndarray]:
    import cv2
    if isinstance(image, np.ndarray):
        bgr = image
    else:
        p = Path(image)
        if not p.exists():
            return None
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
    h, w = bgr.shape[:2]
    if max(h, w) > work_px:
        s = work_px / float(max(h, w))
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return bgr


def recover(image: Union[str, Path, np.ndarray],
            settings: Optional[Settings] = None,
            debug_path: Optional[Union[str, Path]] = None) -> HighlightRecovery:
    """Analyse one photo and produce its highlight-recovery corrections.

    Never raises: an unreadable frame comes back with no corrections and a reason, so one
    bad file cannot abort a 5,000-image gallery.
    """
    s = settings or Settings()
    out = HighlightRecovery()

    if not s.enabled:
        out.reason = "Highlight recovery is off"
        return out

    try:
        bgr = _load(image, s.work_px)
        if bgr is None:
            out.reason = "Could not read the image"
            return out

        # 1. what must never be touched — FIRST, so the people are cut out of the frame
        #    before anything looks for a blown region. A window behind a groom in a white
        #    kurta is one connected bright blob; find regions first and it comes out
        #    "half protected", passes any average-based veto, and -1 EV lands on his chest.
        if s.protect_faces or s.protect_dress:
            prot = protect.build(bgr, use_matte=s.protect_dress)
        else:
            prot = protect.Protection(mask=np.zeros(bgr.shape[:2], np.float32))
        out.protection_sources = prot.sources

        # 2. where is it blown, and how badly — of what's LEFT
        an = analyze_mod.analyze(bgr, protection=prot.mask)
        out.blown_frac = an.blown_frac
        out.protected_blown_frac = an.protected_blown_frac
        if not an.regions:
            out.reason = ("Nothing to recover — the bright areas are the subject"
                          if an.protected_blown_frac > 0.02 else
                          "Nothing blown — left alone")
            return out

        # 3/4/5. classify, decide strength, emit the mask
        keepers = []
        for region in an.regions:
            region.label = classify(region, prot.mask, an.shape)
            rr = RecoveredRegion(label=region.label, severity=region.severity,
                                 area_frac=region.area_frac,
                                 protected_frac=region.protected_frac)
            out.regions.append(rr)

            if region.label in (SKIN, DRESS):
                # Belt and braces: the protection subtraction above should already have
                # removed these, so reaching here means a bright area sits just outside
                # the matte (a blown shoulder, a veil edge). Still not ours.
                rr.reason = ("This is the subject (skin/dress) — recovering it would "
                             "flatten them")
                continue
            if region.severity < s.min_severity:
                rr.reason = f"Only mildly hot ({region.severity:.0%}) — left alone"
                continue
            if region.area_frac < s.min_area:
                rr.reason = "Too small to be worth a correction"
                continue
            keepers.append((region, rr))

        # --- one correction per MASK, never two -------------------------------
        # Several blown regions in the same photo (two window panes, a window and a
        # doorway) all resolve to the SAME Lightroom mask — the background. Emitting a
        # correction each would stack them, and two -1 EV corrections on one mask is -2 EV.
        # They are merged: the strength comes from the worst region, and the blown share
        # from all of them together.
        has_people = prot.person_frac > 0.02
        background_frac = float((prot.mask < 0.5).mean())

        groups: dict = {}
        for region, rr in keepers:
            key = "background" if has_people else (
                SKY if region.label == SKY else None)
            if key is None:
                rr.reason = "No Lightroom mask isolates this region — left alone"
                continue
            groups.setdefault(key, []).append((region, rr))

        for key, members in list(groups.items())[:s.max_corrections]:
            worst, worst_rr = max(members, key=lambda m: m[0].severity)
            st = strength_for(worst.severity)

            # How much of the mask Lightroom will actually build is genuinely blown.
            #
            # We measure the blown region precisely, but the mask we can hand Lightroom is
            # a whole Background or Sky — far bigger. Exposure applies FLATLY across all of
            # it, so this ratio is what stops a small hot window from dragging -1 EV across
            # the entire dim room behind the groom. Highlights and Whites are tone-selective
            # and do the real work.
            blown = sum(m[0].area_frac for m in members)
            denom = blown if key == SKY else max(background_frac, 1e-6)
            worst.mask_blown_share = min(1.0, blown / max(denom, 1e-6))

            corr = lrmask.build_correction(worst, st, an.shape,
                                           protect_people=s.protect_people,
                                           has_people=has_people)
            if corr is None:
                for _, rr in members:
                    rr.reason = "No Lightroom mask fits this region"
                continue

            eff_exp = corr["LocalExposure2012"]
            for _, rr in members:
                rr.strength = st
                rr.applied = True
                rr.reason = (f"{key}: Exposure {eff_exp:+.2f}, "
                             f"Highlights {st.highlights:+.0f}, Whites {st.whites:+.0f}")
            out.corrections.append(corr)

        if out.corrections:
            n = len(out.corrections)
            out.reason = (f"Recovered {n} region{'s' if n > 1 else ''} "
                          f"({', '.join(r.label for r in out.regions if r.applied)})")
        else:
            out.reason = out.regions[0].reason if out.regions else "Nothing to recover"

        if s.debug and debug_path:
            from . import debug as debug_mod
            out.debug_image = debug_mod.render(bgr, an, prot, out, Path(debug_path))

    except Exception as e:
        log.warning("highlight recovery failed on %s: %s", image, e)
        out.corrections = []
        out.reason = f"Analysis failed ({e}) — left alone"

    return out


def recover_batch(images: Sequence[Union[str, Path]],
                  settings: Optional[Settings] = None,
                  workers: Optional[int] = None,
                  progress_cb: Optional[Callable[[int, int, HighlightRecovery], None]] = None
                  ) -> List[HighlightRecovery]:
    """Run over a gallery in parallel. Results keep the input order."""
    s = settings or Settings()
    n = len(images)
    if n == 0:
        return []
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4) - 1))

    out: List[Optional[HighlightRecovery]] = [None] * n
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(recover, img, s): i for i, img in enumerate(images)}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                out[i] = fut.result()
            except Exception as e:
                r = HighlightRecovery()
                r.reason = f"Analysis failed ({e}) — left alone"
                out[i] = r
            done += 1
            if progress_cb:
                progress_cb(done, n, out[i])
    return [r or HighlightRecovery() for r in out]
