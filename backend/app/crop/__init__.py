"""Composition-aware crop engine.

    from app.crop import best_crop, CropSettings
    r = best_crop("photo.jpg", target_aspect=4/5, orientation=1)
    r.rect        # (l,t,r,b) normalised, or None -> keep the frame as shot (failsafe)
    r.angle       # horizon correction, degrees
    r.score       # 0..1 composition quality
    r.reason      # why it chose this / why it declined

This UPGRADES the old crop (a dead-centre aspect crop) into: detect the subject once →
generate many candidate crops → hard-reject any that cut a face/subject → score the rest on
wedding-aware composition → take the best, or NOTHING if the best isn't good enough. It
reuses the straighten face/horizon detectors and MODNet matte, and it stays inside the
existing crop plumbing: the caller still gets a normalised rect + angle to hand Lightroom.

Honest scope: RT-DETR / RTMPose / SAM2 / BiRefNet / CLIP from the spec are NOT wired (not
installed). Faces (YuNet+mesh), MODNet matte, gradient saliency, and the line-based horizon
are. Each heavy model plugs in behind one field of the SceneGraph without touching the
scorer. Sections implemented: multi-stage analysis (with available models), scene classes,
multi-candidate generation, weighted scoring + hard rejects, body/subject protection, safe
zone, thirds/headroom/balance, horizon, failsafe, quality score+reasons, gallery
consistency, cached single-pass detection. Not implemented: the full 300-candidate sweep by
default (raise pos/zoom steps), explicit distraction-object classes (approximated by
edge-saliency), golden-ratio/diagonal variants (thirds + balance cover the common cases).
"""
from __future__ import annotations

import logging
import os
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import analyze as analyze_mod
from . import candidates as cand_mod
from . import score as score_mod
from .analyze import SceneGraph
from .score import Scored
from .settings import CropSettings

log = logging.getLogger("cullandedit.crop")

__all__ = ["best_crop", "best_crop_batch", "CropSettings", "CropResult"]


@dataclass
class CropResult:
    rect: Optional[Tuple[float, float, float, float]]   # None = failsafe, keep as shot
    angle: float = 0.0
    score: float = 0.0                                  # 0..1
    scene: str = "default"
    reason: str = ""
    rejected: List[str] = field(default_factory=list)   # sample reject reasons (spec #14)
    terms: Dict[str, float] = field(default_factory=dict)
    zoom: float = 1.0                                    # crop area 0..1, for consistency

    @property
    def applied(self) -> bool:
        return self.rect is not None

    def as_dict(self) -> dict:
        d = {"score": round(self.score * 100, 1), "scene": self.scene,
             "reason": self.reason, "rejected": self.rejected[:5],
             "terms": {k: round(v, 3) for k, v in self.terms.items()}}
        if self.rect is not None:
            l, t, r, b = self.rect
            d["crop"] = {"top": round(t, 6), "left": round(l, 6),
                         "bottom": round(b, 6), "right": round(r, 6),
                         "angle": round(self.angle, 3)}
        return d


_IS_STRAIGHTEN = False


def _with_learned_style(s):
    """Apply the photographer's learned crop/straighten habit, when one exists.

    Only reached when the caller passed NO explicit settings — an explicit object is the
    user's own choice and must never be silently overridden. A missing or too-small
    learned style is a no-op, so the engine keeps its defaults.
    """
    try:
        from ..training.crop_style import apply_to_settings
        apply_to_settings(straighten_settings=s if _IS_STRAIGHTEN else None,
                          crop_settings=None if _IS_STRAIGHTEN else s)
    except Exception:                                # noqa: BLE001 — never break a run
        pass
    return s


def _load(image, work_px):
    import cv2
    if isinstance(image, np.ndarray):
        return image
    p = Path(image)
    if not p.exists():
        return None
    return cv2.imread(str(p), cv2.IMREAD_COLOR)


def _subject_center(g: SceneGraph) -> Tuple[float, float]:
    """Where to centre the candidate sweep: the biggest face if any, else the subject
    bbox centre, else frame centre."""
    if g.faces:
        big = max(g.faces, key=lambda f: f.area_frac)
        x, y, w, h = big.box
        return ((x + w / 2) / g.w, (y + h / 2) / g.h)
    sb = g.subject_bbox()
    if sb:
        return ((sb[0] + sb[2]) / 2, (sb[1] + sb[3]) / 2)
    return (0.5, 0.5)


def best_crop(image: Union[str, Path, np.ndarray],
              target_aspect: float,
              orientation: int = 1,
              settings: Optional[CropSettings] = None,
              graph: Optional[SceneGraph] = None) -> CropResult:
    """Pick the best crop for one photo, or decline (failsafe). Never raises."""
    s = settings if settings is not None else _with_learned_style(CropSettings())
    out = CropResult(rect=None)
    if not s.enabled:
        out.reason = "AI cropping is off"
        return out
    try:
        import cv2  # noqa: F401
        bgr = _load(image, s.work_px)
        if bgr is None:
            out.reason = "could not read the image"
            return out

        g = graph or analyze_mod.analyze(bgr, work_px=s.work_px, use_matte=s.use_matte)
        out.scene = g.scene
        out.angle = g.horizon_angle

        # Target aspect is given in DISPLAY orientation; the analysis frame is upright
        # (previews are stood up at extraction), so no swap needed here.
        frame_aspect = g.w / float(g.h)
        zoom_bias = s.scene_zoom_bias.get(g.scene, s.scene_zoom_bias["default"])
        center = _subject_center(g)

        cands = cand_mod.generate(
            frame_aspect, target_aspect, center,
            pos_steps=s.pos_steps, zoom_steps=s.zoom_steps,
            zoom_min=s.zoom_min, zoom_max=s.zoom_max, zoom_bias=zoom_bias)

        scored = [score_mod.score(c, g, s) for c in cands]
        ok = [sc for sc in scored if sc.rejected is None]
        out.rejected = list({sc.rejected for sc in scored if sc.rejected})

        if not ok:
            out.reason = "every candidate cut the subject — kept as shot"
            return out

        best = max(ok, key=lambda sc: sc.score)
        out.score = best.score
        out.terms = best.terms
        out.zoom = (best.rect[2] - best.rect[0]) * (best.rect[3] - best.rect[1])

        # FAILSAFE (spec #17): a mediocre crop is worse than none.
        if best.score < s.min_accept_score:
            out.reason = (f"best crop only {best.score*100:.0f}/100 "
                          f"(< {s.min_accept_score*100:.0f}) — kept as shot")
            return out

        out.rect = best.rect
        out.reason = f"{g.scene}: cropped at {best.score*100:.0f}/100"
        if s.debug and not isinstance(image, np.ndarray):
            out.terms = best.terms
    except Exception as e:
        log.warning("crop failed on %s: %s", image, e)
        out.rect = None
        out.reason = f"analysis failed ({e}) — kept as shot"
    return out


def best_crop_batch(images: Sequence[Union[str, Path]],
                    target_aspect: float,
                    orientations: Optional[Sequence[int]] = None,
                    settings: Optional[CropSettings] = None,
                    workers: Optional[int] = None) -> List[CropResult]:
    """Crop a gallery in parallel, then enforce GALLERY CONSISTENCY (spec #15): pull each
    crop's zoom toward the median for its scene, so no frame is much tighter than its
    neighbours. Order is preserved."""
    s = settings if settings is not None else _with_learned_style(CropSettings())
    n = len(images)
    if n == 0:
        return []
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    orients = list(orientations or [1] * n)

    results: List[Optional[CropResult]] = [None] * n
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(best_crop, img, target_aspect, orients[i], s): i
                for i, img in enumerate(images)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                r = CropResult(rect=None, reason=f"failed ({e})")
                results[i] = r
    out = [r or CropResult(rect=None) for r in results]

    if s.consistency > 0:
        _enforce_consistency(out, target_aspect, s)
    return out


def _enforce_consistency(results: List[CropResult], target_aspect: float,
                         s: CropSettings) -> None:
    """Nudge each applied crop's zoom toward the per-scene gallery median (in place).

    Recomputes the rect at the blended zoom, keeping the same centre — so a frame that came
    out much tighter than its scene-mates is loosened toward the group, and vice-versa,
    without moving the subject.
    """
    by_scene: Dict[str, List[float]] = {}
    for r in results:
        if r.applied:
            by_scene.setdefault(r.scene, []).append(r.zoom)
    medians = {sc: statistics.median(z) for sc, z in by_scene.items() if len(z) >= 3}

    for r in results:
        if not r.applied or r.scene not in medians:
            continue
        target_zoom = (1 - s.consistency) * r.zoom + s.consistency * medians[r.scene]
        if r.zoom <= 1e-6:
            continue
        scale = (target_zoom / r.zoom) ** 0.5          # linear scale per side
        l, t, rr, b = r.rect
        cx, cy = (l + rr) / 2, (t + b) / 2
        cw, ch = (rr - l) * scale, (b - t) * scale
        # keep inside the frame
        cw, ch = min(cw, 1.0), min(ch, 1.0)
        nl = min(max(cx - cw / 2, 0.0), 1.0 - cw)
        nt = min(max(cy - ch / 2, 0.0), 1.0 - ch)
        r.rect = (nl, nt, nl + cw, nt + ch)
        r.zoom = cw * ch
