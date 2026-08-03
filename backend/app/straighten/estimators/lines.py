"""Line-based roll estimation: OpenCV LSD segments + RANSAC vanishing points.

Two independent estimates come out of here:

  lines : the residual roll of segments that are MEANT to be horizontal or vertical
          (walls, doors, pillars, floors, ceilings, horizons). Robust median with a
          consensus check, so a couple of stray edges can never drive a rotation.

  vp    : camera roll from the VERTICAL vanishing point, found by RANSAC. Vertical
          structures in the world (doorframes, pillars, walls) converge on a single
          point; where that point sits tells you how the camera was rolled. This is
          far more reliable than averaging line angles because perspective is
          explicitly modelled instead of being mistaken for tilt.

Segments lying on PEOPLE are excluded — the diagonal of a dress or an arm is not a
reference line, and letting those in is exactly what made the old estimator rotate
portraits by several degrees.
"""
from __future__ import annotations

import logging
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..result import Estimate

log = logging.getLogger("cullandedit.straighten.lines")

# A segment must be at least this fraction of the image's long edge to count. Short
# segments are texture (fabric, foliage, bokeh), not architecture.
MIN_LEN_FRAC = 0.08
# How far from true horizontal/vertical a segment may sit and still be treated as a
# reference line. Beyond this it's a genuine diagonal (a staircase, a roof pitch).
MAX_DEV_DEG = 25.0
# Segments within this of the robust centre are inliers.
INLIER_BAND_DEG = 1.5
# Inliers must carry at least this share of the total reference-line length.
MIN_CONSENSUS = 0.45
MIN_SEGMENTS = 4

# RANSAC (vanishing point)
RANSAC_ITERS = 200
VP_INLIER_DEG = 1.5          # a line "supports" a VP if it points at it within this
VP_MIN_INLIERS = 5


def _seg_angle(x1, y1, x2, y2) -> float:
    """Segment angle in degrees, folded to (-90, 90]."""
    a = math.degrees(math.atan2(y2 - y1, x2 - x1))
    return ((a + 90.0) % 180.0) - 90.0


def _weighted_median(vals: np.ndarray, wts: np.ndarray) -> float:
    order = np.argsort(vals)
    v, w = vals[order], wts[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, cum[-1] / 2.0)])


def detect_segments(gray: np.ndarray, work_px: int = 900) -> np.ndarray:
    """Nx4 array of line segments (x1,y1,x2,y2) in the DOWNSCALED frame."""
    import cv2
    h, w = gray.shape[:2]
    scale = work_px / float(max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_AREA)
    try:
        lsd = cv2.createLineSegmentDetector()
        segs = lsd.detect(gray)[0]
    except Exception as e:                       # some OpenCV builds drop LSD
        log.debug("LSD unavailable (%s) — falling back to FLD", e)
        try:
            fld = cv2.ximgproc.createFastLineDetector()
            segs = fld.detect(gray)
        except Exception:
            return np.empty((0, 4), dtype=np.float32)
    if segs is None:
        return np.empty((0, 4), dtype=np.float32)
    return np.asarray(segs, dtype=np.float32).reshape(-1, 4)


def _mask_out(segs: np.ndarray, boxes: Sequence[Tuple[int, int, int, int]],
              img_wh: Tuple[int, int], seg_wh: Tuple[int, int]) -> np.ndarray:
    """Drop segments whose midpoint falls inside a person/face box.

    `boxes` are in ORIGINAL image pixels; segments are in the working frame, so the
    boxes are rescaled here rather than the (far more numerous) segments.
    """
    if not len(segs) or not boxes:
        return segs
    sx = seg_wh[0] / float(img_wh[0])
    sy = seg_wh[1] / float(img_wh[1])
    mid_x = (segs[:, 0] + segs[:, 2]) * 0.5
    mid_y = (segs[:, 1] + segs[:, 3]) * 0.5
    keep = np.ones(len(segs), dtype=bool)
    for (bx, by, bw, bh) in boxes:
        x0, y0 = bx * sx, by * sy
        x1, y1 = (bx + bw) * sx, (by + bh) * sy
        inside = (mid_x >= x0) & (mid_x <= x1) & (mid_y >= y0) & (mid_y <= y1)
        keep &= ~inside
    return segs[keep]


def estimate_from_lines(gray: np.ndarray, work_px: int = 900,
                        exclude_boxes: Optional[Sequence] = None,
                        img_wh: Optional[Tuple[int, int]] = None
                        ) -> Tuple[Estimate, Estimate, np.ndarray]:
    """(lines_estimate, vanishing_point_estimate, segments_used)."""
    import cv2
    segs = detect_segments(gray, work_px)
    if not len(segs):
        return Estimate(), Estimate(), segs

    h, w = gray.shape[:2]
    scale = work_px / float(max(h, w))
    seg_w, seg_h = (int(w * scale), int(h * scale)) if scale < 1.0 else (w, h)

    if exclude_boxes and img_wh:
        segs = _mask_out(segs, exclude_boxes, img_wh, (seg_w, seg_h))
        if not len(segs):
            return Estimate(), Estimate(), segs

    # Keep only segments long enough to be structural.
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    length = np.hypot(dx, dy)
    long_enough = length >= MIN_LEN_FRAC * max(seg_w, seg_h)
    segs, length = segs[long_enough], length[long_enough]
    if len(segs) < MIN_SEGMENTS:
        return Estimate(), Estimate(), segs

    return (_estimate_lines(segs, length),
            _estimate_vp(segs, length, seg_w, seg_h),
            segs)


def _estimate_lines(segs: np.ndarray, length: np.ndarray) -> Estimate:
    """Robust roll from near-horizontal and near-vertical reference lines."""
    angles = np.array([_seg_angle(*s) for s in segs], dtype=np.float64)

    # Residual tilt of each reference line: how far it is from the axis it should
    # be parallel to. Horizontals contribute their own angle; verticals contribute
    # their deviation from ±90°.
    near_h = np.abs(angles) <= MAX_DEV_DEG
    near_v = np.abs(np.abs(angles) - 90.0) <= MAX_DEV_DEG
    tilt = np.where(near_h, angles,
                    np.where(near_v, angles - np.sign(angles) * 90.0, np.nan))
    ref = np.isfinite(tilt) & (near_h | near_v)
    if ref.sum() < MIN_SEGMENTS:
        return Estimate()

    t, wgt = tilt[ref], length[ref]
    med = _weighted_median(t, wgt)
    inlier = np.abs(t - med) <= INLIER_BAND_DEG
    if int(inlier.sum()) < MIN_SEGMENTS:
        return Estimate()

    consensus = float(wgt[inlier].sum() / max(wgt.sum(), 1e-6))
    if consensus < MIN_CONSENSUS:
        return Estimate(detail={"consensus": round(consensus, 3), "reason": "lines disagree"})

    tilt_deg = float(np.average(t[inlier], weights=wgt[inlier]))
    spread = float(np.abs(t[inlier] - tilt_deg).mean())

    # Confidence: agreement × support × tightness. Many long lines that all say the
    # same thing = certain; a handful that scatter = not.
    support = min(1.0, int(inlier.sum()) / 12.0)
    tightness = max(0.0, 1.0 - spread / INLIER_BAND_DEG)
    conf = float(np.clip(0.45 * consensus + 0.35 * support + 0.20 * tightness, 0.0, 1.0))

    # `tilt_deg` IS the correction: OpenCV's positive rotation maps a direction at
    # angle θ to θ−A, so levelling a line measured at θ needs A = θ. (Pinned by
    # test_rotation_convention_round_trip — do not "fix" this sign by inspection.)
    return Estimate(angle=tilt_deg, confidence=conf, detail={
        "n_inliers": int(inlier.sum()), "consensus": round(consensus, 3),
        "spread_deg": round(spread, 3),
    })


def _estimate_vp(segs: np.ndarray, length: np.ndarray, w: int, h: int) -> Estimate:
    """Camera roll from the VERTICAL vanishing point, via RANSAC.

    Verticals in the world meet at a vanishing point. Its direction from the image
    centre gives the camera roll directly — and unlike averaging angles, perspective
    convergence is modelled rather than being mistaken for tilt.
    """
    angles = np.array([_seg_angle(*s) for s in segs], dtype=np.float64)
    vert = np.abs(np.abs(angles) - 90.0) <= 35.0        # candidate verticals
    v = segs[vert]
    vl = length[vert]
    if len(v) < VP_MIN_INLIERS:
        return Estimate()

    # Homogeneous lines through each segment's endpoints.
    p1 = np.stack([v[:, 0], v[:, 1], np.ones(len(v))], axis=1)
    p2 = np.stack([v[:, 2], v[:, 3], np.ones(len(v))], axis=1)
    lines = np.cross(p1, p2)

    rng = np.random.default_rng(12345)                  # deterministic across runs
    best_inl, best_vp, best_score = None, None, -1.0
    for _ in range(RANSAC_ITERS):
        i, j = rng.choice(len(v), size=2, replace=False)
        vp = np.cross(lines[i], lines[j])
        if abs(vp[2]) < 1e-9:
            continue                                    # at infinity → degenerate
        vp_xy = vp[:2] / vp[2]

        # Does each segment point AT this vp? Compare the segment's own direction to
        # the direction from its midpoint to the vp.
        mid = np.stack([(v[:, 0] + v[:, 2]) / 2.0, (v[:, 1] + v[:, 3]) / 2.0], axis=1)
        to_vp = vp_xy[None, :] - mid
        seg_dir = np.stack([v[:, 2] - v[:, 0], v[:, 3] - v[:, 1]], axis=1)
        n1 = np.linalg.norm(to_vp, axis=1) + 1e-9
        n2 = np.linalg.norm(seg_dir, axis=1) + 1e-9
        cos = np.abs((to_vp * seg_dir).sum(axis=1) / (n1 * n2))
        err = np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))
        inl = err <= VP_INLIER_DEG
        score = float(vl[inl].sum())
        if score > best_score:
            best_score, best_inl, best_vp = score, inl, vp_xy

    if best_inl is None or int(best_inl.sum()) < VP_MIN_INLIERS:
        return Estimate()

    # Roll = how far the vertical vanishing direction leans from the image's y-axis.
    cx, cy = w / 2.0, h / 2.0
    dx, dy = best_vp[0] - cx, best_vp[1] - cy
    if abs(dy) < 1e-6:
        return Estimate()
    roll = math.degrees(math.atan2(dx, abs(dy)))
    if best_vp[1] > cy:                                 # vp below → flip sense
        roll = -roll
    if abs(roll) > 45.0:
        return Estimate(detail={"reason": "implausible vp roll"})

    frac = float(vl[best_inl].sum() / max(vl.sum(), 1e-6))
    support = min(1.0, int(best_inl.sum()) / 10.0)
    conf = float(np.clip(0.55 * frac + 0.45 * support, 0.0, 1.0))

    return Estimate(angle=roll, confidence=conf, detail={
        "vp": [round(float(best_vp[0]), 1), round(float(best_vp[1]), 1)],
        "n_inliers": int(best_inl.sum()), "support_frac": round(frac, 3),
    })
