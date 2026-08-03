"""Advanced composition analysis (spec §9).

Pure geometry over the frame + the subject/face boxes the existing detector already produces
(so it needs no new model). Reports, each in [0,1] where 1 = well-composed:

  headroom          space above the top face — penalises too-tight and too-much sky
  leadroom          space the subject faces into (uses gaze/orientation when given, else centre)
  symmetry          left-right mirror similarity of the frame
  horizon           how level the dominant near-horizontal line is (Hough)
  subject_centering placement on the rule-of-thirds / centre sweet-spots
  subject_balance   visual balance of subject mass around the frame centre
  cropped_hands     penalty when a subject box is clipped at the bottom edge (hands/arms cut)
  cropped_feet      penalty when a full-length subject is clipped at the very bottom (feet cut)
  rule_of_odds      mild reward for an odd number of subjects
  negative_space    healthy uncluttered space around the subject (not empty, not crammed)

`composition_score` is a weighted blend. All cues fail SAFE to 0.5 (neutral) when their inputs
are missing, so a frame with no detected subject scores neutrally rather than wrongly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]


def _tri(x: float, lo: float, best: float, hi: float) -> float:
    """Triangular preference: 1 at `best`, 0 outside [lo,hi], linear between."""
    if x <= lo or x >= hi:
        return 0.0
    return float((x - lo) / (best - lo) if x < best else (hi - x) / (hi - best))


def _largest(boxes: Sequence[Box]) -> Optional[Box]:
    return max(boxes, key=lambda b: b[2] * b[3]) if boxes else None


@dataclass
class CompositionReport:
    composition_score: float
    headroom: float
    leadroom: float
    symmetry: float
    horizon: float
    subject_centering: float
    subject_balance: float
    cropped_hands: float
    cropped_feet: float
    rule_of_odds: float
    negative_space: float

    def as_dict(self) -> dict:
        return {k: round(v, 4) for k, v in asdict(self).items()}


def _symmetry(gray: np.ndarray) -> float:
    g = cv2.resize(gray, (128, 128)).astype(np.float32)
    mirror = g[:, ::-1]
    diff = np.abs(g - mirror).mean() / 255.0
    return float(np.clip(1.0 - diff * 2.0, 0.0, 1.0))


def _horizon(gray: np.ndarray) -> float:
    edges = cv2.Canny(cv2.resize(gray, (256, 256)), 60, 160)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=90)
    if lines is None:
        return 0.5                                        # no dominant line -> neutral
    best = 0.0
    for rho_theta in lines[:20]:
        theta = float(rho_theta[0][1])
        deg = abs((theta * 180 / np.pi) - 90)             # 0 = perfectly horizontal
        if deg < 25:                                      # near-horizontal candidate
            best = max(best, 1.0 - deg / 25.0)
    return float(best) if best else 0.5


def _thirds_centering(cx: float, cy: float) -> float:
    """Distance to the nearest rule-of-thirds power point or the centre -> [0,1]."""
    pts = [(1 / 3, 1 / 3), (2 / 3, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2 / 3), (0.5, 0.5)]
    d = min(np.hypot(cx - px, cy - py) for px, py in pts)
    return float(np.clip(1.0 - d / 0.35, 0.0, 1.0))


def composition_report(rgb: np.ndarray, face_boxes: Optional[Sequence[Box]] = None,
                       subject_boxes: Optional[Sequence[Box]] = None,
                       gaze_yaw: Optional[float] = None) -> CompositionReport:
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    faces = list(face_boxes or [])
    subjects = list(subject_boxes or faces)

    symmetry = _symmetry(gray)
    horizon = _horizon(gray)

    top_face = min(faces, key=lambda b: b[1]) if faces else None
    subj = _largest(subjects)

    # headroom — gap above the top face as a fraction of frame height
    if top_face is not None:
        gap = top_face[1] / h
        headroom = _tri(gap, 0.0, 0.09, 0.35)
    else:
        headroom = 0.5

    # subject centring + balance
    if subj is not None:
        cx = (subj[0] + subj[2] / 2) / w
        cy = (subj[1] + subj[3] / 2) / h
        centering = _thirds_centering(cx, cy)
        balance = float(1.0 - abs(cx - 0.5) - 0.5 * abs(cy - 0.5))
        balance = float(np.clip(balance, 0.0, 1.0))
    else:
        cx = 0.5
        centering = balance = 0.5

    # leadroom — the subject should face INTO the frame's open side
    if subj is not None:
        open_side = "right" if cx < 0.5 else "left"
        if gaze_yaw is not None:                          # +yaw ≈ looking right
            faces_right = gaze_yaw > 5
            faces_left = gaze_yaw < -5
            leadroom = 1.0 if ((faces_right and open_side == "right")
                               or (faces_left and open_side == "left")) else \
                (0.35 if (faces_right or faces_left) else 0.6)
        else:
            leadroom = 0.6                                # unknown gaze -> mild neutral
    else:
        leadroom = 0.5

    # cropped hands/feet — a subject box clipped at the very bottom edge
    cropped_hands = cropped_feet = 1.0
    if subj is not None:
        bottom = (subj[1] + subj[3]) / h
        tall = subj[3] > 0.55 * h                         # full/half-length subject
        if bottom > 0.985:
            cropped_hands = 0.3                           # arms/hands likely clipped
            if tall:
                cropped_feet = 0.25                       # full-length but feet cut

    # rule of odds — a mild reward for 1 or 3 subjects
    n = len(faces)
    rule_of_odds = 1.0 if n in (1, 3) else (0.85 if n % 2 == 1 else 0.7) if n else 0.5

    # negative space — subject should occupy a healthy fraction (not tiny, not crammed)
    if subj is not None:
        occ = (subj[2] * subj[3]) / (w * h)
        negative_space = _tri(occ, 0.0, 0.18, 0.85)
    else:
        negative_space = 0.5

    score = (0.16 * headroom + 0.12 * leadroom + 0.08 * symmetry + 0.10 * horizon
             + 0.16 * centering + 0.10 * balance + 0.10 * cropped_hands + 0.06 * cropped_feet
             + 0.06 * rule_of_odds + 0.06 * negative_space)
    return CompositionReport(float(np.clip(score, 0.0, 1.0)), headroom, leadroom, symmetry,
                             horizon, centering, balance, cropped_hands, cropped_feet,
                             rule_of_odds, negative_space)


def composition_score(rgb: np.ndarray, face_boxes: Optional[Sequence[Box]] = None,
                      subject_boxes: Optional[Sequence[Box]] = None,
                      gaze_yaw: Optional[float] = None) -> float:
    return composition_report(rgb, face_boxes, subject_boxes, gaze_yaw).composition_score
