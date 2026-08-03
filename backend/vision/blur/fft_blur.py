"""Blur/sharpness ensemble (spec §8) — never relies on Laplacian alone.

Combines six complementary cues into one `blur_score` in [0,1] (1 = crisp, 0 = blurred):
  1. Variance of Laplacian   — classic focus measure.
  2. FFT high-frequency energy — fraction of spectral energy away from DC (blur kills highs).
  3. Gradient energy          — mean Sobel magnitude.
  4. Edge density             — fraction of Canny edge pixels.
  5. Face sharpness           — Laplacian variance INSIDE the face crop (a sharp background with
                                a soft face is still a bad wedding photo).
  6. Eye sharpness            — Laplacian variance inside the eye region (the thing that must be
                                tack-sharp in a portrait).

Each cue is squashed to [0,1] with a saturating curve tuned so a genuinely in-focus preview
lands high and motion/defocus lands low, then combined with a weighting that leans on the
face/eye cues when a face is present (portrait) and on the global cues when it is not (detail).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]                          # x, y, w, h


def _sat(x: float, k: float) -> float:
    """Saturating 0..1: ~0 at x≪k, ->1 as x≫k. k sets the 'sharp enough' knee."""
    return float(1.0 - np.exp(-max(0.0, x) / max(1e-6, k)))


def _var_laplacian(g: np.ndarray) -> float:
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _fft_energy(g: np.ndarray) -> float:
    """High-frequency energy ratio via the 2-D FFT magnitude spectrum."""
    h, w = g.shape
    f = np.fft.fftshift(np.fft.fft2(g.astype(np.float32)))
    mag = np.abs(f)
    total = float(mag.sum()) + 1e-6
    cy, cx = h // 2, w // 2
    r = max(1, min(h, w) // 16)                           # mask the DC / low-freq core
    mag[cy - r:cy + r, cx - r:cx + r] = 0.0
    return float(mag.sum() / total)                       # 0..~1, higher = more high-freq detail


def _gradient_energy(g: np.ndarray) -> float:
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(gx * gx + gy * gy).mean())


def _edge_density(g: np.ndarray) -> float:
    edges = cv2.Canny(g, 60, 160)
    return float((edges > 0).mean())


def _region_sharpness(g: np.ndarray, box: Box) -> Optional[float]:
    x, y, w, h = box
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(g.shape[1], int(x + w)), min(g.shape[0], int(y + h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return _var_laplacian(g[y0:y1, x0:x1])


@dataclass
class BlurReport:
    blur_score: float                      # [0,1] fused, 1 = crisp
    var_laplacian: float
    fft_energy: float
    gradient_energy: float
    edge_density: float
    face_sharpness: Optional[float]
    eye_sharpness: Optional[float]

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


def blur_report(rgb: np.ndarray, face_boxes: Optional[Sequence[Box]] = None,
                eye_boxes: Optional[Sequence[Box]] = None) -> BlurReport:
    """Full six-cue report for one RGB image (+ optional face/eye boxes)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    # global cues, at a bounded size so cost is stable across resolutions
    if max(g.shape) > 1024:
        s = 1024.0 / max(g.shape)
        gs = cv2.resize(g, (int(g.shape[1] * s), int(g.shape[0] * s)))
    else:
        gs = g
    vlap = _var_laplacian(gs)
    fft = _fft_energy(gs)
    grad = _gradient_energy(gs)
    edge = _edge_density(gs)

    face_sharp = None
    if face_boxes:
        vals = [v for b in face_boxes if (v := _region_sharpness(g, b)) is not None]
        face_sharp = float(np.median(vals)) if vals else None
    eye_sharp = None
    if eye_boxes:
        vals = [v for b in eye_boxes if (v := _region_sharpness(g, b)) is not None]
        eye_sharp = float(np.median(vals)) if vals else None

    # squash each cue (knees tuned on real wedding previews)
    c_vlap = _sat(vlap, 120.0)
    c_fft = _sat(fft, 0.35)
    c_grad = _sat(grad, 18.0)
    c_edge = _sat(edge, 0.06)
    global_score = 0.40 * c_vlap + 0.25 * c_fft + 0.20 * c_grad + 0.15 * c_edge

    if face_sharp is not None:
        c_face = _sat(face_sharp, 90.0)
        c_eye = _sat(eye_sharp, 90.0) if eye_sharp is not None else c_face
        # portrait: the face/eye MUST be sharp; global detail matters less
        score = 0.35 * global_score + 0.35 * c_eye + 0.30 * c_face
    else:
        score = global_score
    return BlurReport(float(np.clip(score, 0.0, 1.0)), vlap, fft, grad, edge,
                      face_sharp, eye_sharp)


def blur_score(rgb: np.ndarray, face_boxes: Optional[Sequence[Box]] = None,
               eye_boxes: Optional[Sequence[Box]] = None) -> float:
    return blur_report(rgb, face_boxes, eye_boxes).blur_score
