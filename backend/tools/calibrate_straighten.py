"""Re-derive the straightening confidence calibration.

The estimators produce a raw agreement score. That score is *discriminative* (higher
= more often right) but it is not a probability, so a raw threshold of "0.80" means
nothing to a user. This script fits the mapping from raw score to the ACTUAL
probability that the correction is within `TOL_DEG` of the truth, using real photos
from the user's own galleries with synthetic known tilts applied.

The fitted coefficients go into `app/straighten/settings.py: CALIBRATION`. Re-run this
whenever an estimator changes:

    python3 tools/calibrate_straighten.py '/path/to/previews/*.jpg'
"""
from __future__ import annotations

import glob
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from app.straighten import StraightenSettings, auto_straighten          # noqa: E402
from app.straighten.crop import largest_inscribed_rect                  # noqa: E402

TOL_DEG = 1.0
TILTS = (-6.0, -4.0, -2.5, -1.5, 1.5, 2.5, 4.0, 6.0)


def _tilt(img, deg):
    """Rotate, then cut the exposed corners off entirely — the replicated border
    streaks are perfect horizontals/verticals and would bias the line estimator."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    r = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC)
    cw, ch = largest_inscribed_rect(w, h, deg)
    x0, y0 = int((w - cw) / 2), int((h - ch) / 2)
    return r[y0:y0 + int(ch), x0:x0 + int(cw)]


def collect(paths):
    """(raw_confidence, was_correct) for every photo × tilt."""
    s = StraightenSettings(confidence_threshold=0.0, min_rotation=0.0, calibrate=False)
    X, y = [], []
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None:
            continue
        # The photo's own tilt is unknown, so measure everything RELATIVE to it.
        base = auto_straighten(_tilt(img, 0.001), s).rotation_angle
        for d in TILTS:
            r = auto_straighten(_tilt(img, d), s)
            err = abs((r.rotation_angle - base) - (-d))
            X.append(r.confidence)
            y.append(1.0 if err < TOL_DEG else 0.0)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(paths)} photos…", flush=True)
    return np.array(X), np.array(y)


def fit_logistic(X, y, iters=60):
    """Platt scaling: p = sigmoid(a·raw + b), fitted by IRLS (Newton).

    Newton rather than gradient descent because plain gradient ascent on this data
    barely moves off its initialisation — the likelihood surface is very flat in `a`,
    and a half-fitted calibration is worse than none since it looks plausible.
    """
    A = np.column_stack([X, np.ones_like(X)])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        W = np.clip(p * (1 - p), 1e-6, None)
        grad = A.T @ (y - p)
        H = (A * W[:, None]).T @ A + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, grad)
        w += step
        if np.abs(step).max() < 1e-9:
            break
    return float(w[0]), float(w[1])


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else \
        "/Volumes/Work/CULL&EDIT/data/jobs/*/previews/*.jpg"
    paths = sorted(glob.glob(pattern))
    random.seed(17)
    paths = random.sample(paths, min(120, len(paths)))
    print(f"Calibrating on {len(paths)} real photos × {len(TILTS)} tilts "
          f"= {len(paths) * len(TILTS)} samples")

    X, y = collect(paths)
    a, b = fit_logistic(X, y)
    print(f"\nCALIBRATION = ({a:.4f}, {b:.4f})")

    cal = 1.0 / (1.0 + np.exp(-(a * X + b)))
    print("\nReliability (does the calibrated number mean what it says?)")
    print(f"{'calibrated':>12} {'n':>5} {'actual correct':>16}")
    for lo in (0.2, 0.4, 0.6, 0.7, 0.8, 0.9):
        hi = lo + 0.2 if lo < 0.8 else 1.01
        m = (cal >= lo) & (cal < hi)
        if m.sum():
            print(f"{lo:.1f}-{min(hi,1.0):.1f}{'':>4} {int(m.sum()):>5} {y[m].mean():>15.0%}")

    print("\nOperating points (what the user's threshold buys them)")
    print(f"{'threshold':>10} {'straightened':>13} {'precision':>11}")
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        m = cal >= t
        if m.sum():
            print(f"{t:>10.2f} {m.mean():>12.0%} {y[m].mean():>11.0%}")


if __name__ == "__main__":
    main()
