"""
audit_wb_pipeline.py — Answers "is my augmentation destroying the WB signal?"

You said you weren't sure what your train transform contains. Reading the code
is unreliable (a nested Compose, a library default, an albumentations pipeline
buried in a config). This measures it directly instead.

THREE TESTS
-----------
TEST 1  Colour determinism.
        Push the SAME image through the train transform twice. If the channel
        ratios differ, something is jittering colour. For a white balance model
        that is fatal: colour jitter randomises the exact quantity you are
        asking the network to measure. The network's optimal response is to
        ignore the input and predict the dataset mean.

TEST 2  Signal correlation.
        Correlate each augmented image's log(R/G) and log(B/G) against its
        target. A healthy WB dataset shows strong correlation -- warm scenes
        really are redder in the pixels. Near-zero correlation means the input
        no longer carries the answer, whatever the model architecture.

TEST 3  Mean collapse.
        std(prediction) / std(target) on the validation split. This is the
        number that corresponds to your reported symptom.

USAGE
-----
    from audit_wb_pipeline import run_audit
    run_audit(
        train_transform=my_train_transform,   # callable: PIL/ndarray -> tensor CHW
        sample_images=[...],                  # list of paths, 32+ is plenty
        val_loader=my_val_loader,             # yields (images, targets)
        model=my_model,                       # optional; skip TEST 3 if None
    )

Dependencies: torch, numpy, pillow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from PIL import Image

# Standard ImageNet stats. If your pipeline uses different constants, change
# these -- the de-normalization must match or TEST 1 and 2 report nonsense.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _denormalize(x: torch.Tensor) -> np.ndarray:
    """(C,H,W) normalized tensor -> (H,W,3) float array in roughly [0,1]."""
    a = x.detach().cpu().float().numpy()
    if a.ndim != 3 or a.shape[0] != 3:
        raise ValueError(f"expected (3,H,W), got {a.shape}")
    a = a.transpose(1, 2, 0)
    return a * IMAGENET_STD + IMAGENET_MEAN


def _log_channel_ratios(img: np.ndarray) -> tuple[float, float]:
    """
    Mean log(R/G) and log(B/G) over mid-tone pixels only.

    Clipped highlights and crushed shadows carry no chromaticity information
    and would bias the estimate toward neutral.
    """
    lum = img.mean(axis=2)
    mask = (lum > 0.08) & (lum < 0.92)
    if mask.sum() < 64:
        mask = np.ones_like(lum, dtype=bool)

    px = np.clip(img[mask], 1e-4, None)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    return float(np.mean(np.log(r / g))), float(np.mean(np.log(b / g)))


def _pearson(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 1e-12 else 0.0


# --------------------------------------------------------------------------
# TEST 1
# --------------------------------------------------------------------------

def test_colour_determinism(
    train_transform: Callable,
    sample_images: Sequence[str | Path],
    n: int = 16,
    tol: float = 0.02,
) -> dict:
    drifts = []
    for p in list(sample_images)[:n]:
        im = Image.open(p).convert("RGB")
        a = _log_channel_ratios(_denormalize(train_transform(im)))
        b = _log_channel_ratios(_denormalize(train_transform(im)))
        drifts.append(max(abs(a[0] - b[0]), abs(a[1] - b[1])))

    worst = float(np.max(drifts)) if drifts else 0.0
    median = float(np.median(drifts)) if drifts else 0.0
    contaminated = worst > tol

    print("\n--- TEST 1: colour determinism of train transform ---")
    print(f"  median log-ratio drift : {median:.4f}")
    print(f"  worst  log-ratio drift : {worst:.4f}   (tolerance {tol})")
    if contaminated:
        print("  VERDICT: FAIL. Colour is being randomised by augmentation.")
        print("  Remove ColorJitter / hue / saturation / channel-shuffle /")
        print("  RandomAutocontrast / per-image normalization from the TRAIN")
        print("  transform. Geometric augmentation (flip, crop, rotate) is fine.")
    else:
        print("  VERDICT: PASS. Transform preserves colour.")
    return {"median_drift": median, "worst_drift": worst, "contaminated": contaminated}


# --------------------------------------------------------------------------
# TEST 2
# --------------------------------------------------------------------------

def test_signal_correlation(
    train_transform: Callable,
    sample_images: Sequence[str | Path],
    targets_mired: Sequence[float],
) -> dict:
    rg, bg = [], []
    for p in sample_images:
        im = Image.open(p).convert("RGB")
        a, b = _log_channel_ratios(_denormalize(train_transform(im)))
        rg.append(a)
        bg.append(b)

    r_rg = _pearson(rg, targets_mired)
    r_bg = _pearson(bg, targets_mired)
    strength = max(abs(r_rg), abs(r_bg))

    print("\n--- TEST 2: does the input still carry the answer? ---")
    print(f"  corr( log(R/G), target mired ) = {r_rg:+.3f}")
    print(f"  corr( log(B/G), target mired ) = {r_bg:+.3f}")
    if strength < 0.20:
        print("  VERDICT: FAIL. Input has no usable WB signal. No architecture")
        print("  change will help until this is fixed.")
    elif strength < 0.45:
        print("  VERDICT: WEAK. Signal present but degraded.")
    else:
        print("  VERDICT: PASS.")
    return {"corr_rg": r_rg, "corr_bg": r_bg, "strength": strength}


# --------------------------------------------------------------------------
# TEST 3
# --------------------------------------------------------------------------

@torch.no_grad()
def test_mean_collapse(model, val_loader, device: str = "cuda") -> dict:
    model.eval()
    preds, tgts = [], []
    for batch in val_loader:
        x, y = batch[0], batch[1]
        out = model(x.to(device))
        mu = out[0] if isinstance(out, (tuple, list)) else out
        preds.append(mu[:, :2].cpu())
        tgts.append(y[:, :2].cpu())

    p = torch.cat(preds).float()
    t = torch.cat(tgts).float()
    ratio = (p.std(dim=0) / t.std(dim=0).clamp_min(1e-6)).tolist()

    print("\n--- TEST 3: mean collapse on validation ---")
    print(f"  std(pred)/std(target) temp = {ratio[0]:.3f}")
    print(f"  std(pred)/std(target) tint = {ratio[1]:.3f}")
    if ratio[0] < 0.60:
        print("  VERDICT: SEVERE COLLAPSE. This is the direct cause of")
        print("  'outdoors too blue, indoors too warm'.")
    elif ratio[0] < 0.85:
        print("  VERDICT: PARTIAL COLLAPSE. Extremes still under-corrected.")
    else:
        print("  VERDICT: PASS.")
    return {"shrinkage_temp": ratio[0], "shrinkage_tint": ratio[1]}


# --------------------------------------------------------------------------

def run_audit(
    train_transform: Callable,
    sample_images: Sequence[str | Path],
    targets_mired: Sequence[float] | None = None,
    val_loader: Iterable | None = None,
    model=None,
    device: str = "cuda",
) -> dict:
    print("=" * 66)
    print("WHITE BALANCE PIPELINE AUDIT")
    print("=" * 66)

    results = {"test1": test_colour_determinism(train_transform, sample_images)}

    if targets_mired is not None:
        results["test2"] = test_signal_correlation(
            train_transform, sample_images, targets_mired
        )
    if model is not None and val_loader is not None:
        results["test3"] = test_mean_collapse(model, val_loader, device)

    print("\n" + "=" * 66)
    return results


__all__ = [
    "run_audit", "test_colour_determinism",
    "test_signal_correlation", "test_mean_collapse",
]
