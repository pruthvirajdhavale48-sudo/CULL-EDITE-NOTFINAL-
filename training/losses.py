"""Matting losses and evaluation metrics.

Loss = alpha L1 + Laplacian-pyramid L1 (sharp hair edges) + gradient L1 (boundary crispness)
       + a coarse semantic L1 at 1/4 res (stabilises the fg/bg body — the P3M global branch).
Composition loss is omitted on purpose: it needs the separate foreground layer, which P3M-10K
does not provide (only image + alpha).

Metrics (the standard matting four): SAD, MSE, MAD, Grad — computed on alpha in [0,1].
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _gauss_kernel(device, dtype):
    k = torch.tensor([1., 4., 6., 4., 1.], device=device, dtype=dtype)
    k = (k[:, None] * k[None, :])
    k = k / k.sum()
    return k[None, None]                       # [1,1,5,5]


def _downsample(x, kernel):
    x = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), kernel)
    return x[:, :, ::2, ::2]


def _lap_pyramid(x, kernel, levels=5):
    pyr, cur = [], x
    for _ in range(levels):
        down = _downsample(cur, kernel)
        up = F.interpolate(down, size=cur.shape[-2:], mode="bilinear", align_corners=False)
        pyr.append(cur - up)                   # laplacian band
        cur = down
    pyr.append(cur)
    return pyr


def laplacian_loss(pred, target, levels=5):
    """L1 over a Laplacian pyramid — weights fine bands more, which is where hair detail lives."""
    kernel = _gauss_kernel(pred.device, pred.dtype)
    pp, tt = _lap_pyramid(pred, kernel, levels), _lap_pyramid(target, kernel, levels)
    loss = 0.0
    for i, (p, t) in enumerate(zip(pp, tt)):
        loss = loss + (2 ** i) * F.l1_loss(p, t)
    return loss / levels


def _grad(x):
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype)[None, None]
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kx)
    gy = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), ky)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)


class MattingLoss(torch.nn.Module):
    def __init__(self, w_l1=1.0, w_lap=1.0, w_grad=0.5, w_semantic=0.25):
        super().__init__()
        self.w_l1, self.w_lap, self.w_grad, self.w_sem = w_l1, w_lap, w_grad, w_semantic

    def forward(self, out: dict, alpha: torch.Tensor) -> tuple:
        pred = out["alpha"]
        l1 = F.l1_loss(pred, alpha)
        lap = laplacian_loss(pred, alpha)
        grad = F.l1_loss(_grad(pred), _grad(alpha))
        total = self.w_l1 * l1 + self.w_lap * lap + self.w_grad * grad
        parts = {"l1": l1.item(), "lap": lap.item(), "grad": grad.item()}
        if "semantic" in out:
            sem_gt = F.interpolate(alpha, size=out["semantic"].shape[-2:], mode="bilinear",
                                   align_corners=False)
            sem = F.l1_loss(out["semantic"], sem_gt)
            total = total + self.w_sem * sem
            parts["sem"] = sem.item()
        return total, parts


@torch.no_grad()
def matting_metrics(pred: torch.Tensor, alpha: torch.Tensor) -> dict:
    """Per-batch matting metrics (means over the batch). SAD scaled by 1e-3 as is conventional."""
    diff = (pred - alpha).abs()
    n = alpha.shape[0]
    sad = diff.sum() / n / 1000.0
    mse = ((pred - alpha) ** 2).mean()
    mad = diff.mean()
    grad = (_grad(pred) - _grad(alpha)).abs().sum() / n / 1000.0
    return {"SAD": sad.item(), "MSE": mse.item(), "MAD": mad.item(), "Grad": grad.item()}
