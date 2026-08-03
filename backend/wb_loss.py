"""
wb_loss.py — White balance regression loss.

WHY THIS EXISTS
---------------
Gaussian negative log-likelihood has a well-known degenerate solution. The
loss is

    0.5 * ( exp(-logvar) * (mu - y)^2 + logvar )

If the sigma branch is free to grow, the cheapest way to reduce the loss on a
hard sample is to declare it noisy rather than to fit it. The mu branch then
stops learning on exactly the samples that matter -- extreme illuminants,
which in a wedding catalog are the deep-tungsten receptions and the open-shade
outdoor portraits. The result is a mu head that has collapsed toward the
dataset mean.

Two guards:

  1. WARMUP. Train mu alone under L1 for the first `warmup_steps`. The sigma
     branch only switches on once mu is already fitting the spread.
  2. CLAMP. logvar is hard-clamped to `max_logvar`. With z-scored targets the
     target variance is 1.0, so allowing logvar >= 0 lets the model explain
     the ENTIRE signal as noise. max_logvar must stay below 0.

A small residual L1 term is kept on after warmup as an anchor.

Dependencies: torch.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class HeteroscedasticWBLoss(nn.Module):
    """
    Args
    ----
    warmup_steps : optimizer steps of pure L1 before NLL engages.
    min_logvar   : floor. Prevents exploding gradients from overconfidence.
    max_logvar   : ceiling. THE important one. Must be < 0 for z-scored
                   targets or the model can opt out of learning entirely.
    l1_anchor    : weight on the residual L1 term kept active after warmup.
    dim_weights  : (temperature, tint). Tint carries less perceptual weight in
                   most wedding work; 1.0 / 0.6 is a reasonable start.
    """

    def __init__(
        self,
        warmup_steps: int = 2000,
        min_logvar: float = -6.0,
        max_logvar: float = -0.5,
        l1_anchor: float = 0.15,
        dim_weights: tuple[float, float] = (1.0, 0.6),
    ) -> None:
        super().__init__()
        if max_logvar >= 0.0:
            raise ValueError(
                "max_logvar must be < 0 for unit-variance targets, otherwise the "
                "model can attribute all signal to noise and collapse to the mean."
            )
        self.warmup_steps = int(warmup_steps)
        self.min_logvar = float(min_logvar)
        self.max_logvar = float(max_logvar)
        self.l1_anchor = float(l1_anchor)
        self.register_buffer("dim_w", torch.tensor(dim_weights, dtype=torch.float32))

    def forward(
        self,
        mu: torch.Tensor,        # (B, 2) normalized prediction
        logvar: torch.Tensor,    # (B, 2) raw logvar head output
        target: torch.Tensor,    # (B, 2) normalized target
        step: int,
    ) -> dict[str, torch.Tensor]:
        w = self.dim_w.to(mu.device)

        abs_err = (mu - target).abs()
        l1 = (abs_err * w).mean()

        if step < self.warmup_steps:
            total = l1
            nll = torch.zeros((), device=mu.device)
            lv = logvar.detach()
        else:
            lv = logvar.clamp(self.min_logvar, self.max_logvar)
            sq = (mu - target) ** 2
            nll = (0.5 * (torch.exp(-lv) * sq + lv) * w).mean()
            total = nll + self.l1_anchor * l1

        return {
            "loss": total,
            "l1": l1.detach(),
            "nll": nll.detach(),
            "mean_sigma": torch.exp(0.5 * lv).mean().detach(),
            "warmup": torch.tensor(float(step < self.warmup_steps)),
        }


@torch.no_grad()
def shrinkage_ratio(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """
    THE metric that tells you whether mean collapse is fixed.

        ratio = std(prediction) / std(target)

    Interpretation, per output dimension:
        >= 0.85  healthy
        0.60 .. 0.85  partial collapse, still visible on extremes
        < 0.60  severe collapse -- this is the state that produces
                "outdoors too blue, indoors too warm"

    A model can have a good MAE and still be broken here. Log it every epoch.
    """
    p = pred.reshape(-1, 2).float()
    t = target.reshape(-1, 2).float()
    ps = p.std(dim=0)
    ts = t.std(dim=0).clamp_min(1e-6)
    r = (ps / ts).tolist()
    return {
        "shrinkage_temp": r[0],
        "shrinkage_tint": r[1],
        "corr_temp": _corr(p[:, 0], t[:, 0]),
        "corr_tint": _corr(p[:, 1], t[:, 1]),
    }


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.norm() * b.norm()).clamp_min(1e-8)
    return float((a @ b) / denom)


__all__ = ["HeteroscedasticWBLoss", "shrinkage_ratio"]
