"""Evaluation metrics for predicted vs. actual develop settings (Phase 4).

All computed in RAW slider units (after de-standardisation):
  MAE, RMSE, R² (overall + per slider),
  Slider Accuracy — fraction of predictions within a per-slider tolerance,
  Color Difference — MAE over the colour sliders (WB + HSL + calibration + split toning),
  Histogram Difference — mean 1-D Wasserstein between predicted and target slider marginals
                         (does the model reproduce the photographer's grade *distribution*).

Color/Histogram "difference" are parameter-space proxies for the perceptual quantities of the
same name — honest, since a true pixel-space version needs a renderer the predictor doesn't use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from app.training.develop_params import BY_NAME

# Per-slider "close enough" tolerance, by value format.
_TOL = {"exposure": 0.30, "temp": 300.0, "tint": 5.0, "int_signed": 10.0, "int": 10.0}
_COLOR_GROUPS = {"wb", "hsl", "calibration", "split"}


def _tolerance(names: List[str]) -> np.ndarray:
    return np.array([_TOL.get(BY_NAME[n].fmt, 10.0) if n in BY_NAME else 10.0 for n in names],
                    dtype=np.float64)


@dataclass
class EditMetrics:
    mae: float
    rmse: float
    r2: float
    slider_accuracy: float
    color_difference: float
    histogram_difference: float
    per_slider_mae: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"mae": round(self.mae, 4), "rmse": round(self.rmse, 4), "r2": round(self.r2, 4),
                "slider_accuracy": round(self.slider_accuracy, 4),
                "color_difference": round(self.color_difference, 4),
                "histogram_difference": round(self.histogram_difference, 4),
                "per_slider_mae": {k: round(v, 3) for k, v in self.per_slider_mae.items()}}


def compute_metrics(pred: np.ndarray, target: np.ndarray, names: List[str]) -> EditMetrics:
    pred = np.asarray(pred, np.float64)
    target = np.asarray(target, np.float64)
    err = pred - target
    ae = np.abs(err)
    per_mae = {n: float(ae[:, i].mean()) for i, n in enumerate(names)}

    tol = _tolerance(names)
    slider_acc = float((ae <= tol).mean())

    # R² per slider, but ONLY over sliders with real variance — a (near-)constant slider has
    # ss_tot≈0, so its R² is undefined and would otherwise explode the mean. Clamp each to
    # [-1,1] so one noisy slider on a small val set can't dominate.
    ss_res = (err ** 2).sum(axis=0)
    var = target.var(axis=0)
    ss_tot = (var * target.shape[0])
    valid = var > 1e-6
    if valid.any():
        r2_each = np.clip(1.0 - ss_res[valid] / (ss_tot[valid] + 1e-9), -1.0, 1.0)
        r2 = float(r2_each.mean())
    else:
        r2 = 0.0

    color_idx = [i for i, n in enumerate(names)
                 if n in BY_NAME and BY_NAME[n].group in _COLOR_GROUPS]
    color_diff = float(ae[:, color_idx].mean()) if color_idx else 0.0

    ps = np.sort(pred, axis=0); ts = np.sort(target, axis=0)
    hist_diff = float(np.abs(ps - ts).mean())

    return EditMetrics(mae=float(ae.mean()), rmse=float(np.sqrt((err ** 2).mean())),
                       r2=r2, slider_accuracy=slider_acc, color_difference=color_diff,
                       histogram_difference=hist_diff, per_slider_mae=per_mae)


def format_metrics(m: EditMetrics, label: str = "") -> str:
    top = sorted(m.per_slider_mae.items(), key=lambda kv: -kv[1])[:8]
    L = [f"── edit metrics {('· ' + label) if label else ''} ──",
         f"  MAE {m.mae:.3f}   RMSE {m.rmse:.3f}   R² {m.r2:.3f}   slider-acc {100*m.slider_accuracy:.1f}%",
         f"  colour-diff {m.color_difference:.3f}   histogram-diff {m.histogram_difference:.3f}",
         "  worst sliders (MAE): " + ", ".join(f"{n} {v:.1f}" for n, v in top)]
    return "\n".join(L)
