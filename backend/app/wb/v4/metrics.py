"""Evaluation metrics + comparison plots for the V4 WB model (Task 4).

`wb_metrics` reports the full set the spec asks for — median / mean / P90 / P95 temperature
and tint error, plus the within-K accuracy buckets (±50 / ±100 / ±200 / ±400 / ±800 K). It
is model-agnostic: it takes predicted vs. true `temp_delta` / `tint_delta` arrays, so the
MLP and Ridge are scored by identical code.

Plots (learning curves, error histograms, MLP-vs-Ridge bars) are optional — they no-op with
a clear message if matplotlib is missing, so evaluation never fails for want of a plotting
library.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

WITHIN_K = (50, 100, 200, 400, 800)


@dataclass
class WBMetrics:
    n: int
    temp: Dict[str, float]
    tint: Dict[str, float]
    within: Dict[int, float]                 # temperature within-K fraction (the WB-critical axis)

    def to_dict(self) -> dict:
        return {"n": self.n, "temp": self.temp, "tint": self.tint,
                "within": {str(k): v for k, v in self.within.items()}}


def _axis(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    err = np.asarray(pred, np.float64) - np.asarray(true, np.float64)
    ae = np.abs(err)
    return {
        "median": float(np.median(ae)),
        "mean": float(ae.mean()),
        "p90": float(np.percentile(ae, 90)),
        "p95": float(np.percentile(ae, 95)),
        "bias": float(err.mean()),
    }


def wb_metrics(temp_pred: Sequence[float], temp_true: Sequence[float],
               tint_pred: Sequence[float], tint_true: Sequence[float]) -> WBMetrics:
    temp_pred = np.asarray(temp_pred, np.float64)
    temp_true = np.asarray(temp_true, np.float64)
    tae = np.abs(temp_pred - temp_true)
    within = {k: float((tae <= k).mean()) for k in WITHIN_K}
    return WBMetrics(n=len(temp_true),
                     temp=_axis(temp_pred, temp_true),
                     tint=_axis(np.asarray(tint_pred), np.asarray(tint_true)),
                     within=within)


def format_metrics(m: WBMetrics, label: str = "") -> str:
    L = [f"── WB metrics {('· ' + label) if label else ''} (n={m.n}) ──"]
    L.append(f"  temperature   median {m.temp['median']:>6.0f} K   mean {m.temp['mean']:>6.0f} K"
             f"   p90 {m.temp['p90']:>6.0f}   p95 {m.temp['p95']:>6.0f}   bias {m.temp['bias']:>+6.0f}")
    L.append(f"  tint          median {m.tint['median']:>6.2f}     mean {m.tint['mean']:>6.2f}"
             f"     p90 {m.tint['p90']:>6.2f}   p95 {m.tint['p95']:>6.2f}   bias {m.tint['bias']:>+6.2f}")
    buckets = "  ".join(f"±{k}K {100*m.within[k]:4.1f}%" for k in WITHIN_K)
    L.append(f"  within        {buckets}")
    return "\n".join(L)


# --------------------------------------------------------------------------------------- #
# Plots — all optional. Each returns the written path, or None if matplotlib is unavailable.
# --------------------------------------------------------------------------------------- #
def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:                                    # noqa: BLE001
        return None


def plot_learning_curves(history: Dict[str, List[float]], out: Path) -> Optional[Path]:
    plt = _plt()
    if plt is None:
        return None
    ep = history.get("epoch", list(range(len(history.get("train_loss", [])))))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key in ("train_loss", "val_loss"):
        if history.get(key):
            ax[0].plot(ep[:len(history[key])], history[key], label=key)
    ax[0].set_title("loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    for key in ("val_temp_mae", "val_tint_mae"):
        if history.get(key):
            ax[1].plot(ep[:len(history[key])], history[key], label=key)
    ax[1].set_title("held-out median |err|"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)
    return out


def plot_error_hist(temp_err: Sequence[float], tint_err: Sequence[float],
                    out: Path, label: str = "") -> Optional[Path]:
    plt = _plt()
    if plt is None:
        return None
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(np.abs(temp_err), bins=40); ax[0].set_title(f"|temp err| K {label}")
    ax[1].hist(np.abs(tint_err), bins=40); ax[1].set_title(f"|tint err| {label}")
    fig.tight_layout()
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)
    return out


def plot_comparison(metrics_by_model: Dict[str, WBMetrics], out: Path) -> Optional[Path]:
    """Side-by-side bars of median temp/tint error for each model (e.g. mlp vs ridge)."""
    plt = _plt()
    if plt is None:
        return None
    names = list(metrics_by_model)
    temp = [metrics_by_model[n].temp["median"] for n in names]
    tint = [metrics_by_model[n].tint["median"] for n in names]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(names, temp); ax[0].set_title("median |temp err| K")
    ax[1].bar(names, tint); ax[1].set_title("median |tint err|")
    for a in ax:
        a.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)
    return out
