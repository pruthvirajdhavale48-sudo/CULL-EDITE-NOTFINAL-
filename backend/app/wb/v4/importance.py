"""Feature importance for a trained V4 model (Task 5).

Three methods, in the order they are actually useful here:

  1. PERMUTATION importance — model-agnostic, works for the MLP and Ridge identically. Shuffle
     one feature across the held-out set and measure how much the WB error grows. This is the
     honest "does the model rely on this column" question and needs no extra dependency.
  2. INTEGRATED GRADIENTS — MLP-only, a fast attribution along the straight path from a zero
     (mean) baseline to each input. Complements permutation with a gradient view.
  3. SHAP — used only if the package is installed; skipped cleanly otherwise (it has no wheel
     on this Python).

`top_features` returns the top-N by permutation importance (default 50, per the spec).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Importance:
    method: str
    target: str                          # "temp" | "tint"
    ranked: List[Tuple[str, float]]      # (feature_name, score) desc

    def top(self, n: int = 50) -> List[Tuple[str, float]]:
        return self.ranked[:n]


def _median_err(pred: np.ndarray, true: np.ndarray, ti: int) -> float:
    return float(np.median(np.abs(pred[:, ti] - true[:, ti])))


def permutation_importance(model, X: np.ndarray, Y: np.ndarray, feature_names: List[str],
                           target: str = "temp", n_repeats: int = 5,
                           seed: int = 0) -> Importance:
    """Increase in median |error| when a feature is shuffled. Positive = the model leans on it."""
    ti = 0 if target == "temp" else 1
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32)
    base = _median_err(model.predict(X), Y, ti)
    n = X.shape[0]
    scores = np.zeros(X.shape[1], np.float64)
    for j in range(X.shape[1]):
        deg = 0.0
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = X[rng.permutation(n), j]
            deg += _median_err(model.predict(Xp), Y, ti) - base
        scores[j] = deg / n_repeats
    order = np.argsort(-scores)
    return Importance("permutation", target,
                      [(feature_names[j], float(scores[j])) for j in order])


def integrated_gradients(model, X: np.ndarray, feature_names: List[str],
                         target: str = "temp", steps: int = 32) -> Optional[Importance]:
    """Mean |IG attribution| per feature for the MLP (baseline = standardised mean = 0).
    Returns None for a non-MLP model (no differentiable net)."""
    net = getattr(model, "net", None)
    if net is None or not hasattr(model, "scaler"):
        return None
    import torch
    ti = 0 if target == "temp" else 1
    Xs = model.scaler.transform(X).astype(np.float32)
    x = torch.from_numpy(np.ascontiguousarray(Xs))
    baseline = torch.zeros_like(x)                       # standardised mean is 0 by construction
    net.eval().cpu()
    total = torch.zeros_like(x)
    for a in np.linspace(1.0 / steps, 1.0, steps):
        xi = (baseline + float(a) * (x - baseline)).clone().requires_grad_(True)
        out = net(xi)[:, ti].sum()
        grad, = torch.autograd.grad(out, xi)
        total += grad
    attr = ((x - baseline) * total / steps).abs().mean(dim=0).detach().numpy()
    order = np.argsort(-attr)
    return Importance("integrated_gradients", target,
                      [(feature_names[j], float(attr[j])) for j in order])


def shap_importance(model, X: np.ndarray, feature_names: List[str],
                    target: str = "temp", max_samples: int = 200) -> Optional[Importance]:
    """Mean |SHAP value| per feature. Returns None if shap is not installed."""
    try:
        import shap
    except Exception:                                    # noqa: BLE001
        return None
    ti = 0 if target == "temp" else 1
    Xs = np.asarray(X, np.float32)[:max_samples]

    def f(z):
        return model.predict(z)[:, ti]

    try:
        bg = shap.sample(Xs, min(50, len(Xs)))
        expl = shap.KernelExplainer(f, bg)
        vals = np.abs(expl.shap_values(Xs)).mean(axis=0)
    except Exception:                                    # noqa: BLE001
        return None
    order = np.argsort(-vals)
    return Importance("shap", target,
                      [(feature_names[j], float(vals[j])) for j in order])


def format_importance(imp: Importance, n: int = 50) -> str:
    L = [f"── top {n} features · {imp.method} · target={imp.target} ──"]
    for rank, (name, score) in enumerate(imp.top(n), 1):
        L.append(f"  {rank:>3}. {name:<34} {score:+.4f}")
    return "\n".join(L)
