"""NumPy heteroscedastic regressor — torch-free fallback for training/predict.

Predicts, for each target (temp_delta, tint_delta, exposure):
  - a MEAN via ridge regression on standardized features, and
  - a VARIANCE via a second non-negative ridge fit on squared residuals
    (this is what makes it heteroscedastic: variance depends on the input).

Serialized to a single .npz. This keeps Module 3 fully runnable — and the
end-to-end verification (catalog -> train -> predict -> XMP) executable — on
machines that have no torch/onnxruntime wheels (e.g. bleeding-edge Python).
The torch ConvNeXt-Tiny path (regressor_torch.py) is the production model and
exports to ONNX; this fallback is selected automatically when torch is absent.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

TARGETS = ("temp_delta", "tint_delta", "exposure")


def _penalty(l2: float, d: int) -> np.ndarray:
    """Ridge penalty that leaves the INTERCEPT free.

    The design matrix is [standardised features | 1], so its last column is the bias.
    Penalising that column shrinks predictions toward ZERO instead of toward the target
    mean, which is wrong for any target whose mean is far from zero — and every slider
    here is: highlights -62, shadows +62, whites -54, blacks +70, contrast -21.

    MEASURED before the fix, highlights on a held-out camera:

        l2      5     MAE 12.97
        l2    500     MAE 17.59
        l2   5000     MAE 49.34     <- the mean baseline is 13.75

    A ridge driven to l2 -> infinity must converge on the mean baseline, not diverge past
    it. It diverged because the intercept was being pulled to 0 while the targets sit near
    -62. With the intercept free it converges correctly, and the regularisation strength
    finally means what it is supposed to mean.

    This changes FUTURE fits only. Existing models are loaded weight-for-weight from their
    .npz and `predict` is untouched, so every shipped prediction is byte-identical.
    """
    P = np.eye(d) * float(l2)
    P[-1, -1] = 0.0
    return P


class HeteroscedasticRidge:
    def __init__(self, l2: float = 1.0):
        self.l2 = l2
        self.mu = None          # feature mean
        self.sd = None          # feature std
        self.W = None           # mean weights (D+1 x T)
        self.Wv = None          # log-var weights (D+1 x T)

    # --- fit ---
    def fit(self, X: np.ndarray, Y: np.ndarray, mask: np.ndarray = None) -> "HeteroscedasticRidge":
        """Ridge fit. `mask` (n, T) bool marks VALID target entries (True = fit this sample
        on this target). When a target is masked out for some samples, that target is fit only
        on its valid rows — a missing target must never be treated as a fabricated 0.0 target.
        `mask=None` (legacy) fits every target on every row, byte-identical to the original
        joint solve. A target with zero valid rows keeps zero weights (the model "learns
        nothing" for it, which learned_targets() surfaces rather than hiding)."""
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-6
        Xs = (X - self.mu) / self.sd
        Xb = np.concatenate([Xs, np.ones((Xs.shape[0], 1))], axis=1)  # bias
        D = Xb.shape[1]
        if mask is None:
            A = Xb.T @ Xb + _penalty(self.l2, D)
            self.W = np.linalg.solve(A, Xb.T @ Y)                 # (D x T)
            # variance model on squared residuals (log-space for positivity)
            resid = Y - Xb @ self.W
            logsq = np.log(resid ** 2 + 1e-6)
            self.Wv = np.linalg.solve(A, Xb.T @ logsq)
            return self
        mask = np.asarray(mask, dtype=bool)
        n, T = Y.shape
        if mask.shape != (n, T):
            raise ValueError(f"mask {mask.shape} must match Y {Y.shape}")
        self.W = np.zeros((D, T))
        self.Wv = np.zeros((D, T))
        for t in range(T):
            rows = mask[:, t]
            if not rows.any():
                continue                      # nothing valid -> leave weights zero
            Xb_t, Y_t = Xb[rows], Y[rows, t]
            A = Xb_t.T @ Xb_t + _penalty(self.l2, D)
            self.W[:, t] = np.linalg.solve(A, Xb_t.T @ Y_t)
            resid = Y_t - Xb_t @ self.W[:, t]
            logsq = np.log(resid ** 2 + 1e-6)
            self.Wv[:, t] = np.linalg.solve(A, Xb_t.T @ logsq)
        return self

    def _design(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return np.concatenate([Xs, np.ones((Xs.shape[0], 1))], axis=1)

    # --- predict ---
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xb = self._design(X)
        mean = Xb @ self.W
        var = np.exp(Xb @ self.Wv)
        return mean.astype(np.float32), var.astype(np.float32)

    # --- io ---
    def save(self, path: Path, schema: dict = None) -> None:
        """`schema` (a FeatureSchema.to_dict()) rides INSIDE the npz, with the weights.

        It must not live only in the manifest: the npz is the artifact that gets published
        to storage and installed on every user's machine, and weights whose camera registry
        went missing are weights whose camera slots mean nothing — slot 3 would decode as
        whatever camera happened to be third on THAT machine. Keeping them in one file
        makes that impossible rather than unlikely.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {}
        if schema is not None:
            import json as _json
            extra["schema_json"] = np.array(_json.dumps(schema))
        np.savez(path, mu=self.mu, sd=self.sd, W=self.W, Wv=self.Wv,
                 l2=np.array([self.l2]), **extra)

    @staticmethod
    def load(path: Path) -> "HeteroscedasticRidge":
        d = np.load(path, allow_pickle=False)
        m = HeteroscedasticRidge(l2=float(d["l2"][0]))
        m.mu, m.sd, m.W, m.Wv = d["mu"], d["sd"], d["W"], d["Wv"]
        # Models trained before schemas existed carry none -> v1, inferred from the weights.
        m.schema = None
        if "schema_json" in d.files:
            import json as _json
            try:
                m.schema = _json.loads(str(d["schema_json"]))
            except Exception:
                m.schema = None
        return m

    @property
    def n_features(self) -> int:
        """What this model EXPECTS. W is (features + bias, targets)."""
        return int(self.W.shape[0] - 1)
