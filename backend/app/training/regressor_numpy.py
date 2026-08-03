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


class HeteroscedasticRidge:
    def __init__(self, l2: float = 1.0):
        self.l2 = l2
        self.mu = None          # feature mean
        self.sd = None          # feature std
        self.W = None           # mean weights (D+1 x T)
        self.Wv = None          # log-var weights (D+1 x T)

    # --- fit ---
    def fit(self, X: np.ndarray, Y: np.ndarray) -> "HeteroscedasticRidge":
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-6
        Xs = (X - self.mu) / self.sd
        Xb = np.concatenate([Xs, np.ones((Xs.shape[0], 1))], axis=1)  # bias
        D = Xb.shape[1]
        A = Xb.T @ Xb + self.l2 * np.eye(D)
        self.W = np.linalg.solve(A, Xb.T @ Y)                 # (D x T)
        # variance model on squared residuals (log-space for positivity)
        resid = Y - Xb @ self.W
        logsq = np.log(resid ** 2 + 1e-6)
        self.Wv = np.linalg.solve(A, Xb.T @ logsq)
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
