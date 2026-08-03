"""Phase 3 — regression network: a shared trunk over [visual ; tabular ; style] feeding one
head PER develop attribute. Predicts every Lightroom Develop parameter in `develop_params`."""
from __future__ import annotations

from .model import EditRegressor
from .heads import RegressionHead

__all__ = ["EditRegressor", "RegressionHead"]
