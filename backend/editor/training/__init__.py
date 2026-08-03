"""Phase 4 — losses, metrics, and the AMP trainer (checkpoint + resume)."""
from __future__ import annotations

from .losses import CombinedLoss
from .metrics import EditMetrics, compute_metrics
from .trainer import fit_editor

__all__ = ["CombinedLoss", "EditMetrics", "compute_metrics", "fit_editor"]
