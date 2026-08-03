"""V4 white-balance learning system.

A parallel, opt-in pipeline that predicts Lightroom Temperature/Tint from RAW-derived image
features + camera metadata using a PyTorch MLP (or the legacy Ridge, for A/B). It never
touches the shipping V2 resolver — it is a research/measurement system that graduates into
production only if it beats the V2 benchmark (project law).

Entry point:  python -m app.wb.v4.cli train --catalogs <a.lrcat> <b.lrcat> --model mlp
"""
from __future__ import annotations

from .config import FeatureConfig, FeatureGroups, TrainConfig, TARGETS
from .dataset import V4Dataset, V4Sample, build_dataset
from .feature_extractor import FeatureExtractor
from .metrics import WBMetrics, format_metrics, wb_metrics
from .model import WBMLPModel, WBModel, WBRidgeModel, make_model

__all__ = [
    "FeatureConfig", "FeatureGroups", "TrainConfig", "TARGETS",
    "V4Dataset", "V4Sample", "build_dataset", "FeatureExtractor",
    "WBMetrics", "wb_metrics", "format_metrics",
    "WBModel", "WBMLPModel", "WBRidgeModel", "make_model",
]
