"""Dataset assembly — catalog -> (visual embedding, tabular features, develop-label) samples.

Reuses the shipping catalog reader + preview decode + as-shot anchor, so the editor learns
from exactly the frames the rest of the pipeline sees. Visual embeddings are cached to disk
(they are the expensive part); tabular features and labels are cheap and rebuilt each run.
"""
from __future__ import annotations

from .catalog_dataset import EditDataset, EditSample, build_dataset
from .labels import develop_label, TARGET_NAMES

__all__ = ["EditDataset", "EditSample", "build_dataset", "develop_label", "TARGET_NAMES"]
