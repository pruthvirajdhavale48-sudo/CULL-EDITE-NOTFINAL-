"""Training DATASETS registry — kept separate from model_zoo on purpose.

A dataset is not a runtime model: you do not "run MIT-Adobe FiveK on a photo", you TRAIN an
enhancer (e.g. CURL) on it. Conflating the two is how a UI ends up claiming a dataset is an
active model. This registry records the datasets the project trains on, where they live, and
which model each one feeds — so procurement and training scripts have one source of truth.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

_REPO = Path(__file__).resolve().parents[1]
DATASETS_DIR = Path(os.environ.get("CULLEDIT_DATASETS_DIR", _REPO / "datasets"))


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    purpose: str
    trains: str                       # which model this dataset is used to train
    local_dir: str                    # relative to DATASETS_DIR (or an absolute mount)
    source: str                       # where to obtain it
    note: str = ""

    @property
    def path(self) -> Path:
        p = Path(self.local_dir)
        return p if p.is_absolute() else DATASETS_DIR / self.local_dir

    def present(self) -> bool:
        p = self.path
        return p.exists() and (any(p.iterdir()) if p.is_dir() else True)


REGISTRY: Dict[str, DatasetSpec] = {
    # 5,000 RAW photos, each retouched by five experts (A–E). "Expert C" is the usual target
    # for learned global enhancement. This TRAINS CURL — it is never loaded at inference.
    "mit_adobe_fivek": DatasetSpec(
        name="mit_adobe_fivek",
        purpose="Expert-retouched RAW pairs for global tone/colour enhancement",
        trains="curl",
        local_dir=os.environ.get("CULLEDIT_FIVEK_DIR", "/Volumes/Work/fivek"),
        source="https://data.csail.mit.edu/graphics/fivek/  (or the FiveK Lightroom catalog export)",
        note="Use Expert C as the target. Export sRGB TIFFs at a working size; pair with the "
             "as-shot RAW render for input. Feeds tools/train_curl.py (CURL, models/enhance/curl.onnx).",
    ),
    # Already on disk and symlinked (see project memory) — portrait matting for retouch/flyaways.
    "p3m_10k": DatasetSpec(
        name="p3m_10k",
        purpose="Privacy-preserving portrait matting (hair/flyaways)",
        trains="p3m_matting",
        local_dir=os.environ.get("CULLEDIT_P3M_DIR", "/Volumes/Work/P3M-10k"),
        source="P3M-10K release",
        note="Already integrated (retouch/ training stack).",
    ),
}


def get(name: str) -> Optional[DatasetSpec]:
    return REGISTRY.get(name)


def status() -> list:
    return [{"name": d.name, "trains": d.trains, "present": d.present(),
             "path": str(d.path), "purpose": d.purpose} for d in REGISTRY.values()]
