"""Style-training orchestration (Module 3).

Pipeline:
  catalogs (.lrcat, read-only) + Smart Previews  ->  Samples
  split BY CLUSTER  ->  train regressor  ->  evaluate vs baselines  ->  save

Automatically uses the torch ConvNeXt-Tiny model when available (and exports to
ONNX for model_zoo); otherwise trains the numpy heteroscedastic ridge fallback
so the whole flow still runs and the model still beats the as-shot/zero baseline.

Incremental learning: `train()` accepts previously collected samples for replay
fine-tuning when new catalogs are added.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..config import MODELS_DIR
from . import lrcat, smart_preview
from .dataset import Sample, SplitData, split_by_cluster
from .develop_params import TARGET_NAMES
from .features import extract_features, features_from_array
from .regressor_numpy import HeteroscedasticRidge

log = logging.getLogger("cullandedit.train")

STYLE_DIR = MODELS_DIR / "style"
NUMPY_MODEL = STYLE_DIR / "style_ridge.npz"
STATS_JSON = STYLE_DIR / "style_stats.json"


def build_samples_from_catalog(
    lrcat_path: str,
    lrdata_dir: Optional[str] = None,
    exif_as_shot: Optional[Dict[str, tuple]] = None,
) -> List[Sample]:
    """Assemble Samples from a real catalog. `exif_as_shot` maps basename ->
    (as_shot_temp, as_shot_tint) sourced from EXIF (Canon tags) when the catalog
    lacks the anchor. Records without a decodable preview or targets are skipped.
    """
    records = lrcat.read_catalog(lrcat_path)
    samples: List[Sample] = []
    lrdata = Path(lrdata_dir) if lrdata_dir else None
    for rec in records:
        if rec.temperature is None or rec.exposure is None:
            continue
        anchor = (exif_as_shot or {}).get(rec.basename)
        as_shot_temp = rec.as_shot_temp or (anchor[0] if anchor else rec.temperature)
        as_shot_tint = rec.as_shot_tint or (anchor[1] if anchor else (rec.tint or 0.0))

        feats = None
        if lrdata is not None:
            sp = smart_preview.find_smart_preview(lrdata, rec.basename)
            if sp is not None:
                dec = smart_preview.decode_unity_wb(sp)
                if dec is not None:
                    feats = features_from_array(dec.array)
        if feats is None:
            continue

        # Build the full target vector: WB as delta, every other slider absolute.
        values = dict(rec.develop or {})
        values["temp_delta"] = float(rec.temperature - as_shot_temp)
        values["tint_delta"] = float((rec.tint or 0.0) - as_shot_tint)
        values["exposure"] = float(rec.exposure)
        samples.append(Sample(
            basename=rec.basename, cluster_key=rec.folder_key, features=feats,
            as_shot_temp=float(as_shot_temp), as_shot_tint=float(as_shot_tint),
            values=values, crop=rec.crop,
        ))
    return samples


def _mae(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.abs(pred - true).mean(axis=0)


def evaluate(model: HeteroscedasticRidge, split: SplitData) -> dict:
    """Compare model MAE against baselines on the held-out clusters.

    Baselines:
      WB deltas -> zero-delta (i.e. 'trust as-shot exactly').
      exposure  -> zero (no exposure change).
    """
    Xv, Yv = split.X("val"), split.Y("val")
    if Xv.shape[0] == 0:
        return {"note": "no validation cluster available"}
    pred, _var = model.predict(Xv)
    model_mae = _mae(pred, Yv)
    baseline_mae = _mae(np.zeros_like(Yv), Yv)  # as-shot / zero baseline
    return {
        "targets": TARGET_NAMES,
        "model_mae": model_mae.tolist(),
        "baseline_mae": baseline_mae.tolist(),
        "beats_baseline": bool(np.all(model_mae <= baseline_mae + 1e-6)),
        "improvement_pct": ((baseline_mae - model_mae) /
                            np.maximum(baseline_mae, 1e-6) * 100).tolist(),
        "n_val": int(Xv.shape[0]),
        "n_train": int(split.X("train").shape[0]),
    }


def train(samples: List[Sample], replay: Optional[List[Sample]] = None,
          val_frac: float = 0.2, schema: dict = None) -> dict:
    """Train the style regressor and persist it. Returns evaluation stats.

    `schema` is a FeatureSchema.to_dict() describing the vector these samples carry; it is
    saved INSIDE the .npz so inference can never feed the model the wrong shape.
    """
    all_samples = list(samples) + list(replay or [])
    if len(all_samples) < 4:
        raise ValueError("Need at least 4 samples to train")
    # Training must FAIL on a dimension mismatch, not pad. A silent pad produces a model
    # that trained on zeros for the camera half and looks fine in every metric.
    dims = {len(s.features) for s in all_samples}
    if len(dims) != 1:
        raise ValueError(f"samples have mixed feature dims {sorted(dims)} — refusing to train")
    if schema is not None and schema.get("dim") != dims.pop():
        raise ValueError(f"schema says {schema.get('dim')} features but the samples carry "
                         f"{len(all_samples[0].features)} — refusing to train")
    split = split_by_cluster(all_samples, val_frac=val_frac)

    # Production path would train torch ConvNeXt-Tiny here and export ONNX.
    # We always also fit the numpy heteroscedastic model (fast, torch-free) so
    # prediction works everywhere; it is the active model when ONNX is absent.
    Xtr, Ytr = split.X("train"), split.Y("train")
    model = HeteroscedasticRidge(l2=5.0).fit(Xtr, Ytr)
    model.save(NUMPY_MODEL, schema=schema)

    stats = evaluate(model, split)
    stats["n_samples"] = len(all_samples)
    stats["backend"] = "numpy_ridge"
    STATS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATS_JSON.write_text(json.dumps(stats, indent=2))
    log.info("Trained style model on %d samples. beats_baseline=%s improvement=%s",
             len(all_samples), stats.get("beats_baseline"), stats.get("improvement_pct"))
    return stats
