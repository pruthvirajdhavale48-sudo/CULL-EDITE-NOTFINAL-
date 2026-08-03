"""Preprocessing (spec §8 fusion input) — build the per-frame MODALITY dict + WB label.

Reuses the shipping decode/anchor (app.wb.v4.dataset / admin_train) so wb_x10 trains on exactly
the frames V4 does, then adds the DINOv2 + SigLIP2 embeddings and the illuminant/skin/metadata
features. WB target follows the settled convention: temp = photographer_temp - as_shot_temp
(delta), tint absolute — so wb_x10 is directly comparable to V4 on the same benchmark.

Heavy step (DINOv2 + SigLIP2 per frame) is chunked + batched; embeddings are the cost, so a
subsample trains in minutes for the A/B, the full set overnight.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..config import X10Config
from ..models.dinov2 import DINOv2Features
from ..models.illuminant import IlluminantEstimator
from ..models.siglip2 import SigLIP2Features


@dataclass
class X10Sample:
    feats: Dict[str, np.ndarray]           # dinov2, siglip2, metadata, skin, illuminant
    mask: Dict[str, float]                 # 1 = modality present
    camera: Optional[str]
    temp_delta: float
    tint_delta: float
    as_shot_temp: float
    cluster_key: str


@dataclass
class X10Dataset:
    samples: List[X10Sample]
    feature_dims: Dict[str, int]
    cameras: List[str]


def build_dataset(catalog_paths: Sequence[str], cfg: X10Config, limit: Optional[int] = None,
                  seed: int = 0, device: str = "auto", chunk: int = 32,
                  progress_cb=None, use_cache: bool = True, cache_dir=None,
                  sample_per_catalog: Optional[int] = None) -> X10Dataset:
    """Build the fused dataset for a set of catalogs. With `use_cache` (default on) each catalog's
    features are cached to disk after the first embed, so later runs (different held-out split,
    head A/B, etc.) reload in seconds instead of re-running DINOv2/SigLIP2. `limit` subsamples the
    combined result AFTER caching, so caches always hold the full catalog.

    `sample_per_catalog` is the FAST path: embed only N random frames per catalog. Because that is
    a partial view, it is NEVER written to the full-catalog cache (which would poison later full
    runs) — but it DOES reuse a full cache if one already exists. Use it for directional shrinkage
    / mired A/B answers in hours instead of the ~day a full 62 K embed costs."""
    from . import cache as _cache
    # A partial (subsample) embed is cached under its OWN tag so it is reusable for a fast A/B
    # (same features, different target space / head) yet never mistaken for the full catalog.
    sample_tag = f"s{sample_per_catalog}_seed{seed}" if sample_per_catalog else ""
    per_cat: List[List[X10Sample]] = []
    for cat in catalog_paths:
        cached = None
        if use_cache:
            cached = _cache.load(cat, cfg.encoder, cache_dir)                       # full cache first
            if cached is not None and sample_per_catalog and len(cached) > sample_per_catalog:
                idx = np.random.default_rng(seed).choice(len(cached), sample_per_catalog, replace=False)
                cached = [cached[i] for i in idx]
            elif cached is None and sample_per_catalog:
                cached = _cache.load(cat, cfg.encoder, cache_dir, sample_tag)       # then sample cache
        if cached is None:
            cached = _embed_catalog(cat, cfg, device, chunk, progress_cb,
                                    max_frames=sample_per_catalog, sample_seed=seed)
            if use_cache and cached:
                _cache.save(cat, cfg.encoder, cached, cache_dir, sample_tag)
        per_cat.append(cached)

    samples: List[X10Sample] = [s for group in per_cat for s in group]
    if limit and len(samples) > limit:
        idx = np.random.default_rng(seed).choice(len(samples), size=limit, replace=False)
        samples = [samples[i] for i in idx]

    dims = {k: int(np.asarray(samples[0].feats[k]).shape[0]) for k in samples[0].feats} if samples else {}
    cams = sorted({s.camera for s in samples if s.camera})
    return X10Dataset(samples, dims, cams)


def _embed_catalog(catalog_path: str, cfg: X10Config, device: str, chunk: int,
                   progress_cb=None, max_frames: Optional[int] = None,
                   sample_seed: int = 0) -> List["X10Sample"]:
    """Embed ONE catalog end-to-end (decode -> DINOv2/SigLIP2/skin/illuminant/metadata). The
    expensive path; called only on a cache miss. `max_frames` embeds only a random subsample
    (fast, partial — the caller must not cache it)."""
    import cv2
    from app.ingest.smart_preview_source import decode_to_jpeg
    from app.training.admin_train import (NEUTRAL_TEMP, NEUTRAL_TINT, _as_shot_anchor,
                                          _gather_jobs, _meta_of)
    from app.wb.v4.dataset import _face_boxes
    from app.wb.v4.feature_extractor import face_features
    from .metadata import read_metadata

    jobs = _gather_jobs([catalog_path])
    if max_frames and len(jobs) > max_frames:
        idx = np.random.default_rng(sample_seed).choice(len(jobs), max_frames, replace=False)
        jobs = [jobs[i] for i in idx]

    dino = DINOv2Features(cfg.encoder.dinov2_id, device) if cfg.encoder.use_dinov2 else None
    sig = SigLIP2Features(cfg.encoder.siglip2_id, device) if cfg.encoder.use_siglip2 else None
    illum = IlluminantEstimator(device)

    def _decode(job):
        rec, sp = job
        try:
            with TemporaryDirectory() as td:
                out = Path(td) / f"{rec.basename}.jpg"
                if not decode_to_jpeg(sp, out, max_px=cfg.encoder.image_size):
                    return None
                bgr = cv2.imread(str(out))
            if bgr is None:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:                                    # noqa: BLE001
            return None
        ast = rec.as_shot_temp
        if ast is None:
            a = _as_shot_anchor(sp); ast = a[0] if a else NEUTRAL_TEMP
        ast = float(ast)
        ast_tint = float(rec.as_shot_tint if rec.as_shot_tint is not None else NEUTRAL_TINT)
        boxes = _face_boxes(rgb, 0.6)
        skin, _ = face_features(rgb.astype(np.float32) / 255.0, boxes)
        meta = read_metadata({"Model": getattr(rec, "camera", None), "iso": rec.iso,
                              "aperture": rec.aperture, "shutter": rec.shutter,
                              "focal": rec.focal, "as_shot_temp_k": ast,
                              "as_shot_tint": ast_tint})
        il = illum.estimate(rgb, ast).features
        # WB target convention (matches V4): temp = photographer − as-shot (DELTA); tint ABSOLUTE.
        return dict(rgb=rgb, camera=getattr(rec, "camera", None),
                    temp_delta=float(rec.temperature - ast),
                    tint_delta=float(rec.tint or 0.0), as_shot_temp=ast,
                    cluster=rec.folder_key, skin=skin, meta=meta.vector, illum=il)

    samples: List[X10Sample] = []
    total = len(jobs); done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for start in range(0, total, chunk):
            decoded = [d for d in ex.map(_decode, jobs[start:start + chunk]) if d is not None]
            if not decoded:
                done += chunk; continue
            rgbs = [d["rgb"] for d in decoded]
            dv = dino.embed(rgbs) if (dino and dino.available) else None
            sv = sig.embed(rgbs) if (sig and sig.available) else None
            for i, d in enumerate(decoded):
                feats = {"metadata": d["meta"].astype(np.float32),
                         "skin": np.asarray(d["skin"], np.float32),
                         "illuminant": np.asarray(d["illum"], np.float32)}
                mask = {"metadata": 1.0, "skin": 1.0 if any(d["skin"]) else 0.0, "illuminant": 1.0}
                feats["dinov2"] = dv[i] if dv is not None else np.zeros(dino.dim if dino else 1024, np.float32)
                mask["dinov2"] = 1.0 if dv is not None else 0.0
                feats["siglip2"] = sv[i] if sv is not None else np.zeros(sig.dim if sig else 10, np.float32)
                mask["siglip2"] = 1.0 if sv is not None else 0.0
                samples.append(X10Sample(feats, mask, d["camera"], d["temp_delta"],
                                         d["tint_delta"], d["as_shot_temp"], d["cluster"]))
            done += chunk
            if progress_cb:
                progress_cb(min(done, total), total)
    return samples
