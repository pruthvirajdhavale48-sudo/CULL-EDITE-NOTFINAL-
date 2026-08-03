"""Build EditSamples from catalogs, with chunked BATCH embedding and a disk cache.

The visual embedding (DINOv2+SigLIP2) is the expensive part, so frames are processed in
chunks: a chunk is decoded (threaded), then embedded as ONE batch (spec: batch inference), and
each embedding is cached to disk keyed by catalog+basename. A re-run reads the cache and skips
the backbones entirely. Tabular features + labels are cheap and always recomputed.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import EditorConfig
from ..features.assembler import FeatureAssembler
from .labels import TARGET_NAMES, develop_label


@dataclass
class EditSample:
    tabular: np.ndarray
    label: np.ndarray                       # (n_targets,)
    photog_id: int
    cluster_key: str
    basename: str
    as_shot_temp: float
    as_shot_tint: float
    visual: Optional[np.ndarray] = None     # (visual_dim,) or None when no backbone


@dataclass
class EditDataset:
    samples: List[EditSample]
    tabular_names: List[str]
    target_names: List[str]
    visual_dim: int
    photographers: List[str]                # index == photog_id
    cam_reg: object
    lens_reg: object

    def __len__(self):
        return len(self.samples)

    def split_by_cluster(self, val_frac: float, seed: int
                         ) -> Tuple[List[EditSample], List[EditSample]]:
        clusters: Dict[str, List[EditSample]] = {}
        for s in self.samples:
            clusters.setdefault(s.cluster_key, []).append(s)
        keys = sorted(clusters)
        random.Random(seed).shuffle(keys)
        n_val = max(1, int(round(len(keys) * val_frac))) if len(keys) > 1 else 0
        val = set(keys[:n_val])
        return ([s for k in keys if k not in val for s in clusters[k]],
                [s for k in keys if k in val for s in clusters[k]])


class _EmbCache:
    """Per-image visual-embedding cache (npy files under a keyed dir)."""
    def __init__(self, root: Optional[Path], tag: str):
        self.dir = (Path(root) / tag) if root else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Optional[Path]:
        if not self.dir:
            return None
        return self.dir / (hashlib.md5(key.encode()).hexdigest() + ".npy")

    def get(self, key: str) -> Optional[np.ndarray]:
        p = self._p(key)
        if p and p.is_file():
            try:
                return np.load(p)
            except Exception:                            # noqa: BLE001
                return None
        return None

    def put(self, key: str, arr: np.ndarray) -> None:
        p = self._p(key)
        if p is not None and arr is not None:
            try:
                np.save(p, arr.astype(np.float32))
            except Exception:                            # noqa: BLE001
                pass


def _subsample(jobs, n, seed=0):
    if not n or len(jobs) <= n:
        return jobs
    idx = np.random.default_rng(seed).choice(len(jobs), size=n, replace=False)
    return [jobs[i] for i in idx]


def build_dataset(catalog_paths: Sequence[str], cfg: EditorConfig,
                  cam_reg=None, lens_reg=None, limit: Optional[int] = None,
                  seed: int = 0, cache_dir: Optional[Path] = None,
                  chunk: int = 48, progress_cb=None, device: str = "auto") -> EditDataset:
    """Decode + featurise + label every usable frame across `catalog_paths`.

    Photographer id = index of the catalog the frame came from, so the style encoder can learn
    one latent per photographer. `cache_dir` persists visual embeddings between runs.
    """
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryDirectory

    import cv2

    from app.ingest.smart_preview_source import decode_to_jpeg
    from app.training.admin_train import (NEUTRAL_TEMP, NEUTRAL_TINT, _as_shot_anchor,
                                          _build_registries, _gather_jobs, _meta_of)

    # Gather jobs per catalog, tagging each with its photographer id.
    all_jobs: List[tuple] = []
    photographers: List[str] = []
    for pid, cat in enumerate(catalog_paths):
        photographers.append(Path(cat).stem)
        for rec, sp in _gather_jobs([cat]):
            all_jobs.append((pid, rec, sp))
    all_jobs = _subsample(all_jobs, limit, seed=seed)
    if cam_reg is None or lens_reg is None:
        cam_reg, lens_reg = _build_registries([(r, s) for _, r, s in all_jobs])

    from ..config import HF_CACHE
    assembler = FeatureAssembler(cfg.encoder, cfg.features, cam_reg, lens_reg,
                                 cache_dir=HF_CACHE, device=device)
    visual_dim = assembler.visual_dim()
    emb_cache = _EmbCache(cache_dir, "emb")

    def _decode(job):
        pid, rec, sp = job
        try:
            with TemporaryDirectory() as td:
                out = Path(td) / f"{rec.basename}.jpg"
                if not decode_to_jpeg(sp, out, max_px=cfg.encoder.image_size * 2):
                    return None
                bgr = cv2.imread(str(out))
            if bgr is None:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:                                # noqa: BLE001
            return None
        as_shot_temp = rec.as_shot_temp
        if as_shot_temp is None:
            a = _as_shot_anchor(sp)
            as_shot_temp = a[0] if a else NEUTRAL_TEMP
        as_shot_tint = rec.as_shot_tint if rec.as_shot_tint is not None else NEUTRAL_TINT
        tab, _ = assembler.tabular.extract(rgb, _meta_of(rec))
        label = develop_label(rec, float(as_shot_temp), float(as_shot_tint))
        key = f"{photographers[pid]}/{rec.basename}"
        return dict(pid=pid, rec=rec, rgb=rgb, tab=tab, label=label, key=key,
                    cluster=rec.folder_key, basename=rec.basename,
                    as_shot_temp=float(as_shot_temp), as_shot_tint=float(as_shot_tint))

    samples: List[EditSample] = []
    total = len(all_jobs)
    done = 0
    tab_names = assembler.tabular.feature_names()
    with ThreadPoolExecutor(max_workers=6) as ex:
        for start in range(0, total, chunk):
            batch_jobs = all_jobs[start:start + chunk]
            decoded = [d for d in ex.map(_decode, batch_jobs) if d is not None]
            # Which need a fresh embedding (cache miss)?
            need, need_imgs = [], []
            embs: Dict[int, Optional[np.ndarray]] = {}
            for i, d in enumerate(decoded):
                cached = emb_cache.get(d["key"]) if visual_dim else None
                if cached is not None or not visual_dim:
                    embs[i] = cached
                else:
                    need.append(i); need_imgs.append(d["rgb"])
            if need_imgs:
                batch_emb = assembler.visual(need_imgs)      # ONE batch through the backbones
                for j, i in enumerate(need):
                    e = None if batch_emb is None else batch_emb[j]
                    embs[i] = e
                    if e is not None:
                        emb_cache.put(decoded[i]["key"], e)
            for i, d in enumerate(decoded):
                samples.append(EditSample(
                    tabular=d["tab"], label=d["label"], photog_id=d["pid"],
                    cluster_key=d["cluster"], basename=d["basename"],
                    as_shot_temp=d["as_shot_temp"], as_shot_tint=d["as_shot_tint"],
                    visual=embs.get(i)))
            done += len(batch_jobs)
            if progress_cb:
                progress_cb(done, total)

    return EditDataset(samples=samples, tabular_names=tab_names, target_names=list(TARGET_NAMES),
                       visual_dim=visual_dim, photographers=photographers,
                       cam_reg=cam_reg, lens_reg=lens_reg)
