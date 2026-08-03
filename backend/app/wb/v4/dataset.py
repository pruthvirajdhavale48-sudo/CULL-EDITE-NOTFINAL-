"""V4 dataset assembly (Task 3, data side).

Decodes each Smart Preview to pixels, runs the modular `FeatureExtractor`, and pairs the
resulting vector with the WB target. It REUSES the shipping decode/anchor code
(`admin_train._gather_jobs`, `decode_to_jpeg`, `_as_shot_anchor`) so V4 sees exactly the
pixels and the as-shot anchor the production V2 pipeline sees — the two are directly
comparable on the same split.

Targets follow the settled convention (see admin_train): `temp_delta = photographer_temp -
as_shot_temp`; `tint_delta` is absolute (anchor 0). Splitting is leakage-safe BY SHOOT
CLUSTER (folder_key), never per-frame.
"""
from __future__ import annotations

import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...training.admin_train import (NEUTRAL_TEMP, NEUTRAL_TINT, _as_shot_anchor,
                                     _build_registries, _gather_jobs, _meta_of)
from ...training.camera import CameraRegistry, LensRegistry
from .config import FeatureConfig
from .feature_extractor import FeatureExtractor

_DECODE_WORKERS = 6


# --------------------------------------------------------------------------------------- #
# Thread-local YuNet — created once per worker thread. FaceDetectorYN is a stateful C++
# object (setInputSize mutates it), so sharing one across threads would race; a per-thread
# instance is the cheap, correct fix. Absent weights -> face detection simply returns none
# and the face group emits its zero row.
# --------------------------------------------------------------------------------------- #
_tls = threading.local()


def _detector():
    det = getattr(_tls, "yunet", None)
    if det is not None:
        return det if det != "missing" else None
    try:
        import cv2
        from ... import model_zoo
        path = model_zoo.path_for("yunet")
        if path is None or not Path(path).is_file():
            _tls.yunet = "missing"
            return None
        _tls.yunet = cv2.FaceDetectorYN_create(str(path), "", (0, 0), 0.6, 0.3, 5000)
        return _tls.yunet
    except Exception:                                    # noqa: BLE001
        _tls.yunet = "missing"
        return None


def _face_boxes(rgb: np.ndarray, score: float) -> List[Tuple[int, int, int, int]]:
    det = _detector()
    if det is None:
        return []
    try:
        import cv2
        h, w = rgb.shape[:2]
        det.setInputSize((w, h))
        det.setScoreThreshold(float(score))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        n, faces = det.detect(bgr)
        if faces is None:
            return []
        return [tuple(int(v) for v in f[:4]) for f in faces]
    except Exception:                                    # noqa: BLE001
        return []


# --------------------------------------------------------------------------------------- #
@dataclass
class V4Sample:
    features: np.ndarray
    temp_delta: float
    tint_delta: float
    cluster_key: str
    camera: Optional[str]
    as_shot_temp: float
    as_shot_tint: float
    basename: str
    # Optional V2 vector (48-dim image stats + camera one-hot + scalars) computed from the
    # SAME decoded preview. Present only when build_dataset is asked for it, so the V4-vs-V2
    # comparison can be made airtight on one identical split instead of across two runs.
    v2_features: Optional[np.ndarray] = None
    # Minimal EXIF for the scene classifier (end-to-end measurement replays the resolver's
    # scene-prior clamp). Keys match app.wb.scene_classifier: as_shot_temp_k/iso/aperture/…
    exif: Optional[dict] = None


@dataclass
class V4Dataset:
    samples: List[V4Sample]
    feature_names: List[str]
    cfg: FeatureConfig
    cam_reg: CameraRegistry
    lens_reg: LensRegistry

    def __len__(self) -> int:
        return len(self.samples)

    def X(self, rows: Optional[Sequence[V4Sample]] = None) -> np.ndarray:
        rows = self.samples if rows is None else rows
        return (np.stack([s.features for s in rows]) if rows
                else np.zeros((0, len(self.feature_names)), np.float32))

    def V2X(self, rows: Optional[Sequence[V4Sample]] = None) -> Optional[np.ndarray]:
        """The V2 feature matrix for the same rows, or None if it was not computed."""
        rows = self.samples if rows is None else rows
        if not rows or rows[0].v2_features is None:
            return None
        return np.stack([s.v2_features for s in rows])

    def Y(self, rows: Optional[Sequence[V4Sample]] = None) -> np.ndarray:
        rows = self.samples if rows is None else rows
        return (np.array([[s.temp_delta, s.tint_delta] for s in rows], np.float32)
                if rows else np.zeros((0, 2), np.float32))

    def cameras(self, rows: Optional[Sequence[V4Sample]] = None) -> List[str]:
        rows = self.samples if rows is None else rows
        return [s.camera or "unknown" for s in rows]

    def as_shot_temps(self, rows: Optional[Sequence[V4Sample]] = None) -> List[float]:
        rows = self.samples if rows is None else rows
        return [s.as_shot_temp for s in rows]

    def split_by_cluster(self, val_frac: float, seed: int
                         ) -> Tuple[List[V4Sample], List[V4Sample]]:
        """Leakage-safe split: whole shoots go to train OR val, never both."""
        clusters: Dict[str, List[V4Sample]] = {}
        for s in self.samples:
            clusters.setdefault(s.cluster_key, []).append(s)
        keys = sorted(clusters)
        rng = random.Random(seed)
        rng.shuffle(keys)
        n_val = max(1, int(round(len(keys) * val_frac))) if len(keys) > 1 else 0
        val_keys = set(keys[:n_val])
        train = [s for k in keys if k not in val_keys for s in clusters[k]]
        val = [s for k in keys if k in val_keys for s in clusters[k]]
        return train, val


def _subsample(jobs, n: Optional[int], seed: int = 0):
    if not n or len(jobs) <= n:
        return jobs
    idx = np.random.default_rng(seed).choice(len(jobs), size=n, replace=False)
    return [jobs[i] for i in idx]


def build_dataset(catalog_paths: List[str], cfg: FeatureConfig,
                  cam_reg: Optional[CameraRegistry] = None,
                  lens_reg: Optional[LensRegistry] = None,
                  limit: Optional[int] = None, seed: int = 0,
                  v2_schema=None, progress_cb=None) -> V4Dataset:
    """Decode + featurise every usable frame across `catalog_paths`.

    `cam_reg`/`lens_reg`: pass the TRAINING registries when building a held-out set, so a body
    only seen at test time encodes to all-zeros ("unknown") rather than claiming a train slot.
    `v2_schema`: an optional `FeatureSchema` (V2); when given, the legacy 48-dim+camera vector
    is computed from the SAME preview and stored on each sample for an airtight V2-vs-V4 A/B.
    """
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryDirectory

    from ...ingest.smart_preview_source import decode_to_jpeg
    from ...training.features import features_from_array

    jobs = _subsample(_gather_jobs(catalog_paths), limit, seed=seed)
    if cam_reg is None or lens_reg is None:
        cam_reg, lens_reg = _build_registries(jobs)
    extractor = FeatureExtractor(cfg, cam_reg, lens_reg)

    def _one(idx_job):
        i, (rec, sp) = idx_job
        try:
            import cv2
            with TemporaryDirectory() as td:
                out = Path(td) / f"{rec.basename}.jpg"
                if not decode_to_jpeg(sp, out, max_px=cfg.preview_px):
                    return i, None
                bgr = cv2.imread(str(out))
                if bgr is None:
                    return i, None
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            boxes = _face_boxes(rgb, cfg.face_score) if cfg.groups.use_faces or cfg.groups.use_scene_brightness else []
            vec, _ = extractor.extract(rgb, _meta_of(rec), boxes)
            v2vec = None
            if v2_schema is not None:
                base48 = features_from_array(rgb.astype(np.float32) / 255.0)
                v2vec = v2_schema.extend(base48, _meta_of(rec))

            as_shot_temp = rec.as_shot_temp
            if as_shot_temp is None:
                anchor = _as_shot_anchor(sp)
                as_shot_temp = anchor[0] if anchor else None
            if as_shot_temp is None:
                as_shot_temp = NEUTRAL_TEMP
            as_shot_tint = rec.as_shot_tint if rec.as_shot_tint is not None else NEUTRAL_TINT
            return i, V4Sample(
                features=vec,
                temp_delta=float(rec.temperature - as_shot_temp),
                tint_delta=float((rec.tint or 0.0) - as_shot_tint),
                cluster_key=rec.folder_key,
                camera=getattr(rec, "camera", None),
                as_shot_temp=float(as_shot_temp), as_shot_tint=float(as_shot_tint),
                basename=rec.basename, v2_features=v2vec,
                exif={"as_shot_temp_k": rec.as_shot_temp if rec.as_shot_temp is not None else as_shot_temp,
                      "iso": getattr(rec, "iso", None), "aperture": getattr(rec, "aperture", None),
                      "shutter": getattr(rec, "shutter", None), "flash": None,
                      "capture_time": None, "capture_epoch": None},
            )
        except Exception:                                # noqa: BLE001 — one bad frame never kills a run
            return i, None

    out: Dict[int, V4Sample] = {}
    total = len(jobs)
    with ThreadPoolExecutor(max_workers=_DECODE_WORKERS) as ex:
        done = 0
        for i, s in ex.map(_one, enumerate(jobs)):
            if s is not None:
                out[i] = s
            done += 1
            if progress_cb and (done % 50 == 0 or done == total):
                progress_cb(done, total)

    samples = [out[i] for i in sorted(out)]
    names = extractor.feature_names()
    return V4Dataset(samples=samples, feature_names=names, cfg=cfg,
                     cam_reg=cam_reg, lens_reg=lens_reg)
