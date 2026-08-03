"""wb_x10 benchmark vs WB V4 (spec §10, §12) — THE measurement that gates production.

Protocol (identical split math to V4's held-out eval, so the comparison is fair):
  * train wb_x10 on the TRAIN catalogs, hold out the TEST catalog(s) entirely,
  * score with the same `wb_metrics` (median Kelvin / tint, within-K),
  * compare the held-out temp median to V4's benchmark number.

The result object states plainly whether wb_x10 BEAT V4. Project law: wb_x10 must NOT be wired as
production WB unless `beats_v4` is True. This module trains and measures; it never enables anything.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..config import X10Config
from ..dataset.preprocessing import build_dataset
from ..training.metrics import format_metrics, wb_metrics
from ..training.trainer import X10Model
from .stratified import format_stratified, grouped_split, stratified_metrics

log = logging.getLogger("wb_x10.benchmark")

# WB V4's shipping held-out benchmark (temp median, Kelvin). The bar wb_x10 must clear.
# Sourced from the V4 production run; override via run_benchmark(v4_temp_median=...).
V4_TEMP_MEDIAN_K = 325.0


@dataclass
class BenchmarkResult:
    n_train: int
    n_test: int
    x10_temp_median: float
    x10_tint_median: float
    x10_within: Dict[int, float]
    v4_temp_median: float
    beats_v4: bool
    delta_k: float                       # v4 - x10 (positive = wb_x10 is better)
    metrics: Dict

    def report(self) -> str:
        verdict = ("✅ wb_x10 BEATS V4" if self.beats_v4 else "❌ wb_x10 does NOT beat V4")
        return (f"{format_metrics(self.metrics, label='wb_x10 · held-out')}\n"
                f"  V4 benchmark temp median {self.v4_temp_median:.0f} K\n"
                f"  {verdict} by {self.delta_k:+.0f} K "
                f"(train={self.n_train}, test={self.n_test})")


def run_benchmark(train_catalogs: Sequence[str], test_catalogs: Sequence[str],
                  cfg: Optional[X10Config] = None, limit: Optional[int] = None,
                  test_limit: Optional[int] = None, device: str = "auto",
                  out_dir: Optional[Path] = None,
                  v4_temp_median: float = V4_TEMP_MEDIAN_K,
                  progress_cb=None, sample_per_catalog: Optional[int] = None) -> BenchmarkResult:
    cfg = cfg or X10Config()
    log.info("wb_x10 benchmark: building TRAIN dataset (%d catalog(s))%s", len(train_catalogs),
             f" [FAST subsample {sample_per_catalog}/cat]" if sample_per_catalog else "")
    train_ds = build_dataset(train_catalogs, cfg, limit=limit, device=device,
                             progress_cb=progress_cb, sample_per_catalog=sample_per_catalog)
    if len(train_ds.samples) < 32:
        raise RuntimeError(f"too few training samples decoded ({len(train_ds.samples)}) — "
                           "check catalog paths / smart previews")

    log.info("wb_x10 benchmark: building held-out TEST dataset")
    test_ds = build_dataset(test_catalogs, cfg, limit=test_limit, device=device,
                            progress_cb=progress_cb, sample_per_catalog=sample_per_catalog)
    if not test_ds.samples:
        raise RuntimeError("no test samples decoded — check test catalog paths")

    # train/val split of the TRAIN set (test catalog is never seen). SHOOT-LEVEL (grouped on
    # cluster_key): a random frame split leaks illuminant/WB into val — see evaluation.stratified.
    tr, val = grouped_split(train_ds.samples, val_frac=cfg.train.val_frac, seed=cfg.train.seed)

    # cameras must cover both train and held-out bodies so unseen cams map to the generic slot
    cams = sorted(set(train_ds.cameras) | set(test_ds.cameras))
    model = X10Model(cfg, train_ds.feature_dims, cams)
    log.info("wb_x10 benchmark: training on %d frames (val %d)", len(tr), len(val))
    model.fit(tr, val, log_dir=out_dir)

    pred = model.predict(test_ds.samples)                # temp_delta, tint, confidence
    true = np.array([[s.temp_delta, s.tint_delta] for s in test_ds.samples])
    m = wb_metrics(pred[:, 0], true[:, 0], pred[:, 1], true[:, 1])

    # Mean-collapse check (the spec's shrinkage gate): std(pred)/std(target). A good MAE with
    # shrinkage < 0.6 is the "outdoor blue / indoor warm" failure. Logged, never silently ignored.
    try:
        import torch
        from wb_loss import shrinkage_ratio
        m["shrinkage"] = shrinkage_ratio(torch.from_numpy(pred[:, :2].astype(np.float32)),
                                         torch.from_numpy(true.astype(np.float32)))
        log.info("wb_x10 shrinkage temp=%.3f tint=%.3f (>=0.85 healthy, <0.60 collapsed)",
                 m["shrinkage"]["shrinkage_temp"], m["shrinkage"]["shrinkage_tint"])
    except Exception as e:                               # noqa: BLE001 — metric must never break a run
        log.warning("shrinkage metric unavailable: %s", e)

    # V7 stratified gate (permanent) — per-stratum SIGNED mean error + baselines on the held-out
    # set. Signed, because magnitude alone cannot see the indoor/outdoor sign flip. Predict-mean
    # uses the TRAIN mean delta (never the test mean, which would leak).
    train_mean_delta = float(np.mean([s.temp_delta for s in tr])) if tr else 0.0
    v7 = stratified_metrics(pred[:, 0], true[:, 0],
                            [s.as_shot_temp for s in test_ds.samples], train_mean_delta)
    m["stratified"] = v7.as_dict
    log.info("\n%s", format_stratified(v7, label="held-out"))

    beats = m["temp_median"] < v4_temp_median
    res = BenchmarkResult(
        n_train=len(tr), n_test=len(test_ds.samples),
        x10_temp_median=m["temp_median"], x10_tint_median=m["tint_median"],
        x10_within={int(k): v for k, v in m["within"].items()},
        v4_temp_median=v4_temp_median, beats_v4=bool(beats),
        delta_k=float(v4_temp_median - m["temp_median"]), metrics=m)

    if out_dir:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "benchmark.json").write_text(json.dumps(
            {**asdict(res), "beats_v4": res.beats_v4}, indent=2, default=float))
        model.save(out_dir / "wb_x10")
    log.info("\n%s", res.report())
    return res


def compare_to_v4(x10_temp_median: float, v4_temp_median: float = V4_TEMP_MEDIAN_K) -> Dict:
    """Pure comparison helper — no training. Used by the admin panel to show the gate state."""
    beats = x10_temp_median < v4_temp_median
    return {"x10_temp_median": float(x10_temp_median), "v4_temp_median": float(v4_temp_median),
            "beats_v4": bool(beats), "delta_k": float(v4_temp_median - x10_temp_median),
            "production_allowed": bool(beats)}
