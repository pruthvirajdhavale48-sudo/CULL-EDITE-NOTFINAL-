"""Permanent WB evaluation harness — shoot-level grouped split + V7 stratified gate.

This replaces the throwaway V7 scripts. Two jobs, both invoked on every benchmark run:

1. `grouped_split` — split TRAIN into train/val by SHOOT (cluster_key), never by frame. Frames from
   one shoot share a venue + light + WB target within tens of Kelvin; a random frame split leaks
   that into validation. Whole shoots go to one side. Overlap is an ASSERTION, not a warning.

2. `stratified_metrics` (the V7 gate) — per-stratum SIGNED mean error (magnitude alone cannot see a
   sign flip), median-abs error, sample count, and the cross-stratum spread, next to predict-mean
   and predict-as-shot baselines. Strata come from as-shot Kelvin; a missing reading falls in
   `mixed` with `has_exif_wb=0` (never dropped, never imputed).

NO model, loss, or target_space logic lives here — this is evaluation only.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("wb_x10.stratified")

# The one place the stratum thresholds live. No inline literals elsewhere. Bounds are in Kelvin of
# the AS-SHOT color temperature: warm/tungsten interiors run cool-Kelvin, open daylight runs high.
STRATUM_BOUNDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "indoor":  (None,   4200.0),   # K_asshot < 4200
    "mixed":   (4200.0, 5200.0),   # 4200 <= K_asshot < 5200  (also the missing-EXIF bucket)
    "outdoor": (5200.0, None),     # K_asshot >= 5200
}
STRATA: Tuple[str, ...] = ("indoor", "mixed", "outdoor")


def classify_stratum(as_shot_temp: Optional[float], has_exif_wb: bool = True) -> str:
    """As-shot Kelvin -> stratum. Missing/absent reading -> `mixed` (never dropped, never imputed)."""
    if not has_exif_wb or as_shot_temp is None or not np.isfinite(as_shot_temp):
        return "mixed"
    k = float(as_shot_temp)
    if k < STRATUM_BOUNDS["indoor"][1]:
        return "indoor"
    if k < STRATUM_BOUNDS["mixed"][1]:
        return "mixed"
    return "outdoor"


# --------------------------------------------------------------------------- shoot-level split ---

class SplitLeakError(AssertionError):
    """Raised when a shoot (cluster_key) would appear in BOTH train and val — the leak this
    harness exists to prevent."""


def grouped_split(samples: Sequence, val_frac: float, seed: int,
                  group_key: Callable[[object], str] = lambda s: s.cluster_key
                  ) -> Tuple[List, List]:
    """Split `samples` into (train, val) by SHOOT. Whole groups go to one side. Deterministic under
    `seed`. Raises SplitLeakError if any group ends up on both sides (it never should — this is the
    guard the task requires to be an exception, not a comment)."""
    groups: Dict[str, List] = {}
    for s in samples:
        groups.setdefault(str(group_key(s)), []).append(s)
    keys = sorted(groups)                                  # stable order before the seeded shuffle
    if len(keys) < 2:
        raise SplitLeakError(
            f"only {len(keys)} distinct shoot group(s) ({keys!r}); cannot make a leak-free "
            "train/val split. Supply data spanning >=2 shoots.")

    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    target_val = max(1, int(round(len(samples) * val_frac)))
    val_keys: set = set()
    n = 0
    for k in keys:
        if n >= target_val and val_keys:                   # stop once we've filled the val quota
            break
        val_keys.add(k)
        n += len(groups[k])
    if len(val_keys) >= len(keys):                         # never take ALL groups for val
        val_keys.discard(keys[-1])

    train = [s for k in keys if k not in val_keys for s in groups[k]]
    val = [s for k in val_keys for s in groups[k]]

    assert_no_shoot_leak(train, val, group_key)            # ASSERTION, not a log line
    log.info("grouped split: %d shoots -> train %d frames / val %d frames (%d val shoots), seed=%d",
             len(keys), len(train), len(val), len(val_keys), seed)
    return train, val


def assert_no_shoot_leak(train: Sequence, val: Sequence,
                         group_key: Callable[[object], str] = lambda s: s.cluster_key) -> None:
    """Raise SplitLeakError if any shoot (cluster_key) appears in BOTH train and val. Called by
    `grouped_split`, and directly by the negative test that proves the guard fires."""
    overlap = {str(group_key(s)) for s in train} & {str(group_key(s)) for s in val}
    if overlap:
        raise SplitLeakError(f"{len(overlap)} shoot(s) in BOTH train and val: {sorted(overlap)[:5]}")


# ------------------------------------------------------------------------------ the V7 gate ------

@dataclass
class StratumRow:
    stratum: str
    n: int
    signed_mean: float          # mean(pred_delta - true_delta), K — sign is what reveals the flip
    median_abs: float           # model median |error|, K
    asshot_median_abs: float    # predict-as-shot baseline (delta=0): median|true_delta|
    mean_median_abs: float      # predict-mean baseline: median|train_mean_delta - true_delta|


@dataclass
class StratifiedResult:
    rows: List[StratumRow]
    bucket_spread: float        # max(signed_mean) - min(signed_mean) across populated strata, K
    sign_flip: bool             # any two strata with opposite-signed mean AND both |mean|>=50K
    train_mean_delta: float
    as_dict: Dict = field(default_factory=dict)


def stratified_metrics(pred_temp_delta: Sequence[float], true_temp_delta: Sequence[float],
                       as_shot_temps: Sequence[Optional[float]], train_mean_delta: float,
                       has_exif_wb: Optional[Sequence[bool]] = None) -> StratifiedResult:
    p = np.asarray(pred_temp_delta, float)
    t = np.asarray(true_temp_delta, float)
    ast = list(as_shot_temps)
    has = list(has_exif_wb) if has_exif_wb is not None else [True] * len(t)
    strat = np.array([classify_stratum(ast[i], has[i]) for i in range(len(t))])

    rows: List[StratumRow] = []
    for s in STRATA:
        m = strat == s
        if not m.any():
            continue
        err = p[m] - t[m]
        rows.append(StratumRow(
            stratum=s, n=int(m.sum()),
            signed_mean=float(err.mean()),
            median_abs=float(np.median(np.abs(err))),
            asshot_median_abs=float(np.median(np.abs(t[m]))),           # predict-as-shot = delta 0
            mean_median_abs=float(np.median(np.abs(train_mean_delta - t[m]))),
        ))
    populated = [r.signed_mean for r in rows]
    spread = float(max(populated) - min(populated)) if len(populated) >= 2 else 0.0
    # sign flip = two strata whose SIGNED means disagree in sign, both non-trivial (>=50K)
    strong = [r.signed_mean for r in rows if abs(r.signed_mean) >= 50.0]
    flip = any(a * b < 0 for i, a in enumerate(strong) for b in strong[i + 1:])
    res = StratifiedResult(rows=rows, bucket_spread=spread, sign_flip=bool(flip),
                           train_mean_delta=float(train_mean_delta))
    res.as_dict = {
        "bucket_spread_K": round(spread, 1), "sign_flip": res.sign_flip,
        "train_mean_delta_K": round(float(train_mean_delta), 1),
        "strata": {r.stratum: {"n": r.n, "signed_mean_K": round(r.signed_mean, 1),
                               "median_abs_K": round(r.median_abs, 1),
                               "baseline_asshot_median_abs_K": round(r.asshot_median_abs, 1),
                               "baseline_mean_median_abs_K": round(r.mean_median_abs, 1),
                               "beats_asshot": r.median_abs < r.asshot_median_abs,
                               "beats_mean": r.median_abs < r.mean_median_abs}
                   for r in rows},
    }
    return res


def format_stratified(res: StratifiedResult, label: str = "") -> str:
    head = f"── V7 stratified gate {label} ──  spread {res.bucket_spread:.0f} K  " \
           f"sign_flip={res.sign_flip}"
    lines = [head,
             f"  {'stratum':8s} {'n':>5s} {'signed':>8s} {'medABS':>8s} "
             f"{'as-shot':>8s} {'mean':>8s}  beats(as-shot/mean)"]
    for r in res.rows:
        lines.append(f"  {r.stratum:8s} {r.n:5d} {r.signed_mean:+8.0f} {r.median_abs:8.0f} "
                     f"{r.asshot_median_abs:8.0f} {r.mean_median_abs:8.0f}  "
                     f"{'Y' if r.median_abs < r.asshot_median_abs else 'n'}/"
                     f"{'Y' if r.median_abs < r.mean_median_abs else 'n'}")
    return "\n".join(lines)
