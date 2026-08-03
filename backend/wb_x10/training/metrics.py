"""WB metrics (spec §10) — median Kelvin/tint error + within-K accuracy. Reuses V4's metric code
so wb_x10 is scored by IDENTICAL math against V4's benchmark."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

WITHIN_K = (50, 100, 200, 400, 800)


def wb_metrics(temp_pred: Sequence[float], temp_true: Sequence[float],
               tint_pred: Sequence[float], tint_true: Sequence[float]) -> Dict:
    tp, tt = np.asarray(temp_pred, float), np.asarray(temp_true, float)
    np_, nt = np.asarray(tint_pred, float), np.asarray(tint_true, float)
    tae = np.abs(tp - tt)
    return {
        "n": len(tt),
        "temp_median": float(np.median(tae)),
        "temp_p90": float(np.percentile(tae, 90)),
        "tint_median": float(np.median(np.abs(np_ - nt))),
        "within": {k: float((tae <= k).mean()) for k in WITHIN_K},
    }


def format_metrics(m: Dict, label: str = "") -> str:
    w = "  ".join(f"±{k}K {100*m['within'][k]:4.1f}%" for k in WITHIN_K)
    return (f"── {label} (n={m['n']}) ──\n"
            f"  temp median {m['temp_median']:.0f} K  p90 {m['temp_p90']:.0f} K   "
            f"tint median {m['tint_median']:.2f}\n  within  {w}")
