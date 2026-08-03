"""Benchmark the editor against the photographer's own edits on a held-out set.

Reports the full metric suite (MAE/RMSE/R²/slider-accuracy/colour/histogram) for the editor
AND for a mean-predictor baseline (the "apply the average recipe to everything" floor). The
editor must beat that floor — and, once weights + a matched Imagen/Aftershoot export exist, the
same harness compares against those. Project law: no success is claimed without this number.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..training.metrics import compute_metrics, format_metrics


def benchmark(model, held_samples: List, train_mean: Optional[np.ndarray] = None) -> Dict:
    names = model.target_names
    y_true = np.stack([s.label for s in held_samples]).astype(np.float64)

    pred = model.predict_samples(held_samples).astype(np.float64)
    editor_m = compute_metrics(pred, y_true, names)

    if train_mean is None:
        train_mean = y_true.mean(axis=0)
    base_pred = np.tile(train_mean, (len(held_samples), 1))
    base_m = compute_metrics(base_pred, y_true, names)

    # Verdict on MAE + slider-accuracy (robust); R² is reported but not gated on (it is fragile
    # on small held sets full of near-constant sliders).
    beats = bool(editor_m.mae < base_m.mae and
                 editor_m.slider_accuracy >= base_m.slider_accuracy)
    return {"n": len(held_samples), "targets": len(names),
            "editor": editor_m.to_dict(), "mean_baseline": base_m.to_dict(),
            "beats_baseline": beats,
            "_editor_obj": editor_m, "_base_obj": base_m}


def format_benchmark(report: Dict) -> str:
    L = [f"══ EDIT BENCHMARK — held-out (n={report['n']}, {report['targets']} sliders) ══",
         format_metrics(report["_editor_obj"], "EDITOR"),
         format_metrics(report["_base_obj"], "mean-baseline"),
         ""]
    e, b = report["editor"], report["mean_baseline"]
    verdict = ("✅ editor beats the mean-recipe baseline"
               if report["beats_baseline"] else
               "❌ editor does NOT beat the mean baseline — do not ship; investigate")
    L.append(f"  MAE {b['mae']:.3f} → {e['mae']:.3f}   R² {b['r2']:.3f} → {e['r2']:.3f}"
             f"   slider-acc {100*b['slider_accuracy']:.1f}% → {100*e['slider_accuracy']:.1f}%")
    L.append("  " + verdict)
    return "\n".join(L)


def save_report(report: Dict, path: Path) -> None:
    clean = {k: v for k, v in report.items() if not k.startswith("_")}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean, indent=2))
