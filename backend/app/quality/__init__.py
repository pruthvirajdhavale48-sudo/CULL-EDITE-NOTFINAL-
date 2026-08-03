"""Image-quality evaluation (spec point 3) — a GATE on predicted edits, never a slider predictor.

    from app.quality import evaluate
    report = evaluate(rendered_rgb)          # -> QualityReport
    if report.verdict == "reject": ...        # back off / refine the edit

Uses fast classical metrics always (exposure, blur, clipping, saturation) and, when the optional
MANIQA/MUSIQ/NIMA weights are installed AND enabled (see app.upgrade), adds learned aesthetic/
technical scores. It ONLY evaluates output quality — it does not and must not predict any Lightroom
control.
"""
from .evaluator import QualityReport, evaluate

__all__ = ["evaluate", "QualityReport"]
