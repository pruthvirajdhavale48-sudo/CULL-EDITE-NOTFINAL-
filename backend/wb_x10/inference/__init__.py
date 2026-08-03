"""wb_x10 inference (spec §14). Load a trained checkpoint, predict Temperature/Tint/Confidence
for one RAW or a batch, with confidence-blend toward the camera's as-shot WB."""
from .predict import X10Predictor, PredictionResult

__all__ = ["X10Predictor", "PredictionResult"]
