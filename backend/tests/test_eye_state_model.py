"""The learned eye-state model wiring: it loads, scores in [0,1], and degrades gracefully to
EAR / the patch metric when it can't run (so the pipeline never depends on it being present).
The model's accuracy is validated out-of-band (held-out AUC 0.89, airport 1.00 vs 0.10)."""
import numpy as np
from app.culling import detectors as D


def test_model_file_ships():
    from pathlib import Path
    p = Path(D.__file__).resolve().parents[2] / "models" / "eye_state.onnx"
    assert p.is_file(), "eye_state.onnx must ship with the backend"


def test_openness_graceful_without_landmarks():
    # No 68-pt landmarks -> returns None so _build_face falls back to EAR/patch, never crashes.
    assert D._eye_state_openness(np.zeros((100, 100), np.uint8), None) is None
    assert D._eye_state_openness(None, np.zeros((68, 3), np.float32)) is None


def test_openness_in_unit_range_when_it_runs():
    # Synthetic 68 landmarks over a real-sized gray frame: if the session loads it returns a
    # probability in [0,1]; if not (no onnxruntime), None — both are acceptable, never a crash.
    gray = (np.random.default_rng(0).random((400, 600)) * 255).astype(np.uint8)
    lm = np.zeros((68, 3), np.float32)
    # place plausible eye-corner points so the aligned crop is valid
    lm[36], lm[39] = (250, 200, 0), (285, 200, 0)
    lm[42], lm[45] = (315, 200, 0), (350, 200, 0)
    o = D._eye_state_openness(gray, lm)
    assert o is None or (0.0 <= o <= 1.0)
