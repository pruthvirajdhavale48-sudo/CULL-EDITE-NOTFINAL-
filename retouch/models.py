"""Device selection and model loading (singleton, load-once) with graceful fallbacks.

Reuses the weights already installed with the app (BiSeNet ONNX, big-LaMa, InsightFace). Every
loader returns None instead of raising when a model is unavailable, so the pipeline degrades to a
classical fallback rather than crashing — the whole engine runs offline on CUDA / MPS / CPU.
"""
from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Optional

from . import config

log = logging.getLogger("retouch.models")

# Reuse the app's vendored LaMa/BiSeNet code (same repo) without re-vendoring.
_BACKEND = config.REPO_ROOT / "backend"
if _BACKEND.is_dir() and str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def select_device(prefer: str = "auto") -> str:
    """Fastest available: cuda > mps > cpu (STEP performance)."""
    if prefer in ("cuda", "mps", "cpu"):
        return prefer
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


class ModelBundle:
    """Loads once, caches. Thread-safe."""

    def __init__(self, device: str = "auto"):
        self.device = select_device(device)
        self._lock = threading.Lock()
        self._parser = None
        self._parser_tried = False
        self._detector = None
        self._detector_tried = False
        self._lama = None
        self._lama_tried = False
        log.info("Retouch models on device: %s", self.device)

    # --- BiSeNet face parser (ONNX) ---------------------------------------- #
    def parser(self):
        if self._parser_tried:
            return self._parser
        with self._lock:
            self._parser_tried = True
            path = config.bisenet_onnx()
            if path is None:
                log.warning("BiSeNet parser weights not found — parsing falls back to skin-tone")
                return None
            try:
                import onnxruntime as ort
                providers = ["CPUExecutionProvider"]
                if self.device == "cuda":
                    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                elif self.device == "mps":
                    providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
                self._parser = ort.InferenceSession(str(path), providers=providers)
            except Exception as e:  # noqa: BLE001
                log.warning("BiSeNet load failed (%s)", e)
                self._parser = None
        return self._parser

    # --- InsightFace detector (RetinaFace/SCRFD-family) -------------------- #
    def detector(self):
        if self._detector_tried:
            return self._detector
        with self._lock:
            self._detector_tried = True
            d = config.insightface_dir()
            # Guard: only use InsightFace if buffalo_l is ALREADY on disk — never trigger a
            # network download (this must run fully offline).
            if d is None or not (d / "models" / "buffalo_l" / "det_10g.onnx").is_file():
                log.warning("InsightFace buffalo_l not installed — detection falls back to YuNet")
                return None
            try:
                from insightface.app import FaceAnalysis
                ctx = 0 if self.device == "cuda" else -1
                providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                             if self.device == "cuda" else ["CPUExecutionProvider"])
                app = FaceAnalysis(name="buffalo_l", root=str(d), providers=providers,
                                   allowed_modules=["detection", "landmark_2d_106"])
                app.prepare(ctx_id=ctx, det_size=(640, 640))
                self._detector = app
            except Exception as e:  # noqa: BLE001
                log.warning("InsightFace load failed (%s) — OpenCV fallback", e)
                self._detector = None
        return self._detector

    # --- big-LaMa inpainter (reuses the app's vendored torch-only loader) --- #
    def lama(self):
        if self._lama_tried:
            return self._lama
        with self._lock:
            self._lama_tried = True
            d = config.lama_dir()
            if d is None:
                log.warning("big-LaMa not found — inpainting falls back to OpenCV Telea")
                return None
            try:
                from app.retouch.loaders import load_lama       # reuse vendored FFC generator
                self._lama = load_lama(d, self.device)
            except Exception as e:  # noqa: BLE001
                log.warning("LaMa load failed (%s) — OpenCV fallback", e)
                self._lama = None
        return self._lama


_BUNDLE: Optional[ModelBundle] = None
_BLOCK = threading.Lock()


def get_models(device: str = "auto") -> ModelBundle:
    global _BUNDLE
    with _BLOCK:
        if _BUNDLE is None:
            _BUNDLE = ModelBundle(device)
    return _BUNDLE
