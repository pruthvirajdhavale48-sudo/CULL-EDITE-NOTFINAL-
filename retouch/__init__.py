"""Local, offline AI portrait-retouch engine.

    from retouch import RetouchPipeline, RetouchConfig
    pipe = RetouchPipeline(RetouchConfig(strength="natural", output_format="tiff", output_bits=16))
    result = pipe.process_file("in.tif", "out.tif")

Stages: face detection (RetinaFace-family) -> BiSeNet parsing -> blemish detect/remove (LaMa)
-> frequency-based dodge & burn -> edge-aware skin smoothing -> automatic quality control.
Runs on CUDA / MPS / CPU, offline, with texture-preserving, metadata-safe output.
"""
from .config import PRESETS, RetouchConfig, RetouchParams
from .pipeline import RetouchPipeline, RetouchResult, load_image, save_image

__all__ = ["RetouchPipeline", "RetouchResult", "RetouchConfig", "RetouchParams",
           "PRESETS", "load_image", "save_image"]
