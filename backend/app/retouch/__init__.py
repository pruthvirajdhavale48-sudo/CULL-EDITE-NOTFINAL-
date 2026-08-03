"""AI Retouch subsystem (offline, local).

Adapter-based so models are optional and swappable with zero pipeline changes: drop MirrorPPR
weights into models/retouch/mirrorppr/ and the skin step turns on by itself; everything else is
driven by the registry in `config.py`. See pipeline.RetouchPipeline for the entry point.

Importing this package is cheap — heavy ML libraries (torch/diffusers/sam2) are imported lazily
inside the models that need them, so `import app.retouch` never drags them in.
"""
from .config import CONFIG, load_config
from .pipeline import RetouchPipeline, RetouchResult, get_pipeline

__all__ = ["CONFIG", "load_config", "RetouchPipeline", "RetouchResult", "get_pipeline"]
