"""Optional neural image-enhancement modules (global tone/colour).

Currently: CURL (Neural Curve Layers), trained on MIT-Adobe FiveK. Every enhancer here is
flag-gated (app/upgrade.py) and degrades to a no-op passthrough when its weights are absent,
so the existing develop pipeline is never disturbed unless a measured win says so.
"""
from __future__ import annotations

from .curl import curl_available, enhance_curl

__all__ = ["enhance_curl", "curl_available"]
