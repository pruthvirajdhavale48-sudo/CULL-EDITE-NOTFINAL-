"""Skin step — prefers MirrorPPR; falls back to an algorithmic engine when it is absent.

Policy: if MirrorPPR weights exist, MirrorPPR is used (never substituted by another *model*).
When they are absent, instead of a dead no-op the step runs `skinfx` — classical frequency-
separation retouching (not an ML model, same category as the OpenCV LaMa fallback) — so the
Retouch button always produces real, texture-preserving results, including on machines that can
never host a large diffusion model. The message states plainly which path ran.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .mirrorppr_adapter import MirrorPPRAdapter

log = logging.getLogger("cullandedit.retouch.skin")


class SkinAdapter:
    def __init__(self, mirror: Optional[MirrorPPRAdapter] = None):
        self.mirror = mirror or MirrorPPRAdapter()

    def available(self) -> bool:
        """True when the *preferred model* (MirrorPPR) is usable. The algorithmic fallback is
        always available but is reported separately so the UI can be honest about what ran."""
        return self.mirror.is_available()

    def status(self) -> dict:
        s = self.mirror.status()
        if self.available():
            s["message"] = "Skin: MirrorPPR ready"
            s["engine"] = "mirrorppr"
        else:
            s["message"] = "Skin: frequency-separation (algorithmic; MirrorPPR not installed)"
            s["engine"] = "skinfx"
        s["runnable"] = True   # the step always produces output, model or not
        return s

    def retouch(self, image: np.ndarray, skin_mask: np.ndarray,
                params: Optional[dict] = None) -> tuple:
        """Returns (image, applied: bool, message)."""
        params = params or {}
        # 1) preferred model
        if self.available():
            out = self.mirror.infer(image, skin_mask, params)
            if out is not None:
                return out, True, "Skin: MirrorPPR"
            log.info("MirrorPPR present but returned nothing — using algorithmic skinfx")
        # 2) algorithmic fallback (always runnable)
        try:
            from ..skinfx import retouch_skin
            out = retouch_skin(
                image, skin_mask,
                strength=int(params.get("strength", 55)),
                texture_preserve=int(params.get("texture_preserve", 75)),
                shine_reduction=int(params.get("shine_reduction", 45)),
            )
            return out, True, "Skin: frequency-separation (algorithmic)"
        except Exception as e:  # noqa: BLE001 — never break the pipeline
            log.warning("skinfx failed (%s) — skin step passthrough", e)
            return image, False, f"Skin step error: {e}"
