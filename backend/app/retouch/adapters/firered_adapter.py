"""FireRed-Image-Edit 1.1 adapter — the production image-edit model (hair cleanup).

Fully wired: auto-downloads from Hugging Face (FireRedTeam/FireRed-Image-Edit-1.1), loads once
on the selected backend, and runs OFFLINE thereafter. Inference is instruction-guided image
editing confined to a mask, so hairstyle outside the mask is never touched.

Loading strategy (in order, first that works wins):
  1. models/retouch/firered/build.py::build(model_dir, device) -> callable   (explicit hook)
  2. diffusers.DiffusionPipeline.from_pretrained(model_dir)                    (diffusion edit)
The precise call for FireRed 1.1 is pinned to its model card; the build-hook (1) is the
sanctioned place to finalize it without touching app code. Until then, load falls back to (2)
and, if that can't construct a pipeline, the hair step is a safe passthrough (never fabricated).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from ..config import CONFIG, ModelSpec
from ..inference import Backend, autocast
from .base import BaseAdapter

log = logging.getLogger("cullandedit.retouch.firered")

_DEFAULT_INSTRUCTION = ("remove loose flyaway and stray hairs and clean the hairline, "
                        "keep the hairstyle, identity and everything else unchanged")


class FireRedAdapter(BaseAdapter):
    def __init__(self, spec: Optional[ModelSpec] = None):
        super().__init__(spec or CONFIG.spec("firered"))

    def is_available(self) -> bool:
        # Available once the HF snapshot is on disk; ensure_weights() can fetch it on demand.
        return self.is_present()

    def runnable_here(self) -> bool:
        """Present AND small enough to load into this machine's RAM (a 57 GB model can't run on a
        17 GB Mac). Used for honest status; the loader enforces the same guard at load time."""
        if not self.is_present():
            return False
        try:
            import glob
            import os
            import psutil
            gb = sum(os.path.getsize(f) for f in
                     glob.glob(os.path.join(str(self.spec.dir), "**", "*.safetensors"),
                               recursive=True)) / 1e9
            ram = psutil.virtual_memory().total / 1e9
            return gb <= (ram - 4)
        except Exception:
            return True

    # --- load --------------------------------------------------------------- #
    def _build(self, backend: Backend) -> Any:
        # user build.py wins, else the built-in default (diffusers) loader.
        from ..loaders import resolve
        fn = resolve("firered", self.spec.dir, backend.device)
        if fn is not None:
            return {"kind": "hook", "fn": fn}
        log.warning("FireRed present but no runnable loader — hair step passthrough. "
                    "Add models/retouch/firered/build.py::build(model_dir, device).")
        return {"kind": "passthrough"}

    # --- run ---------------------------------------------------------------- #
    def _run(self, model: Any, backend: Backend, image: np.ndarray,
             hair_mask: Optional[np.ndarray] = None, instruction: str = _DEFAULT_INSTRUCTION,
             strength: float = 0.5) -> np.ndarray:
        """Edit `image` per `instruction`, keeping only the change inside `hair_mask`.
        image: HxWx3 uint8 RGB. Returns same shape/dtype. Passthrough when no runnable model."""
        if model.get("kind") == "passthrough":
            return image
        try:
            from PIL import Image
            pil = Image.fromarray(image)
            with autocast(backend):
                out = model["fn"](pil, instruction, strength)
            edited = np.asarray(out.convert("RGB").resize(pil.size))
        except Exception as e:  # noqa: BLE001
            log.warning("FireRed inference failed (%s) — hair step passthrough", e)
            return image
        # Confine the edit to the hair mask so the hairstyle/background never changes.
        if hair_mask is not None:
            m = (hair_mask > 0)[..., None].astype(np.float32)
            edited = (edited.astype(np.float32) * m + image.astype(np.float32) * (1 - m))
        return np.clip(edited, 0, 255).astype(np.uint8)

    def _user_build_hook(self):
        try:
            import importlib.util
            hook_py = self.spec.dir / "build.py"
            if not hook_py.is_file():
                return None
            spec = importlib.util.spec_from_file_location("firered_build", hook_py)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore
            return getattr(mod, "build", None)
        except Exception as e:  # noqa: BLE001
            log.warning("FireRed build hook failed to load: %s", e)
            return None
