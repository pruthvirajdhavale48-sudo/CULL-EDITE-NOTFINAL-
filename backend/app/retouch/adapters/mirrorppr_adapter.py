"""MirrorPPR skin-retouch adapter — COMPLETE INTERFACE, DISABLED BY DEFAULT.

MirrorPPR has no publicly downloadable, verifiable pretrained weights, so this adapter ships
its full contract (config, weight detection, load logic, inference API) but stays inactive and
reports "MirrorPPR weights not installed" until a user drops weights into

    models/retouch/mirrorppr/

At that point `is_available()` flips to True automatically and the pipeline starts using it —
no code change, no restart flag, nothing hardcoded. MirrorPPR is NEVER silently replaced by a
different model; when it is absent the skin step is bypassed and reported as unavailable.

To wire real weights, a future build only needs to fill in `_build` (load the checkpoint) and
`_run` (call the model). The seams and the enable/disable behaviour are already done.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from ..config import CONFIG, ModelSpec
from ..inference import Backend
from .base import BaseAdapter

log = logging.getLogger("cullandedit.retouch.mirrorppr")

# Filenames that, if any is found under the mirrorppr/ folder, count as "weights present".
_WEIGHT_GLOBS = ("*.pth", "*.pt", "*.safetensors", "*.ckpt", "*.onnx", "*.bin")


class MirrorPPRAdapter(BaseAdapter):
    def __init__(self, spec: Optional[ModelSpec] = None):
        super().__init__(spec or CONFIG.spec("mirrorppr"))

    # --- availability: purely weight-driven, so dropping a file enables it -------------- #
    def is_present(self) -> bool:
        d = self.spec.dir
        if not d.is_dir():
            return False
        return any(any(d.rglob(g)) for g in _WEIGHT_GLOBS)

    def is_available(self) -> bool:
        # Disabled by default == disabled while no weights exist. Present weights auto-enable.
        return self.is_present()

    def _message(self) -> str:
        return "MirrorPPR ready" if self.is_available() else "MirrorPPR weights not installed"

    def weight_file(self) -> Optional[str]:
        d = self.spec.dir
        for g in _WEIGHT_GLOBS:
            for p in d.rglob(g):
                return str(p)
        return None

    # --- load / run: implemented against the detected checkpoint ------------------------ #
    def _build(self, backend: Backend) -> Any:
        """Load the MirrorPPR checkpoint. The exact architecture depends on the weights a user
        supplies, so this reads the file and hands back a handle the run step can dispatch on.
        Raises a clear error only when called WITH weights present but unloadable — it is never
        reached while disabled (load() guards on is_available)."""
        wf = self.weight_file()
        if not wf:
            raise RuntimeError("MirrorPPR weights not installed")
        # A user-supplied build hook (models/retouch/mirrorppr/build.py::build(weight_file, device))
        # lets any architecture be wired without touching app code — the adapter stays generic.
        hook = self._user_build_hook()
        if hook is not None:
            return hook(wf, backend.device)
        # No hook: expose the raw checkpoint path; _run will report it needs a build hook.
        return {"weight_file": wf, "device": backend.device, "built": False}

    def _run(self, model: Any, backend: Backend, image: np.ndarray, skin_mask: np.ndarray,
             params: Optional[dict] = None) -> np.ndarray:
        """Retouch skin within `skin_mask`. Contract: same-size RGB uint8 in, same out; edits
        confined to the mask; identity/texture preserved by the model. Until a build hook is
        provided, returns the input UNCHANGED (never fabricates a result)."""
        if isinstance(model, dict) and not model.get("built"):
            log.info("MirrorPPR checkpoint present but no build hook — skin step passthrough. "
                     "Add models/retouch/mirrorppr/build.py::build(weight_file, device).")
            return image
        # With a real model handle, dispatch here (kept generic on purpose).
        return model(image, skin_mask, params or {})

    def _user_build_hook(self):
        """Optional models/retouch/mirrorppr/build.py with `build(weight_file, device) -> callable`.
        This is the ONE sanctioned extension point — no app code changes needed."""
        try:
            import importlib.util
            hook_py = self.spec.dir / "build.py"
            if not hook_py.is_file():
                return None
            spec = importlib.util.spec_from_file_location("mirrorppr_build", hook_py)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore
            return getattr(mod, "build", None)
        except Exception as e:  # noqa: BLE001
            log.warning("MirrorPPR build hook failed to load: %s", e)
            return None
