"""The adapter contract — every model is reached ONLY through one of these.

Why adapters: the pipeline must not know or care whether a model exists, where its weights are,
or which library loads it. It asks the adapter `is_available()` and, if so, calls `infer(...)`.
This is what lets MirrorPPR be present-or-absent with zero pipeline changes, and lets any model
be swapped by editing the registry (config.py) instead of code.

Models are loaded LAZILY and CACHED: the first `infer` (or an explicit `load()`) builds the
model once on the selected backend; every later call reuses it. `unload()` frees VRAM.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Optional

from ..config import CONFIG, ModelSpec
from ..downloader import ensure, is_present
from ..inference import Backend, select_backend

log = logging.getLogger("cullandedit.retouch.adapter")


class BaseAdapter(ABC):
    """One model. Subclasses implement `_build()` (load weights -> object) and `_run(...)`."""

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self._model: Any = None
        self._backend: Optional[Backend] = None

    # --- identity / status -------------------------------------------------- #
    @property
    def key(self) -> str:
        return self.spec.key

    def is_present(self) -> bool:
        """Are the weights on disk?"""
        return is_present(self.spec)

    def is_available(self) -> bool:
        """Can this model actually run? (weights present AND not force-disabled). Subclasses may
        add checks (e.g. MirrorPPR is disabled by default until weights appear)."""
        return self.is_present()

    def status(self) -> dict:
        return {
            "key": self.key,
            "present": self.is_present(),
            "available": self.is_available(),
            "loaded": self._model is not None,
            "message": self._message(),
        }

    def _message(self) -> str:
        if self.is_available():
            return f"{self.key} ready"
        return f"{self.key} weights not installed"

    # --- lifecycle ---------------------------------------------------------- #
    def ensure_weights(self, auto_download: bool = True) -> bool:
        """Make weights present (download if the spec has a source). Returns availability."""
        if self.is_present():
            return self.is_available()
        if auto_download and self.spec.source:
            ensure(self.spec)
        return self.is_available()

    def load(self) -> bool:
        """Build and cache the model on the selected backend. Idempotent. Returns success."""
        if self._model is not None:
            return True
        if not self.is_available():
            log.info("%s: not available (%s) — skipping load", self.key, self._message())
            return False
        self._backend = select_backend()
        self._model = self._build(self._backend)
        log.info("%s: loaded on %s", self.key, self._backend.name)
        return self._model is not None

    def unload(self) -> None:
        self._model = None
        try:
            import torch, gc  # noqa: E401
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def infer(self, *args, **kwargs):
        """Public inference entry — loads on first use, then delegates to `_run`."""
        if not self.load():
            return None
        return self._run(self._model, self._backend, *args, **kwargs)

    # --- to implement ------------------------------------------------------- #
    @abstractmethod
    def _build(self, backend: Backend) -> Any:
        """Load weights -> a ready-to-run model object on `backend.device`."""

    @abstractmethod
    def _run(self, model: Any, backend: Backend, *args, **kwargs):
        """Run inference with the cached `model`."""
