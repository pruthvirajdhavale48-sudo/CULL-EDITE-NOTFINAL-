"""HairMatting — the public, singleton API (STEP 4, 5, 6, 9, 13).

    HairMatting.initialize()          load the model once (idempotent, thread-safe)
    HairMatting.predict(image)        -> HairMatteResult (alpha, hair_mask, binary, confidence)
    HairMatting.is_loaded()           bool
    HairMatting.unload()              free the model

High-res handling (STEP 6): the matte is computed at the quality preset's working resolution and
edge-refined back to the SOURCE size (guided filter) — fast, seam-free, memory-bounded, and it
keeps fine hair. If the working tensor still exceeds `tile_size`, it falls back to overlapping
tiled inference with feathered blending.
"""
from __future__ import annotations

import threading
from typing import Optional

import numpy as np

from .config import HairMattingSettings, load_settings, settings_dict
from .model import HairMattingModel
from .postprocess import HairMatteResult, build_result, pick_alpha, upsample_alpha
from .preprocess import to_tensor, validate
from .utils import ModelNotFoundError, log, memory_mb, timer


class _HairMatting:
    def __init__(self):
        self.settings: HairMattingSettings = load_settings()
        self._model: Optional[HairMattingModel] = None
        self._lock = threading.Lock()

    # --- lifecycle (STEP 13) ---------------------------------------------- #
    def initialize(self, settings: Optional[HairMattingSettings] = None) -> bool:
        """Load the model once. Returns True if ready, False if weights are missing (never raises
        for a missing model — callers degrade gracefully)."""
        with self._lock:
            if settings is not None:
                self.settings = settings
            if self._model is not None and self._model.is_loaded():
                return True
            m = HairMattingModel(self.settings)
            try:
                m.load()
            except ModelNotFoundError as e:
                log.info("%s", e)
                self._model = None
                return False
            self._model = m
            return True

    def is_loaded(self) -> bool:
        return self._model is not None and self._model.is_loaded()

    def is_available(self) -> bool:
        """Weights exist on disk (whether or not loaded yet)."""
        return self.settings.resolve_model() is not None

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                self._model.unload()
            self._model = None

    # --- inference (STEP 5, 6, 11) ---------------------------------------- #
    def predict(self, image, long_edge: Optional[int] = None) -> Optional[HairMatteResult]:
        """RGB image (HxWx3) -> HairMatteResult, or None if the model isn't installed.
        `long_edge` overrides the quality preset for this call (used by the retouch pipeline to
        request a specific working resolution)."""
        if not self.is_loaded() and not self.initialize():
            return None
        img = validate(image)
        edge = int(long_edge or self.settings.working_edge)

        import time
        t0 = time.perf_counter()
        x, (rw, rh) = to_tensor(img, edge)
        if max(rw, rh) > self.settings.tile_size:
            alpha_small = self._tiled_forward(x, self.settings.tile_size)     # STEP 6
        else:
            alpha_small = pick_alpha(self._model.forward(x)).detach().cpu().numpy()[0, 0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        alpha = upsample_alpha(alpha_small.astype(np.float32), img, self.settings.refine_edges)
        res = build_result(alpha, self.settings.confidence_threshold,
                           self._model.device, infer_ms, self._model.kind)
        log.info("hair matte: %dx%d src, %dx%d work, %s, %.0f ms, mem~%s MB",
                 img.shape[1], img.shape[0], rw, rh, self._model.device, infer_ms,
                 f"{memory_mb(self._model.device):.0f}" if memory_mb(self._model.device) else "n/a")
        return res

    async def predict_async(self, image, long_edge: Optional[int] = None):
        """Async wrapper (STEP 9) — runs the blocking inference off the event loop."""
        import asyncio
        return await asyncio.to_thread(self.predict, image, long_edge)

    # --- tiled inference for images that exceed tile_size (STEP 6) --------- #
    def _tiled_forward(self, x, tile: int, overlap: int = 64) -> np.ndarray:
        """Split [1,3,H,W] into overlapping tiles (aligned to 32), matte each, feather-blend the
        alpha. Used only when the working tensor is larger than tile_size."""
        import torch
        _, _, H, W = x.shape
        tile = max(256, (tile // 32) * 32)
        acc = np.zeros((H, W), np.float32)
        wsum = np.zeros((H, W), np.float32)
        # a cosine window for seamless blending
        def win(n):
            w = np.ones(n, np.float32)
            b = min(overlap, n // 2)
            r = 0.5 * (1 - np.cos(np.linspace(0, np.pi, b)))
            w[:b], w[-b:] = r, r[::-1]
            return w
        ys = list(range(0, H, tile - overlap))
        xs = list(range(0, W, tile - overlap))
        log.info("tiled hair matte: %d tiles (%dpx, overlap %d)", len(ys) * len(xs), tile, overlap)
        for y0 in ys:
            for x0 in xs:
                y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
                y0a, x0a = max(0, y1 - tile), max(0, x1 - tile)
                sub = x[:, :, y0a:y1, x0a:x1]
                a = pick_alpha(self._model.forward(sub)).detach().cpu().numpy()[0, 0]
                wy, wx = win(y1 - y0a), win(x1 - x0a)
                wgt = np.outer(wy, wx)
                acc[y0a:y1, x0a:x1] += a * wgt
                wsum[y0a:y1, x0a:x1] += wgt
        return acc / np.maximum(wsum, 1e-6)

    # --- settings / status (STEP 12) -------------------------------------- #
    def status(self) -> dict:
        path = self.settings.resolve_model()
        return {"available": path is not None, "loaded": self.is_loaded(),
                "model": path.name if path else None,
                "device": self._model.device if self.is_loaded() else None,
                "settings": settings_dict(self.settings)}


# process-wide singleton (STEP 4)
HairMatting = _HairMatting()
