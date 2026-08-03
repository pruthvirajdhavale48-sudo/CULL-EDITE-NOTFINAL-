"""Base class for a frozen HuggingFace vision encoder.

One implementation, parameterised by model id + pooling, that both DINOv2 and SigLIP2
subclass. Handles the cross-cutting concerns the spec asks for: lazy loading, CPU/CUDA/MPS,
mixed precision, batch inference, and graceful absence (returns None rather than raising when
transformers or the weights aren't available).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

log = logging.getLogger("cullandedit.editor.encoders")


def resolve_device(pref: str = "auto") -> str:
    try:
        import torch
    except Exception:                                    # noqa: BLE001
        return "cpu"
    if pref in ("cuda", "auto") and torch.cuda.is_available():
        return "cuda"
    if pref in ("mps", "auto") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _to_pil(images: Sequence) -> list:
    from PIL import Image
    out = []
    for im in images:
        if isinstance(im, Image.Image):
            out.append(im.convert("RGB"))
        else:
            arr = np.asarray(im)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * (255.0 if arr.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
            out.append(Image.fromarray(arr[..., :3]))
    return out


class HFVisionEncoder:
    """A frozen HF vision backbone. Subclasses set `model_id` and how to pool the output."""

    name = "hf"

    def __init__(self, model_id: str, device: str = "auto", amp: bool = True,
                 cache_dir: Optional[Path] = None, batch_size: int = 16):
        self.model_id = model_id
        self.device = resolve_device(device)
        self.amp = amp
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.batch_size = batch_size
        self._model = None
        self._processor = None
        self._dim: Optional[int] = None
        self._unavailable = False

    # --- lazy load ---------------------------------------------------------------------- #
    def _ensure(self) -> bool:
        """Load the processor + model on first use. Returns False (once) if unavailable."""
        if self._model is not None:
            return True
        if self._unavailable:
            return False
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
            self._processor = AutoImageProcessor.from_pretrained(self.model_id, cache_dir=self.cache_dir)
            model = AutoModel.from_pretrained(self.model_id, cache_dir=self.cache_dir)
            model.eval().to(self.device)
            if self._freeze():
                for p in model.parameters():
                    p.requires_grad_(False)
            self._model = model
            log.info("loaded encoder %s (%s) on %s", self.name, self.model_id, self.device)
            return True
        except Exception as e:                           # noqa: BLE001
            log.warning("encoder %s unavailable (%s); it will be skipped", self.name, e)
            self._unavailable = True
            return False

    def _freeze(self) -> bool:
        return True

    @property
    def available(self) -> bool:
        return self._ensure()

    @property
    def dim(self) -> Optional[int]:
        """Embedding width, discovered from a 1-image probe (never hard-coded)."""
        if self._dim is not None:
            return self._dim
        if not self._ensure():
            return None
        try:
            probe = np.zeros((8, 8, 3), dtype=np.uint8)
            v = self.embed([probe])
            self._dim = int(v.shape[1]) if v is not None else None
        except Exception:                                # noqa: BLE001
            self._dim = None
        return self._dim

    # --- pooling (subclass overrides if needed) ----------------------------------------- #
    def _pool(self, model, inputs):
        """Run the model and return a pooled (N, D) embedding. Prefers a pooler/image-feature
        output; falls back to the CLS token, then to a mean over tokens."""
        return self._coerce(model(**inputs), cls=True)

    @staticmethod
    def _coerce(out, cls: bool = True):
        """Any HF output (tensor / ModelOutput / tuple) -> a pooled (N, D) tensor."""
        import torch
        if isinstance(out, torch.Tensor):
            return out[:, 0] if (cls and out.dim() == 3) else out
        if getattr(out, "pooler_output", None) is not None:
            return out.pooler_output
        lhs = getattr(out, "last_hidden_state", None)
        if lhs is not None:
            return lhs[:, 0] if (cls and lhs.dim() == 3) else lhs.mean(dim=1)
        t = out[0] if isinstance(out, (tuple, list)) else out
        return t[:, 0] if hasattr(t, "dim") and t.dim() == 3 else t

    # --- inference ---------------------------------------------------------------------- #
    def embed(self, images: Sequence) -> Optional[np.ndarray]:
        """(N, D) float32 embeddings for a list of RGB arrays / PIL images, or None."""
        if not images or not self._ensure():
            return None
        import torch
        pil = _to_pil(images)
        chunks: List[np.ndarray] = []
        use_amp = self.amp and self.device in ("cuda", "mps")
        for i in range(0, len(pil), self.batch_size):
            batch = pil[i:i + self.batch_size]
            inputs = self._processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                if use_amp:
                    with torch.autocast(device_type=self.device, dtype=torch.float16):
                        emb = self._pool(self._model, inputs)
                else:
                    emb = self._pool(self._model, inputs)
            chunks.append(emb.float().cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def embed_one(self, image) -> Optional[np.ndarray]:
        v = self.embed([image])
        return None if v is None else v[0]
