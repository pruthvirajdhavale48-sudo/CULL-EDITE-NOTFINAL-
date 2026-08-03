"""P3M model wrapper: resolve weights, load once on the fastest device, run, unload (STEP 3,4,10).

The stock pretrained P3M-Net (ViTAE) is TorchScript with an op unsupported on Apple MPS, so it is
pinned to CPU; a model YOU train (exported to `p3m_trained_ts.pt`) is a plain CNN and uses the GPU.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from .config import HairMattingSettings
from .utils import ModelLoadError, ModelNotFoundError, log, pick_device


class HairMattingModel:
    def __init__(self, settings: HairMattingSettings):
        self.settings = settings
        self.path: Optional[Path] = None
        self.kind: str = "pretrained"
        self.device: str = "cpu"
        self._net = None

    # --- lifecycle --------------------------------------------------------- #
    def load(self) -> None:
        path = self.settings.resolve_model()
        if path is None:
            raise ModelNotFoundError(
                "P3M hair-matting weights not found. Place p3m_vitae_ts.pt in "
                f"{self.settings.install_dir()} (or models/retouch/p3m/).")
        self.path = path
        self.kind = self.settings.model_kind(path)
        if self.settings.confidence_threshold and self.settings.model_path is None:
            self._verify_checksum(path)
        try:
            import torch
            # ViTAE TorchScript has an MPS-unsupported op -> CPU; a trained CNN can use the GPU.
            force_cpu = self.kind == "pretrained"
            self.device = pick_device(use_gpu=self.settings.use_gpu, force_cpu=force_cpu)
            net = torch.jit.load(str(path), map_location="cpu").eval()
            try:
                net = net.to(self.device)
            except Exception:  # noqa: BLE001
                self.device = "cpu"
            self._net = net
        except ModelNotFoundError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ModelLoadError(f"failed to load {path.name}: {e}") from e
        log.info("Hair-matting model loaded: %s (%s) on %s", path.name, self.kind, self.device)

    def unload(self) -> None:
        self._net = None
        try:
            import torch
            if self.device == "cuda":
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        log.info("Hair-matting model unloaded")

    def is_loaded(self) -> bool:
        return self._net is not None

    # --- inference --------------------------------------------------------- #
    def forward(self, x):
        """x: [1,3,H,W] float tensor. Returns the raw model output (heads/tuple/tensor)."""
        import torch
        if self._net is None:
            raise ModelLoadError("model not loaded")
        with torch.no_grad():
            use_amp = self.device == "cuda"
            with torch.autocast(device_type=self.device, enabled=use_amp):
                return self._net(x.to(self.device))

    # --- integrity (STEP 3) ------------------------------------------------ #
    @staticmethod
    def _verify_checksum(path: Path) -> None:
        from .config import OFFICIAL
        expected = OFFICIAL.get("sha256")
        if not expected:
            return  # upstream has no stable checksum; a successful load is the integrity check
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        if h.hexdigest() != expected:
            raise ModelLoadError(f"checksum mismatch for {path.name}")
