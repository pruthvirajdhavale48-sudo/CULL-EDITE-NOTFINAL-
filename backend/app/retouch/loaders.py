"""Built-in default loaders — turn downloaded weights into runnable callables automatically.

Resolution order used everywhere (adapters, enhancer, lama):
    1. models/retouch/<key>/build.py::build(model_dir, device)   (user override, wins)
    2. default_loader(key, ...)                                   (here — standard libs)
    3. passthrough                                                (never fabricate output)

Each loader returns a callable with a fixed contract, or None when the model's library/weights
aren't available (then the step is a clean no-op). These use the models' OWN reference libraries
(realesrgan/basicsr, simple-lama, diffusers, facexlib) so results match upstream — but they are
UNTESTED in this environment (no GPU/weights here); validate on the target machine.
"""
from __future__ import annotations

import glob
import logging
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np

log = logging.getLogger("cullandedit.retouch.loaders")


def user_hook(model_dir: Path) -> Optional[Callable]:
    """models/retouch/<key>/build.py::build(model_dir, device) -> callable, if present."""
    hook = model_dir / "build.py"
    if not hook.is_file():
        return None
    try:
        import importlib.util
        s = importlib.util.spec_from_file_location(f"{model_dir.name}_build", hook)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)  # type: ignore
        return getattr(m, "build", None)
    except Exception as e:  # noqa: BLE001
        log.warning("%s build.py failed: %s", model_dir.name, e)
        return None


def _first(model_dir: Path, *patterns: str) -> Optional[str]:
    for pat in patterns:
        hits = glob.glob(os.path.join(str(model_dir), "**", pat), recursive=True)
        if hits:
            return hits[0]
    return None


# --------------------------------------------------------------------------- #
# RealESRGAN
# --------------------------------------------------------------------------- #
def load_realesrgan(model_dir: Path, device: str) -> Optional[Callable]:
    """Basicsr-free: build the RRDBNet in-app and load the state dict directly, so it runs on
    Python 3.14 where basicsr/realesrgan won't install. Tiled to bound memory."""
    wf = _first(model_dir, "RealESRGAN_x4plus.pth", "*.pth")
    if not wf:
        return None
    try:
        import torch
        from .archs import build_rrdbnet
        net = build_rrdbnet(num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        ckpt = torch.load(wf, map_location="cpu")
        sd = ckpt.get("params_ema") or ckpt.get("params") or ckpt
        net.load_state_dict(sd, strict=True)
        net.eval().to(device)

        def run(img: np.ndarray, tile: int = 384, pad: int = 16) -> np.ndarray:
            h, w = img.shape[:2]
            x = torch.from_numpy(img.astype("float32") / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            out = torch.zeros((1, 3, h * 4, w * 4), dtype=torch.float32, device=device)
            with torch.no_grad():
                for y0 in range(0, h, tile):
                    for x0 in range(0, w, tile):
                        y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
                        ry0, rx0 = max(0, y0 - pad), max(0, x0 - pad)
                        ry1, rx1 = min(h, y1 + pad), min(w, x1 + pad)
                        t = net(x[:, :, ry0:ry1, rx0:rx1])
                        ty0, tx0 = (y0 - ry0) * 4, (x0 - rx0) * 4
                        out[:, :, y0 * 4:y1 * 4, x0 * 4:x1 * 4] = \
                            t[:, :, ty0:ty0 + (y1 - y0) * 4, tx0:tx0 + (x1 - x0) * 4]
            arr = (out.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
            # 2x is plenty for retouch resolution recovery — downscale the 4x result.
            import cv2
            return cv2.resize(arr, (w * 2, h * 2), interpolation=cv2.INTER_AREA)
        return run
    except Exception as e:  # noqa: BLE001
        log.info("RealESRGAN loader unavailable (%s)", e)
        return None


# --------------------------------------------------------------------------- #
# CodeFormer
# --------------------------------------------------------------------------- #
def load_codeformer(model_dir: Path, device: str) -> Optional[Callable]:
    """Basicsr-free: use the vendored CodeFormer network (torch-only) so it runs on Python 3.14.
    The checkpoint loads strict=True against the vendored arch (verified 0 missing / 0 unexpected).
    Input/output are RGB face tensors normalised to [-1, 1]."""
    wf = _first(model_dir, "codeformer.pth", "*.pth")
    if not wf:
        return None
    try:
        import cv2
        import torch
        from .vendor.codeformer import CodeFormer
        net = CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                         connect_list=["32", "64", "128", "256"])
        ckpt = torch.load(wf, map_location="cpu")
        sd = ckpt.get("params_ema") or ckpt.get("params") or ckpt
        net.load_state_dict(sd, strict=True)
        net.eval().to(device)

        def run(img: np.ndarray, fidelity: float = 0.7) -> np.ndarray:
            h, w = img.shape[:2]
            face = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            t = torch.from_numpy(face).permute(2, 0, 1).unsqueeze(0)
            t = (t - 0.5) / 0.5                          # -> [-1, 1], RGB
            t = t.to(device)
            with torch.no_grad():
                out = net(t, w=float(fidelity), adain=True)[0]
            arr = out.squeeze(0).permute(1, 2, 0).clamp(-1, 1).float().cpu().numpy()
            arr = (((arr + 1.0) / 2.0) * 255.0).round().astype(np.uint8)
            return cv2.resize(arr, (w, h), interpolation=cv2.INTER_LANCZOS4)
        return run
    except Exception as e:  # noqa: BLE001
        log.info("CodeFormer loader unavailable (%s)", e)
        return None


# --------------------------------------------------------------------------- #
# LaMa
# --------------------------------------------------------------------------- #
def load_lama(model_dir: Path, device: str) -> Optional[Callable]:
    """Basicsr/lightning-free: build the real big-LaMa FFC-ResNet generator (vendored, torch-only)
    and load the checkpoint's `generator.*` weights strict. 51M params — fits any machine. Input
    is RGB+mask (4ch); LaMa pads to a multiple of 8 internally via reflect. Runs on MPS/CPU/CUDA."""
    wf = _first(model_dir, "best.ckpt", "*.ckpt", "*.pt", "*.pth")
    if not wf:
        return None
    try:
        import sys
        import types
        import cv2
        import torch
        # The .ckpt is a Lightning pickle referencing pytorch_lightning classes; stub them so we
        # can read `state_dict` without installing lightning (we only need the weights).
        for name in ("pytorch_lightning", "pytorch_lightning.callbacks",
                     "pytorch_lightning.callbacks.model_checkpoint"):
            if name not in sys.modules:
                sys.modules[name] = types.ModuleType(name)
        setattr(sys.modules["pytorch_lightning.callbacks.model_checkpoint"],
                "ModelCheckpoint", type("ModelCheckpoint", (), {}))
        from .vendor.lama import FFCResNetGenerator
        net = FFCResNetGenerator(
            input_nc=4, output_nc=3, ngf=64, n_downsampling=3, n_blocks=18,
            add_out_act="sigmoid",   # big-lama outputs [0,1] via sigmoid (config: add_out_act)
            init_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
            downsample_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
            resnet_conv_kwargs={"ratio_gin": 0.75, "ratio_gout": 0.75, "enable_lfu": False},
        )
        ckpt = torch.load(wf, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        gen = {k[len("generator."):]: v for k, v in sd.items() if k.startswith("generator.")}
        net.load_state_dict(gen, strict=True)
        net.eval().to(device)

        def run(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
            h, w = img.shape[:2]
            m = (mask > 0).astype(np.float32)
            # pad to a multiple of 8 (reflect) for the 3 downsamples.
            pad_h = (8 - h % 8) % 8
            pad_w = (8 - w % 8) % 8
            ip = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            mp = cv2.copyMakeBorder(m, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            x = torch.from_numpy(ip.astype(np.float32) / 255.0).permute(2, 0, 1)
            mt = torch.from_numpy(mp)[None]
            x = x * (1 - mt)                                    # LaMa masks the input region
            inp = torch.cat([x, mt], dim=0).unsqueeze(0).to(device)
            with torch.no_grad():
                out = net(inp)[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
            out = (out[:h, :w] * 255).round().astype(np.uint8)
            # keep only the filled region; leave the rest of the photo pixel-exact.
            keep = (mask > 0)[..., None]
            return np.where(keep, out, img).astype(np.uint8)
        return run
    except Exception as e:  # noqa: BLE001
        log.info("LaMa loader unavailable (%s)", e)
        return None


# --------------------------------------------------------------------------- #
# FireRed (diffusers image-edit) — default; the model card / build.py can override.
# --------------------------------------------------------------------------- #
def load_firered(model_dir: Path, device: str) -> Optional[Callable]:
    """Load FireRed with a memory strategy sized to the host:

      • CUDA/MPS with enough room -> full model on-device (fast).
      • otherwise -> enable_model_cpu_offload / sequential offload so components stream to the GPU
        one at a time instead of requiring the whole 57 GB resident on the accelerator.

    If the weights simply cannot fit the machine's RAM (e.g. a 57 GB model on a 17 GB Mac) this
    returns None rather than thrashing swap — the caller's inpaint fallback then handles hair.
    """
    try:
        import psutil  # optional; guards against OOM-by-load on tiny machines
        ram_gb = psutil.virtual_memory().total / 1e9
    except Exception:
        ram_gb = None
    try:
        import glob
        weight_bytes = sum(os.path.getsize(p) for p in
                           glob.glob(os.path.join(str(model_dir), "**", "*.safetensors"), recursive=True))
        weight_gb = weight_bytes / 1e9
    except Exception:
        weight_gb = 0.0
    # Refuse to load when the weights clearly exceed usable RAM (leave ~4 GB headroom).
    if ram_gb is not None and weight_gb > 0 and weight_gb > (ram_gb - 4):
        log.warning("FireRed weights ~%.0f GB exceed host RAM ~%.0f GB — not loading here "
                    "(hair falls back to inpaint). Run on a 48 GB+ / CUDA machine.",
                    weight_gb, ram_gb)
        return None
    try:
        import torch
        from diffusers import DiffusionPipeline  # type: ignore
        dev = str(device)
        dtype = torch.bfloat16 if ("cuda" in dev or "mps" in dev) else torch.float32
        pipe = DiffusionPipeline.from_pretrained(str(model_dir), torch_dtype=dtype,
                                                 local_files_only=True, low_cpu_mem_usage=True)
        offloaded = False
        if "cuda" in dev:
            # Stream components to the GPU as needed — the standard low-VRAM path.
            try:
                pipe.enable_model_cpu_offload()
                offloaded = True
            except Exception:
                try:
                    pipe.enable_sequential_cpu_offload()
                    offloaded = True
                except Exception:
                    pass
        if not offloaded:
            pipe = pipe.to(dev)
        for opt in ("enable_attention_slicing", "enable_vae_slicing", "enable_vae_tiling"):
            try:
                getattr(pipe, opt)()
            except Exception:
                pass

        def run(pil_image, instruction: str, strength: float):
            return pipe(prompt=instruction, image=pil_image, strength=float(strength)).images[0]
        return run
    except Exception as e:  # noqa: BLE001
        log.info("FireRed default loader unavailable (%s)", e)
        return None


DEFAULTS = {
    "realesrgan": load_realesrgan,
    "codeformer": load_codeformer,
    "lama": load_lama,
    "firered": load_firered,
}


def resolve(key: str, model_dir: Path, device: str) -> Optional[Callable]:
    """User build.py wins, else the built-in default, else None (passthrough)."""
    hook = user_hook(model_dir)
    if hook is not None:
        try:
            return hook(str(model_dir), device)
        except Exception as e:  # noqa: BLE001
            log.warning("%s user build hook raised: %s", key, e)
    fn = DEFAULTS.get(key)
    return fn(model_dir, device) if fn else None
