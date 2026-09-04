"""model_zoo.py — THE single place any model is referenced or loaded.

HARD CONSTRAINT: no other module may load a model directly. Every detector /
regressor / segmenter obtains its handle from here. This gives one audit point
for: model paths, ONNX execution-provider selection, versioning, and the
"no network at runtime" guarantee (weights are loaded from local disk only).

Design:
  - A static REGISTRY names every model, its kind, filename, and purpose.
  - `load_onnx(name)` builds an InferenceSession using the provider fallback chain.
  - When a weight file or onnxruntime is missing, loaders return None and callers
    fall back to classical algorithms (documented per call-site). This keeps the
    service bootable and the pipeline testable without gigabytes of weights.
  - Sessions are cached; loading is lazy and thread-safe.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from . import providers
from .config import MODELS_DIR

log = logging.getLogger("cullandedit.model_zoo")

# --------------------------------------------------------------------------- #
# Registry — every model the system knows about lives here and ONLY here.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str  # "onnx" | "insightface" | "torch"
    filename: str  # relative to MODELS_DIR
    purpose: str
    module: str  # which pipeline module consumes it
    label: str = ""  # human name for the admin/edit UI ("" -> falls back to name)
    # Is this weight actually READ by live pipeline code, or only declared? A model can be
    # present-and-loadable yet feed nothing (dormant scaffolding) — the UI must never imply
    # a dormant model changes an edit. Set True only where a call-site consumes it today.
    consumed: bool = True


REGISTRY: Dict[str, ModelSpec] = {
    # --- Vision encoders (feature backbone for culling + style) ---
    # DECLARED and loadable, but the ONLY reader is training/encoders.encode(), which no
    # live path calls today: the style model trains/predicts on the 48-dim classical
    # descriptor (dense embeddings were measured and rejected for the linear head). So
    # these are present-and-loadable but NOT consumed — consumed=False keeps the UI honest.
    "dinov2": ModelSpec(
        "dinov2", "onnx", "encoders/dinov2_vitb14.onnx",
        "DINOv2 self-supervised image encoder (primary features for culling grouping)", "culling",
        label="DINOv2", consumed=False,
    ),
    "siglip2": ModelSpec(
        "siglip2", "onnx", "encoders/siglip2_so400m.onnx",
        "SigLIP2 image-text encoder (scene/semantic features for culling)", "culling",
        label="SigLIP 2", consumed=False,
    ),
    # --- Module 2: culling detectors ---
    "yunet": ModelSpec(
        "yunet", "onnx", "detect/face_detection_yunet_2023mar.onnx",
        "Face detection", "culling", label="YuNet",
    ),
    "insightface_analysis": ModelSpec(
        "insightface_analysis", "insightface", "insightface/buffalo_l",
        "Face landmarks, embeddings, eyes/expression", "culling", label="InsightFace",
    ),
    "face_quality": ModelSpec(
        "face_quality", "onnx", "culling/face_quality.onnx",
        "Per-face quality (sharpness/pose/occlusion)", "culling",
        label="Face quality", consumed=False,
    ),
    "eye_state": ModelSpec(
        "eye_state", "onnx", "culling/eye_state.onnx",
        "Eye open/closed (blink) classifier", "culling",
        label="Eye state", consumed=False,
    ),
    "composition": ModelSpec(
        "composition", "onnx", "culling/composition.onnx",
        "Learned composition / aesthetic score", "culling", label="Composition",
    ),
    # Declared for culling subject boxes; no call-site reads it yet (culling uses YuNet +
    # InsightFace faces, not YOLO boxes). Present-and-loadable, not consumed.
    "yolo": ModelSpec(
        "yolo", "onnx", "detect/yolo.onnx",
        "Subject detection (YOLO)", "culling", label="YOLOv11", consumed=False,
    ),
    "sam2": ModelSpec(
        "sam2", "onnx", "seg/sam2.onnx",
        "Subject segmentation (SAM 2)", "retouch", label="SAM 2", consumed=False,
    ),
    "horizon": ModelSpec(
        "horizon", "onnx", "crop/horizon.onnx",
        "Horizon detector for auto-straighten", "wb", label="Horizon", consumed=False,
    ),
    # --- Auto-straightening: optional MediaPipe Tasks bundles ---
    # Both are OPTIONAL upgrades. Without them straightening still runs: face roll
    # falls back to YuNet's eye landmarks (already loaded for culling) and the body
    # estimator simply switches itself off.
    "pose_landmarker": ModelSpec(
        "pose_landmarker", "mediapipe", "straighten/pose_landmarker_lite.task",
        "Body pose (shoulder line) for straightening when the face is hidden",
        "straighten", label="Pose landmarker",
    ),
    "face_landmarker": ModelSpec(
        "face_landmarker", "mediapipe", "straighten/face_landmarker.task",
        "Dense face mesh — higher-precision eye line than YuNet's 5 landmarks",
        "straighten", label="Face landmarker",
    ),
    "diffusion_inpaint": ModelSpec(
        "diffusion_inpaint", "onnx", "retouch/diffusion_inpaint.onnx",
        "Diffusion inpainting for advanced heal", "retouch",
        label="Diffusion inpaint", consumed=False,
    ),
    # --- Module 3: style regression backbone + heads (exported to ONNX) ---
    # The optional NEURAL style path. The SHIPPED model is the numpy ridge (predict.py
    # loads this only if the .onnx exists); today it doesn't, so the ridge is what runs.
    "style_regressor": ModelSpec(
        "style_regressor", "onnx", "style/style_fusion.onnx",
        "Vision-encoder + fusion + per-slider heads (all Lightroom params)", "training",
        label="Style regressor (ONNX)", consumed=False,
    ),
    # --- Module 4/5: segmentation for skin-tone & retouch gating ---
    "bisenet_parse": ModelSpec(
        "bisenet_parse", "onnx", "seg/bisenet_faceparse.onnx",
        "Face parsing (skin/hair/eyes) for WB Layer 3 & retouch gating", "wb",
        label="BiSeNet parse",
    ),
    "modnet": ModelSpec(
        "modnet", "onnx", "seg/modnet.onnx",
        "Portrait matting", "retouch", label="MODNet",
    ),
    # --- Module 5: retouch generative/enhancement models ---
    # The AI Retouch feature was removed from the app; these are kept declared but no path
    # consumes them.
    "flyaway_unet": ModelSpec(
        "flyaway_unet", "onnx", "retouch/flyaway_unet.onnx",
        "Flyaway-hair segmentation U-Net (Dice+BCE)", "retouch",
        label="Flyaway U-Net", consumed=False,
    ),
    "lama": ModelSpec(
        "lama", "onnx", "retouch/lama.onnx", "Inpainting (heal)", "retouch",
        label="LaMa", consumed=False,
    ),
    "gfpgan": ModelSpec(
        "gfpgan", "onnx", "retouch/gfpgan.onnx", "Face restoration", "retouch",
        label="GFPGAN", consumed=False,
    ),
    "real_esrgan": ModelSpec(
        "real_esrgan", "onnx", "retouch/realesrgan_x2.onnx", "Upscale", "retouch",
        label="Real-ESRGAN", consumed=False,
    ),
    # --- No-reference image quality / aesthetics (quality ensemble) ---
    # Consumed by app/quality/ensemble.py when weights are present. consumed reflects whether
    # a LIVE path reads them today; flip to True once the ensemble is wired into a shipping
    # consumer (culling / edit gate) AND the measurement clears the benchmark.
    "nima": ModelSpec(
        "nima", "onnx", "quality/nima.onnx", "Aesthetic MOS (1-10)", "quality",
        label="NIMA", consumed=False,
    ),
    "musiq": ModelSpec(
        "musiq", "onnx", "quality/musiq.onnx", "Technical quality (MUSIQ)", "quality",
        label="MUSIQ", consumed=False,
    ),
    "maniqa": ModelSpec(
        "maniqa", "onnx", "quality/maniqa.onnx", "Perceptual quality (MANIQA)", "quality",
        label="MANIQA", consumed=False,
    ),
    # AIMv2 (Apple) — a vision ENCODER, not a scorer. Same status as dinov2/siglip2: loadable
    # feature source, idle until a head trained on its features consumes it. Kept OUT of WB
    # (semantic encoders measured to hurt white balance).
    "aimv2": ModelSpec(
        "aimv2", "onnx", "encoders/aimv2.onnx", "AIMv2 vision encoder", "quality",
        label="AIMv2", consumed=False,
    ),
    # CURL (Neural Curve Layers) — global tone/colour enhancement, trained on MIT-Adobe FiveK.
    # Optional editing module (app/enhance/curl.py); gated + measured before it touches output.
    "curl": ModelSpec(
        "curl", "onnx", "enhance/curl.onnx", "CURL global enhancement", "enhance",
        label="CURL", consumed=False,
    ),
    # Shadow/Black prediction model — per-photo tonal correction from trained model.
    # DECLARED but no weight exists yet; consumed=False keeps the UI honest.
    "shadow_black": ModelSpec(
        "shadow_black", "onnx", "shadow_black/model.onnx",
        "Shadow/Black MLP predictor (histogram + face/skin exposure + scene + camera)",
        "technical_correction", label="Shadow/Black MLP", consumed=False,
    ),
}

# --------------------------------------------------------------------------- #
# Session cache
# --------------------------------------------------------------------------- #
_lock = threading.Lock()
_sessions: Dict[str, object] = {}
# Models whose CoreML session loaded fine but then threw AT INFERENCE TIME — measured on a
# real cull: DINOv2 (culling's per-frame grouping embedding) failed on literally every call,
# ~15-20s per failure before the code's existing per-call try/except caught it and fell back
# to "no embedding for this frame" — i.e. the whole job crawled at 15-20s/frame with a silent
# and permanent quality loss (frames never grouped) on top. The EXISTING "CoreML fails ->
# retry with CPU" logic in load_onnx() only runs once, AT LOAD TIME — a session that loads
# successfully but errors on every run() call never hits it. Once a model name lands here, run_onnx()
# skips CoreML on its next (and every later) reload, so the failure — and its cost — is paid
# once per process, not once per frame.
_cpu_only: set = set()
_missing_warned: set[str] = set()

# --------------------------------------------------------------------------- #
# Sealed-asset vault (optional). When MODELS_DIR/sealed/<name>.cev exists, the model is
# loaded from an AES-256-GCM blob straight into memory and NEVER read as plaintext from
# disk. When it doesn't (dev, or an unsealed build) we fall back to the plaintext weight,
# so nothing breaks. A production build ships ONLY the .cev files + manifest.json.
# --------------------------------------------------------------------------- #
SEALED_DIR = MODELS_DIR / "sealed"
_vault = None
_vault_tried = False


# --------------------------------------------------------------------------- #
# Zero-shot image/text encoder (categorisation stage).
#
# NOT SigLIP2, and the reason is measured rather than preferential. The registered
# `siglip2` weight above exports a single tower — IN image[1,3,384,384], OUT
# features[1,1152] — with no text tower and no tokenizer anywhere under MODELS_DIR.
# Zero-shot scoring needs BOTH towers in one shared space, so that file cannot do it.
#
# OpenCLIP ViT-B-32 (laion2b_s34b_b79k) has both towers in a matched 512-d space and is
# already present in the local HuggingFace cache. It is declared HERE, with everything
# else, so no model reference lives outside this module — `app/culling/moments.py`
# currently loads these same weights inline while logging them as "SigLIP2".
#
# The weights load from the HF cache with HF_HUB_OFFLINE forced on by the caller, so a
# cold cache fails immediately instead of reaching for the network mid-job.
ZERO_SHOT_ENCODER = {
    "arch": "ViT-B-32",
    "pretrained": "laion2b_s34b_b79k",
    "hf_repo": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
    "embed_dim": 512,
    "purpose": "zero-shot scene/event scoring for categorisation",
    "module": "culling.categorize",
}


def zero_shot_encoder_spec() -> Dict[str, object]:
    """The one place the categorisation encoder is named."""
    return dict(ZERO_SHOT_ENCODER)


def zero_shot_encoder_cached() -> bool:
    """Is the weight actually in the local HF cache? Used by `status()` so the admin
    panel can tell 'installed' from 'would download', without triggering a download."""
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(ZERO_SHOT_ENCODER["hf_repo"], local_files_only=True)
        return True
    except Exception:
        return False


def _get_vault():
    """The lazily-built Vault over MODELS_DIR/sealed, or None if there are no sealed assets."""
    global _vault, _vault_tried
    if _vault_tried:
        return _vault
    _vault_tried = True
    try:
        if not SEALED_DIR.is_dir():
            return None
        import json
        from .security import keyring
        from .security.vault import Vault
        manifest = {}
        mf = SEALED_DIR / "manifest.json"
        if mf.is_file():
            manifest = json.loads(mf.read_text())
        # The key is fetched lazily, only when an asset is actually opened.
        _vault = Vault(SEALED_DIR, key_provider=_require_key(keyring), manifest=manifest)
    except Exception as e:                          # never let sealing break the app
        log.debug("sealed vault unavailable (%s) — using plaintext assets", e)
        _vault = None
    return _vault


def _require_key(keyring):
    def _get() -> bytes:
        k = keyring.asset_key()
        if k is None:
            # Fail closed: a sealed asset cannot be opened without a key. The caller catches
            # this and returns None, so the feature degrades instead of crashing.
            raise RuntimeError("no asset key")
        return k
    return _get


def _sealed_path(name: str) -> Optional[Path]:
    p = SEALED_DIR / f"{name}.cev"
    return p if p.is_file() else None


def path_for(name: str) -> Optional[Path]:
    """Local path of a model's weights, or None when the name isn't registered."""
    spec = REGISTRY.get(name)
    if spec is None:
        return None
    return MODELS_DIR / spec.filename


def is_available(name: str) -> bool:
    """True when the model can be loaded — sealed blob OR plaintext weight on disk."""
    spec = REGISTRY.get(name)
    p = path_for(name)
    if spec is None or p is None:
        return False
    if _sealed_path(name) is not None:
        return True
    if spec.kind == "insightface":
        # insightface uses a model *directory*.
        return p.exists()
    return p.is_file()


def load_onnx(name: str) -> Optional[object]:
    """Return a cached ONNX InferenceSession, or None if unavailable.

    Callers MUST handle None by falling back to a classical algorithm.
    """
    spec = REGISTRY[name]
    if spec.kind != "onnx":
        raise ValueError(f"{name} is kind={spec.kind}, not onnx")

    with _lock:
        if name in _sessions:
            return _sessions[name]

        if not providers.onnxruntime_available():
            _warn_once(name, "onnxruntime not installed")
            return None
        if not is_available(name):
            _warn_once(name, f"weight not found at {path_for(name)}")
            return None

        import onnxruntime as ort
        chain = providers.provider_chain_for_session()
        if name in _cpu_only:
            chain = [p for p in chain if p != "CoreMLExecutionProvider"]

        sealed = _sealed_path(name)
        def _try_load(providers_list):
            if sealed is not None:
                vault = _get_vault()
                if vault is None:
                    return None
                with vault.open(name) as pt:
                    return ort.InferenceSession(bytes(pt.data), providers=providers_list)
            return ort.InferenceSession(str(path_for(name)), providers=providers_list)

        try:
            sess = _try_load(chain)
            log.info("Loaded %s model '%s' (%s) providers=%s",
                     "SEALED" if sealed else "ONNX", name, spec.purpose, sess.get_providers())
        except Exception as e:
            # If CoreML fails, retry with CPU only
            if "CoreMLExecutionProvider" in chain:
                log.warning("Model '%s' failed with CoreML (%s), retrying with CPU...", name, e)
                try:
                    cpu_chain = [p for p in chain if p != "CoreMLExecutionProvider"]
                    sess = _try_load(cpu_chain)
                    log.info("Loaded ONNX model '%s' (%s) providers=%s (CoreML fallback)",
                             name, spec.purpose, sess.get_providers())
                except Exception as e2:
                    log.error("Failed to load model %s even with CPU fallback: %s", name, e2)
                    return None
            else:
                log.error("Failed to load model %s%s", name,
                          "" if sealed is not None else f" at {path_for(name)}: {e}")
                return None

        _sessions[name] = sess
        return sess


def run_onnx(name: str, sess, feed: Dict[str, object]):
    """Run an already-loaded ONNX session, downgrading that model to CPU-only — once, for
    the rest of this process — if it throws at RUNTIME rather than at load.

    load_onnx()'s own CoreML->CPU fallback only fires if the session fails to CONSTRUCT; a
    session that constructs fine but errors on every actual `run()` call (measured on a
    real cull: DINOv2's grouping embedding did exactly this, ~15-20s per failed call) sails
    straight past that check and pays the full CoreML failure cost on every single frame,
    forever, silently degraded to "no embedding" each time. This makes that a ONE-TIME cost:
    the first failure evicts and reloads the session CPU-only, then retries.
    """
    try:
        return sess.run(None, feed)
    except Exception as e:
        with _lock:
            already_downgraded = name in _cpu_only
            if not already_downgraded:
                _cpu_only.add(name)
                _sessions.pop(name, None)
        if already_downgraded:
            raise                                   # a real per-call failure, not a CoreML quirk
        log.warning("Model '%s' failed at RUNTIME on %s (%s) — downgrading to CPU-only for "
                   "the rest of this run so every remaining frame doesn't pay this cost",
                   name, sess.get_providers()[0] if sess.get_providers() else "?", e)
        cpu_sess = load_onnx(name)                  # reloads; _cpu_only now strips CoreML
        if cpu_sess is None:
            raise
        return cpu_sess.run(None, feed)


def load_insightface() -> Optional[object]:
    """Return a cached InsightFace FaceAnalysis app, or None if unavailable."""
    name = "insightface_analysis"
    with _lock:
        if name in _sessions:
            return _sessions[name]
        try:
            from insightface.app import FaceAnalysis
        except Exception:
            _warn_once(name, "insightface not installed")
            return None
        try:
            app = FaceAnalysis(
                name="buffalo_l",
                root=str(MODELS_DIR / "insightface"),
                providers=providers.provider_chain_for_session(),
            )
            app.prepare(ctx_id=0, det_size=(640, 640))
        except Exception as e:
            _warn_once(name, f"insightface prepare failed: {e}")
            return None
        _sessions[name] = app
        log.info("Loaded InsightFace analysis pack (buffalo_l)")
        return app


def _warn_once(name: str, reason: str) -> None:
    if name not in _missing_warned:
        _missing_warned.add(name)
        log.warning("Model '%s' unavailable (%s) — caller will use fallback.",
                    name, reason)


def status() -> Dict[str, dict]:
    """Introspection for the /health endpoint and tests."""
    return {
        name: {
            "label": spec.label or name,
            "purpose": spec.purpose,
            "module": spec.module,
            "kind": spec.kind,
            "available": is_available(name),
            # Does a live call-site actually read this weight? A model can be available
            # yet dormant (declared scaffolding); the UI uses this to avoid implying a
            # present-but-unread model changes anything.
            "consumed": spec.consumed,
            "path": str(path_for(name)),
        }
        for name, spec in REGISTRY.items()
    }
