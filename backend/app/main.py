"""FastAPI entrypoint — CullAndEdit backend on port 8765.

Launched as a child process by the Electron shell. Logs the selected ONNX
execution provider at startup and mounts each module's router as it is built.
"""
from __future__ import annotations

import logging
import os
import threading
import time

# Suppress OpenCV 5.x DNN warnings about setPreferableTarget not being supported
# by the new graph engine. These are cosmetic and don't affect functionality.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__, model_zoo, providers
from .catalog import router as catalog_router
from .config import BRAND, HOST, PORT, seed_everything
from .culling.router import router as culling_router
from .culling.router import settings_router as classification_settings_router
from .delivery.router import router as delivery_router
from .ingest.router import router as ingest_router
from .presets.router import router as presets_router
from .retouch.router import router as retouch_router
from .summary import router as summary_router
from .training.router import router as training_router
from .training.validation_router import router as validation_router
from .wb.router import router as wb_router
from .benchmark.router import router as benchmark_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("cullandedit")

app = FastAPI(title="CullAndEdit", version=__version__)

# The Electron renderer calls this service cross-origin (file:// in production,
# http://localhost:5173 in dev). Allow local origins only — the service still
# binds to 127.0.0.1, so nothing is exposed off the machine.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(file://.*|http://(localhost|127\.0\.0\.1)(:\d+)?)$",
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Module routers ---
# NOTE: FastAPI 0.139.0 has a bug in include_router, so we manually include routes
for _router in (
    ingest_router, culling_router, training_router, validation_router,
    wb_router, delivery_router, presets_router, retouch_router,
    summary_router, catalog_router, benchmark_router,
    classification_settings_router,
):
    for _route in _router.routes:
        app.router.routes.append(_route)

del _router, _route


# --- LAZY MODEL LOADING (fast startup) ---
_models_loading = False
_models_loaded = set()
_warmup_lock = threading.Lock()

# Head start given to the HTTP server before any warmup thread begins pulling ONNX graphs
# off disk, so the UI's first calls are answered promptly. Override with
# CULLEDIT_WARMUP_DELAY (seconds); 0 restores the old load-immediately behaviour.
try:
    _WARMUP_DELAY_S = float(os.environ.get("CULLEDIT_WARMUP_DELAY", "5"))
except ValueError:
    _WARMUP_DELAY_S = 5.0

# Critical models needed for basic functionality (load synchronously on first request)
_CRITICAL_MODELS = {
    "bisenet_parse",   # Layer 3 skin mask (WB)
    "modnet",          # Portrait matting (masking)
    "style_regressor", # WB V4 model
    "insightface",     # Face analysis (WB)
}

# Every model the zoo knows about. ONLY used by the opt-in CULLEDIT_WARMUP_ALL path
# below — never on the default startup path.
_ALL_MODELS = {
    "dinov2", "siglip2", "yunet", "bisenet_parse", "modnet",
    "style_regressor", "insightface", "yolo", "face_quality", "eye_state",
    "composition", "face_landmarker", "pose_landmarker", "horizon", "sam2",
    "diffusion_inpaint", "flyaway_unet", "lama", "gfpgan", "real_esrgan",
    "nima", "musiq", "maniqa", "aimv2", "curl",
}

def _ensure_model(name: str):
    """Lazy-load model on first access. Thread-safe."""
    if name in _models_loaded:
        return
    with _warmup_lock:
        if name in _models_loaded:
            return
        try:
            if name == "insightface":
                model_zoo.load_insightface()
            else:
                model_zoo.load_onnx(name)
            _models_loaded.add(name)
        except Exception as e:
            log.warning("Model %s failed to load: %s", name, e)

def _preload_critical():
    """Warm the few models the first cull/WB pass will need, once the server is up.

    Deliberately delayed. Loading ONNX graphs is heavy native + disk work, and starting it
    the instant uvicorn binds means the very first /health and /jobs calls queue behind it —
    the app looks hung exactly when the user is staring at it. A few seconds' head start
    costs nothing: these are a cache prime, not a precondition.
    """
    time.sleep(_WARMUP_DELAY_S)
    for name in _CRITICAL_MODELS:
        _ensure_model(name)


def _warmup_all():
    """Load the ENTIRE zoo. Opt-in only — see CULLEDIT_WARMUP_ALL below."""
    time.sleep(_WARMUP_DELAY_S)
    for name in sorted(_ALL_MODELS - _models_loaded):
        _ensure_model(name)
        time.sleep(0.05)      # leave the GIL alone between graphs


@app.on_event("startup")
def _startup() -> None:
    seed_everything()
    log.info("%s  v%s", BRAND, __version__)
    provider = providers.log_startup_provider()
    app.state.provider = provider
    
    # STARTUP WARMUP — critical models only.
    #
    # This block used to start a SECOND thread that walked the whole zoo (dinov2, siglip2,
    # sam2, lama, gfpgan, real_esrgan, diffusion_inpaint …) and loaded every graph before
    # anyone had asked for one — many gigabytes read off disk on every single launch. Both
    # threads then contended for the one `_warmup_lock`, so the loads serialised and the
    # server sat unresponsive behind them. MEASURED cold: `npm start` -> /health 200 took
    # ~376 s, and Electron's own readiness gate had long since given up.
    #
    # It was never needed. `_ensure_model` has no caller outside this module, and
    # `model_zoo.load_onnx` / `load_insightface` are already lazy, cached and thread-safe —
    # so a model nobody preloads simply loads on the first request that wants it, through
    # the same cache. The full sweep is now opt-in for anyone who would rather pay the cost
    # up front and have everything resident.
    threading.Thread(target=_preload_critical, daemon=True, name="warmup-critical").start()
    if os.environ.get("CULLEDIT_WARMUP_ALL") == "1":
        log.info("CULLEDIT_WARMUP_ALL=1 — preloading the entire model zoo in the background")
        threading.Thread(target=_warmup_all, daemon=True, name="warmup-all").start()


@app.on_event("shutdown")
def _shutdown() -> None:
    pass


@app.get("/health")
def health():
    return {
        "status": "ok",
        "brand": BRAND,
        "version": __version__,
        "provider": getattr(app.state, "provider", None),
    }


@app.get("/providers")
def providers_info():
    return {
        "onnxruntime": providers.onnxruntime_available(),
        "chain": providers.available_providers(),
        "selected": providers.preferred_provider(),
    }


@app.get("/models")
def models_info():
    return model_zoo.status()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
