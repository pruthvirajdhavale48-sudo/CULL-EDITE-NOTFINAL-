"""FastAPI entrypoint — CullAndEdit backend on port 8765.

Launched as a child process by the Electron shell. Logs the selected ONNX
execution provider at startup and mounts each module's router as it is built.
"""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__, model_zoo, providers
from .catalog import router as catalog_router
from .config import BRAND, HOST, PORT, seed_everything
from .culling.router import router as culling_router
from .delivery.router import router as delivery_router
from .ingest.router import router as ingest_router
from .presets.router import router as presets_router
from .retouch.router import router as retouch_router
from .summary import router as summary_router
from .training.router import router as training_router
from .wb.router import router as wb_router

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
app.include_router(ingest_router)  # Module 1
app.include_router(culling_router)  # Module 2
app.include_router(training_router)  # Module 3
app.include_router(wb_router)  # Module 4
app.include_router(delivery_router)  # Module 6
app.include_router(presets_router)  # Presets store
app.include_router(retouch_router)  # AI Retouch (Module 7)
app.include_router(summary_router)  # Home dashboard stats
app.include_router(catalog_router)  # Catalog / folder browsing


@app.on_event("startup")
def _startup() -> None:
    seed_everything()
    log.info("%s  v%s", BRAND, __version__)
    provider = providers.log_startup_provider()
    app.state.provider = provider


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
