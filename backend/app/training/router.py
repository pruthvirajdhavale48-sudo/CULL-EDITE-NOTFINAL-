"""FastAPI routes for Module 3 — style training."""
from __future__ import annotations

import json
from typing import List, Optional, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .predict import StylePredictor
from .train import STATS_JSON, build_samples_from_catalog, train

router = APIRouter(prefix="/style", tags=["training"])


class TrainBody(BaseModel):
    catalogs: List[str]                 # .lrcat paths (read-only)
    lrdata_dirs: Optional[List[str]] = None  # matching Smart Preview .lrdata dirs
    val_frac: float = 0.2


@router.post("/train")
def api_train(body: TrainBody):
    samples = []
    lrdata = body.lrdata_dirs or [None] * len(body.catalogs)
    for cat, dat in zip(body.catalogs, lrdata):
        samples.extend(build_samples_from_catalog(cat, dat))
    if len(samples) < 4:
        raise HTTPException(400, f"Only {len(samples)} usable samples; need >=4. "
                                 "Check catalog paths and Smart Preview availability.")
    stats = train(samples, val_frac=body.val_frac)
    return stats


@router.get("/stats")
def api_stats():
    if not STATS_JSON.exists():
        raise HTTPException(404, "no trained model yet")
    return json.loads(STATS_JSON.read_text())


@router.get("/ready")
def api_ready():
    return {"ready": StylePredictor().ready}


# --- Admin training + model distribution ---------------------------------
class TrainCatalogBody(BaseModel):
    catalogs: List[str]          # .lrcat paths (edited photos + Smart Previews)
    # WHICH parts of the model to teach: any of "wb" | "exposure" | "profile".
    # Omitted/empty = train everything (the behaviour before aspects existed).
    aspects: Optional[List[str]] = None
    # Discard the existing model and fit from scratch on exactly these catalogs. The only
    # way to correct a model that has drifted — every other path preserves it.
    rebuild: bool = False


@router.post("/train-catalog")
def api_train_catalog(body: TrainCatalogBody):
    """Admin: START training in the background. Poll /style/train-progress."""
    from .admin_train import start_training_async
    if not body.catalogs:
        raise HTTPException(400, "Select at least one catalog")
    res = start_training_async(body.catalogs, aspects=body.aspects,
                               rebuild=bool(body.rebuild))
    if not res.get("ok"):
        raise HTTPException(400, res.get("error", "Could not start training"))
    return res


@router.get("/train-progress")
def api_train_progress():
    from .admin_train import train_state
    return train_state()


@router.post("/train-cancel")
def api_train_cancel():
    from .admin_train import cancel_training
    return cancel_training()


@router.get("/model-info")
def api_model_info():
    """Installed model + the learned crop/straighten style.

    `crop_style` is what lets the Edit panel stop calling AI Cropping "built-in rules ·
    not learned from your catalogs" once it HAS been trained. Absent/None means no usable
    style, so the panel's original wording is still the truthful one.
    """
    from .admin_train import local_model_info
    info = local_model_info()
    try:
        from .crop_style import load as _load_crop_style
        st = _load_crop_style()
        info["crop_style"] = st.to_dict() if st else None
    except Exception:                                # noqa: BLE001 — never break model-info
        info["crop_style"] = None
    return info


class InstallModelBody(BaseModel):
    url: str
    version: int
    manifest: Optional[dict] = None


@router.post("/install-model")
def api_install_model(body: InstallModelBody):
    """Download a published model and install it for the StylePredictor."""
    import urllib.request
    from .admin_train import install_model_bytes
    try:
        with urllib.request.urlopen(body.url, timeout=60) as r:
            data = r.read()
    except Exception as e:
        raise HTTPException(400, f"Download failed: {e}")
    if not data:
        raise HTTPException(400, "Empty model file")
    return install_model_bytes(data, body.version, body.manifest)


@router.get("/model-file")
def api_model_file():
    """Serve the trained model bytes so the admin UI can publish it."""
    from fastapi.responses import FileResponse
    from .train import NUMPY_MODEL
    if not NUMPY_MODEL.exists():
        raise HTTPException(404, "no trained model")
    return FileResponse(str(NUMPY_MODEL), media_type="application/octet-stream",
                        filename="style_ridge.npz")


@router.get("/train-aspects")
def api_train_aspects():
    """What the admin can train separately. The UI renders these — it must not hardcode
    the list, or it will drift from what the model actually has targets for."""
    from .admin_train import aspect_choices
    return {"aspects": aspect_choices()}
