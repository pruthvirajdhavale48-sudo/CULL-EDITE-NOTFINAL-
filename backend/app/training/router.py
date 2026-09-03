"""FastAPI routes for Module 3 — style training."""
from __future__ import annotations

import json
from typing import List, Optional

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
    # Model architecture: "full" (DINOv2-Large+SigLIP2-Large+V4, 2131 features),
    # "fast" (DINOv2-Base+V4, 979 features, 5.3x faster),
    # "v1" (48 handcrafted features, matches current StylePredictor inference)
    model_type: Optional[str] = "full"


@router.post("/train-catalog")
def api_train_catalog(body: TrainCatalogBody):
    """Admin: START training in the background. Poll /style/train-progress."""
    from .admin_train import start_training_async
    if not body.catalogs:
        raise HTTPException(400, "Select at least one catalog")
    if body.model_type not in ("full", "fast", "v1"):
        raise HTTPException(400, "model_type must be 'full', 'fast', or 'v1'")
    res = start_training_async(body.catalogs, aspects=body.aspects,
                               rebuild=bool(body.rebuild), model_type=body.model_type)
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


@router.get("/model-catalogs")
def api_model_catalogs():
    """Detailed catalog info with photo counts from training history."""
    from .manifest import get_manifest
    manifest = get_manifest()
    return {
        "total_photos": manifest.get("total_photos", 0),
        "total_catalogs": manifest.get("total_catalogs", 0),
        "catalogs": [
            {
                "name": c["name"],
                "photos": c.get("photos", 0),
                "first_trained": c.get("first_trained"),
                "last_trained": c.get("last_trained"),
                "path": c.get("path"),
                "completed": bool(c.get("first_trained"))  # True if catalog has been trained
            }
            for c in manifest.get("catalogs", [])
        ],
        "trainings": manifest.get("trainings", [])
    }


@router.delete("/model-data")
def api_reset_model_data():
    """Reset ALL training data — model, manifests, crop style, everything.
    
    Use this to start completely fresh. Returns summary of what was deleted.
    """
    from .train import NUMPY_MODEL, STATS_JSON, MANIFEST_JSON
    from .admin_train import STYLE_DIR, MODEL_MANIFEST
    from .crop_style import STYLE_PATH as CROP_STYLE_PATH
    from fastapi import HTTPException
    
    deleted = []
    errors = []
    
    # Model file
    if NUMPY_MODEL.exists():
        try:
            NUMPY_MODEL.unlink()
            deleted.append("model (style_ridge.npz)")
        except Exception as e:
            errors.append(f"model: {e}")
    
    # Model manifest
    if MODEL_MANIFEST.exists():
        try:
            MODEL_MANIFEST.unlink()
            deleted.append("manifest (style_model.json)")
        except Exception as e:
            errors.append(f"manifest: {e}")
    
    # Training manifest
    if MANIFEST_JSON.exists():
        try:
            MANIFEST_JSON.unlink()
            deleted.append("training manifest (training_manifest.json)")
        except Exception as e:
            errors.append(f"training manifest: {e}")
    
    # Stats
    if STATS_JSON.exists():
        try:
            STATS_JSON.unlink()
            deleted.append("stats (style_stats.json)")
        except Exception as e:
            errors.append(f"stats: {e}")
    
    # Crop style
    if CROP_STYLE_PATH.exists():
        try:
            CROP_STYLE_PATH.unlink()
            deleted.append("crop style")
        except Exception as e:
            errors.append(f"crop style: {e}")
    
    # Any other .npz or .json files in style dir (safety)
    for f in STYLE_DIR.glob("*.npz"):
        try:
            f.unlink()
            deleted.append(f"extra model: {f.name}")
        except Exception:
            pass
    for f in STYLE_DIR.glob("*.json"):
        if f.name not in ("style_model.json", "training_manifest.json", "style_stats.json"):
            try:
                f.unlink()
                deleted.append(f"extra: {f.name}")
            except Exception:
                pass
    
    if errors:
        raise HTTPException(500, f"Partial failure: {errors}; deleted: {deleted}")
    
    return {"ok": True, "deleted": deleted}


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


# --------------------------------------------------------------------------- #
# Catalog data quality — what a catalog can actually TEACH, before training on it.
#
# The admin UI used to take a list of .lrcat paths on trust. That is how the shipped
# model came to be trained on 145,333 photos whose `whites` had exactly ONE value: the
# catalogs looked like data and were a preset. This surfaces that BEFORE the hour of
# decoding, per slider, so "good for white balance, useless for whites" is visible
# rather than discovered afterwards in the weights.
# --------------------------------------------------------------------------- #
class InspectBody(BaseModel):
    catalogs: List[str]
    targets: Optional[List[str]] = None


@router.post("/inspect-catalogs")
def api_inspect_catalogs(body: InspectBody):
    """Per-catalog and per-slider verdict on whether there is anything to learn."""
    from .corpus import ALL_TARGETS, inspect_many
    if not body.catalogs:
        raise HTTPException(400, "no catalogs given")
    return inspect_many(body.catalogs, body.targets or ALL_TARGETS)


@router.get("/train-targets")
def api_train_targets():
    """The sliders this trainer knows about, for the UI to render without a hardcoded
    copy that can drift from the backend."""
    from .corpus import ALL_TARGETS, BASIC_TARGETS, MIN_EDITED, MIN_STD, WB_TARGETS
    label = {"temp_delta": "Temperature", "tint_delta": "Tint", "exposure": "Exposure",
             "contrast": "Contrast", "highlights": "Highlights", "shadows": "Shadows",
             "whites": "Whites", "blacks": "Blacks"}
    return {"wb": WB_TARGETS, "basic": BASIC_TARGETS, "all": ALL_TARGETS,
            "labels": {t: label.get(t, t) for t in ALL_TARGETS},
            "min_std": MIN_STD, "min_edited": MIN_EDITED}

