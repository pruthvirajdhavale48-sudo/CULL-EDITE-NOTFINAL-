"""FastAPI routes for the AI Retouch subsystem.

Endpoints:
  GET  /retouch/status               backend + per-model availability (for the UI)
  POST /retouch/download             fetch models (all or a subset) in the background
  POST /retouch/preview              retouch ONE image -> written output path + step trace
  POST /retouch/run                  batch retouch [(src,dst), ...] with a progress trace

The pipeline runs even with NO models installed (it degrades to a graceful pass-through and
reports each step), so the UI always works — exactly as required.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import List, Optional

import hashlib
import io
import time

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel

from .config import CONFIG
from .downloader import ensure_all, is_present
from .inference import describe
from .pipeline import get_pipeline

log = logging.getLogger("cullandedit.retouch.router")
router = APIRouter(prefix="/retouch", tags=["retouch"])

_IMG_EXTS_LOAD = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
# tiny in-memory cache of rendered live-previews, keyed by (path, sliders) hash
_preview_cache: dict = {}

# background download state (single job at a time is plenty for model pulls)
_dl_lock = threading.Lock()
_dl_state = {"running": False, "results": [], "error": None}


class Sliders(BaseModel):
    # granular editor sliders (0..100, all default = no change)
    acne: Optional[int] = None
    blemish: Optional[int] = None
    freckles: Optional[int] = None
    forehead: Optional[int] = None
    smile_lines: Optional[int] = None
    teeth_brighten: Optional[int] = None
    teeth_whiten: Optional[int] = None
    face_brighten: Optional[int] = None
    smoothen: Optional[int] = None
    remove_shine: Optional[int] = None
    glass_glare: Optional[int] = None
    eye_brighten: Optional[int] = None
    eye_bags: Optional[int] = None
    flyaways: Optional[int] = None
    body_smoothen: Optional[int] = None
    body_blemish: Optional[int] = None
    cloth_dewrinkle: Optional[int] = None
    # legacy core knobs (still accepted for back-compat)
    skin_strength: Optional[int] = None
    hair_cleanup: Optional[int] = None
    texture_preserve: Optional[int] = None
    natural_look: Optional[int] = None
    shine_reduction: Optional[int] = None


class PreviewBody(BaseModel):
    src: str
    dst: Optional[str] = None
    sliders: Optional[Sliders] = None


class RunBody(BaseModel):
    pairs: List[List[str]]          # [[src, dst], ...]
    sliders: Optional[Sliders] = None


class DownloadBody(BaseModel):
    keys: Optional[List[str]] = None
    force: bool = False


class RunFolderBody(BaseModel):
    folder: Optional[str] = None          # a folder to enumerate, OR
    files: Optional[List[str]] = None     # explicit files (dropped photos)
    out_dir: Optional[str] = None
    fmt: Optional[str] = None             # export format: "jpg" | "png" | "tiff" | None (keep)
    quality: int = 95                     # JPEG quality 1..100
    color_space: str = "sRGB"             # "sRGB" | "keep"
    conflict: str = "suffix"              # "suffix" | "overwrite" | "skip"
    sliders: Optional[Sliders] = None


_IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
# background run state (one folder run at a time)
_run_lock = threading.Lock()
_run_state = {"running": False, "done": 0, "total": 0, "out_dir": None, "error": None}


def _sliders(s: Optional[Sliders]) -> dict:
    return {k: v for k, v in (s.dict() if s else {}).items() if v is not None}


def _runs_here(key: str, spec, present: bool) -> tuple:
    """(runs_here: bool, note: str) — is this model actually usable on THIS machine, and why not.
    Distinguishes 'weights on disk' from 'will run', so the UI never over-promises."""
    if not present:
        return False, ""
    if key == "firered":
        try:
            import glob
            import os
            import psutil
            gb = sum(os.path.getsize(f) for f in
                     glob.glob(os.path.join(str(spec.dir), "**", "*.safetensors"),
                               recursive=True)) / 1e9
            ram = psutil.virtual_memory().total / 1e9
            if gb > (ram - 4):
                return False, f"downloaded ({gb:.0f} GB) · needs ~{gb+4:.0f} GB RAM · hair→inpaint here"
        except Exception:
            pass
        return True, "ready"
    if key == "codeformer":
        try:
            from .vendor.codeformer import CodeFormer  # noqa: F401 — torch-only, no basicsr
            return True, "ready"
        except Exception as e:  # noqa: BLE001
            return False, f"weights on disk · arch load failed ({type(e).__name__})"
    return True, "ready"


@router.get("/status")
def api_status():
    p = get_pipeline()
    models = {}
    for key, spec in CONFIG.registry.items():
        present = is_present(spec)
        if key == "mirrorppr":
            present = p.skin.available()
        elif key == "bisenet":
            # Parsing is served by the app's SHARED bisenet ONNX (model_zoo), so it is available
            # even when the retouch copy isn't downloaded.
            present = present or p.parser.available()
        runs_here, note = _runs_here(key, spec, present)
        models[key] = {
            "present": present,
            "runs_here": runs_here,
            "note": note,
            "verified_source": spec.verified,
            "source": spec.source or None,
            "optional": spec.optional,
        }
    st = p.status()
    st["models"] = models
    st["download"] = {"running": _dl_state["running"], "error": _dl_state["error"]}
    st["backend_detail"] = describe()
    try:
        from ..ai.hair_matting import HairMatting
        st["hair_matting"] = HairMatting.status()        # STEP 12/13 — settings + load state
    except Exception:  # noqa: BLE001
        pass
    return st


@router.post("/download")
def api_download(body: DownloadBody = DownloadBody()):
    with _dl_lock:
        if _dl_state["running"]:
            return {"started": False, "already_running": True}
        _dl_state.update(running=True, results=[], error=None)

    def _work():
        try:
            res = ensure_all(force=body.force, keys=body.keys)
            _dl_state["results"] = [r.__dict__ for r in res]
        except Exception as e:  # noqa: BLE001
            _dl_state["error"] = str(e)
        finally:
            _dl_state["running"] = False

    threading.Thread(target=_work, daemon=True).start()
    return {"started": True}


def _load_rgb(path: str):
    from PIL import Image
    p = Path(path)
    if not p.is_file() or p.suffix.lower() not in _IMG_EXTS_LOAD:
        raise HTTPException(404, f"not an image: {path}")
    with Image.open(p) as im:
        return im.convert("RGB")


def _jpeg(im, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


@router.get("/image")
def api_image(path: str = Query(...), w: int = Query(0)):
    """Serve a LOCAL image file (optionally downscaled to width `w`) so the editor can show a big
    preview and filmstrip thumbnails from dropped paths — no job/catalog needed."""
    im = _load_rgb(path)
    if w and im.width > w:
        im = im.resize((w, max(1, round(im.height * w / im.width))))
    return Response(content=_jpeg(im), media_type="image/jpeg",
                    headers={"Cache-Control": "no-cache"})


@router.get("/flyaway-debug")
def api_flyaway_debug(path: str = Query(...), strength: int = Query(60), w: int = Query(1400)):
    """Debug overlay for flyaway detection (F9 in the editor): tints the refined HAIR mask green,
    the search BOUNDARY blue, and the detected FLYAWAYS red, over the photo."""
    import numpy as np
    from PIL import Image
    im = _load_rgb(path)
    rgb = np.asarray(im).copy()                      # detect at FULL res (wisps are sub-pixel small)
    p = get_pipeline()
    boxes, reg = p._parse_cached(rgb)
    n = 0
    if reg is not None:
        mask, dbg = p.flyaway.detect(rgb, reg.get("hair"), reg, boxes, int(strength), want_debug=True)
        n = int(mask.sum())
        rgb = _tint(rgb, dbg.get("hair"), (60, 200, 90), 0.28)
        rgb = _tint(rgb, dbg.get("boundary"), (60, 130, 235), 0.30)
        rgb = _tint(rgb, mask, (255, 40, 40), 0.85)
    out = Image.fromarray(rgb)
    if w and out.width > w:                          # shrink only the overlay for display
        out = out.resize((w, max(1, round(out.height * w / out.width))))
    return Response(content=_jpeg(out), media_type="image/jpeg",
                    headers={"Cache-Control": "no-cache", "X-Flyaway-Px": str(n)})


def _tint(img, mask, color, alpha):
    import numpy as np
    if mask is None or not mask.any():
        return img
    m = (mask[..., None].astype(np.float32)) * float(alpha)
    col = np.array(color, dtype=np.float32)
    return np.clip(img.astype(np.float32) * (1 - m) + col * m, 0, 255).astype(np.uint8)


@router.get("/list")
def api_list(folder: str = Query(...)):
    """List image files in a folder (non-recursive) so the editor can show them in the filmstrip."""
    d = Path(folder)
    if not d.is_dir():
        raise HTTPException(404, f"not a folder: {folder}")
    files = [str(p) for p in sorted(d.iterdir())
             if p.is_file() and p.suffix.lower() in _IMG_EXTS_LOAD]
    return {"folder": folder, "files": files}


@router.get("/faces")
def api_faces(path: str = Query(...)):
    """YuNet face boxes (for the 'Show Face Frame' overlay), in the ORIGINAL image's pixel space."""
    import numpy as np
    im = _load_rgb(path)
    boxes = get_pipeline().parser.face_boxes(np.asarray(im))
    return {"width": im.width, "height": im.height,
            "faces": [{"x": int(x), "y": int(y), "w": int(w), "h": int(h)} for (x, y, w, h) in boxes]}


class LivePreviewBody(BaseModel):
    src: str
    sliders: Optional["Sliders"] = None
    subject: Optional[str] = None       # All Subjects / Masculine / ... (advisory)
    w: int = 1400                       # render width for the editor preview


@router.post("/preview-live")
def api_preview_live(body: LivePreviewBody):
    """Retouch ONE image in-memory and return the rendered JPEG bytes directly (no file written),
    downscaled to `w` for a snappy editor preview. Cached by (path, sliders, w)."""
    import numpy as np
    sl = _sliders(body.sliders)
    key = hashlib.sha1(f"{body.src}|{sorted(sl.items())}|{body.w}".encode()).hexdigest()
    hit = _preview_cache.get(key)
    if hit:
        return Response(content=hit, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})
    from PIL import Image
    p = get_pipeline()
    im = _load_rgb(body.src)
    # Stage 1 — flyaways at FULL resolution (fine baby hairs are sub-pixel once downscaled), cached
    # per strength so it doesn't recompute on every unrelated slider drag.
    fw = int(sl.get("flyaways", 0) or 0)
    base = np.asarray(im)
    if fw > 0:
        base = p.flyaway_only(base, fw)
    # Stage 2 — downscale to the display size and run the fast face/skin sliders on top.
    work = Image.fromarray(base)
    if body.w and work.width > body.w:
        work = work.resize((body.w, max(1, round(work.height * body.w / work.width))))
    rgb = np.asarray(work)
    rest = {k: v for k, v in sl.items() if k != "flyaways"}
    res = p.process(rgb, rest, fast=True)
    out = Image.fromarray(res.image if res.image is not None else rgb)
    data = _jpeg(out)
    if len(_preview_cache) > 24:
        _preview_cache.clear()
    _preview_cache[key] = data
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "no-cache", "X-Retouch-Steps": ";".join(res.steps.values())[:400]})


@router.post("/preview")
def api_preview(body: PreviewBody):
    src = Path(body.src)
    if not src.is_file():
        raise HTTPException(404, f"source not found: {body.src}")
    dst = body.dst or str(src.with_name(src.stem + "_retouched" + src.suffix))
    res = get_pipeline().process_file(str(src), dst, _sliders(body.sliders))
    if not res.ok:
        raise HTTPException(500, res.error or "retouch failed")
    return {"src": str(src), "dst": dst, "steps": res.steps}


@router.get("/run-progress")
def api_run_progress():
    return dict(_run_state)


_FMT_EXT = {"jpg": ".jpg", "jpeg": ".jpg", "png": ".png", "tif": ".tif", "tiff": ".tif"}


@router.post("/run-folder")
def api_run_folder(body: RunFolderBody):
    # Source images: an explicit file list (dropped photos) OR a folder to enumerate.
    if body.files:
        srcs = [Path(f) for f in body.files
                if Path(f).is_file() and Path(f).suffix.lower() in _IMG_EXTS]
        base = srcs[0].parent if srcs else Path(".")
    elif body.folder and Path(body.folder).is_dir():
        folder = Path(body.folder)
        srcs = [p for p in sorted(folder.iterdir())
                if p.is_file() and p.suffix.lower() in _IMG_EXTS]
        base = folder
    else:
        raise HTTPException(404, "no folder or files given")
    if not srcs:
        raise HTTPException(400, "no JPEG/PNG/TIFF images given")
    out = Path(body.out_dir) if body.out_dir else (base / "retouched")
    out.mkdir(parents=True, exist_ok=True)
    ext = _FMT_EXT.get((body.fmt or "").lower())   # None => keep each source's extension

    # Resolve output paths honouring the conflict policy.
    pairs = []
    skipped = 0
    for p in srcs:
        dst = out / (p.stem + (ext or p.suffix))
        if dst.exists():
            if body.conflict == "skip":
                skipped += 1
                continue
            if body.conflict == "suffix":
                n = 1
                while dst.exists():
                    dst = out / f"{p.stem}-{n}{ext or p.suffix}"
                    n += 1
            # "overwrite": use dst as-is
        pairs.append((str(p), str(dst)))
    if not pairs:
        raise HTTPException(400, "all files skipped (conflicts) — nothing to export")

    export = {"quality": int(body.quality), "color_space": body.color_space}
    with _run_lock:
        if _run_state["running"]:
            return {"started": False, "already_running": True}
        _run_state.update(running=True, done=0, total=len(pairs), out_dir=str(out),
                          error=None, skipped=skipped)
    sliders = _sliders(body.sliders)

    def _work():
        try:
            def cb(done, total, _name):
                _run_state.update(done=done, total=total)
            get_pipeline().process_batch(pairs, sliders, progress_cb=cb, export=export)
        except Exception as e:  # noqa: BLE001
            _run_state["error"] = str(e)
        finally:
            _run_state["running"] = False

    threading.Thread(target=_work, daemon=True).start()
    return {"started": True, "total": len(pairs), "out_dir": str(out), "skipped": skipped}


@router.post("/run")
def api_run(body: RunBody):
    pairs = [(p[0], p[1]) for p in body.pairs if len(p) == 2]
    if not pairs:
        raise HTTPException(400, "no valid (src, dst) pairs")
    results = get_pipeline().process_batch(pairs, _sliders(body.sliders))
    return {
        "count": len(results),
        "ok": sum(1 for r in results if r and r.ok),
        "results": [{"ok": r.ok, "steps": r.steps, "error": r.error} for r in results],
    }
