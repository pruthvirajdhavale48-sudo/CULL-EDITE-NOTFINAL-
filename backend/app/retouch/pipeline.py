"""The retouch pipeline — orchestrates every step, caching each model so it loads once and is
reused across all images (1 or 5000).

Order (a step is skipped cleanly when its model is unavailable or its gate says so):
  1. BiSeNet face parse           -> regions (skin/eyes/lips/brows/hair/ears/neck)
  2. SAM2 mask refine             -> precise masks + stray-hair mask
  3. MirrorPPR skin retouch       -> ONLY if weights installed, else "Skin model unavailable"
  4. FireRed hair cleanup         -> flyaways/strays inside the hair mask (hairstyle preserved)
  5. LaMa inpaint                 -> fill where hair pixels were removed
  6. CodeFormer                   -> ONLY if face quality < threshold
  7. RealESRGAN                   -> ONLY if long edge < threshold

Guarantees: identical output size; EXIF + ICC profile carried through; edits confined to their
masks so eyes/brows/lashes/lips-makeup/jewelry/clothing/facial-shape are never touched.
Sliders (0-100) scale the strength of each learned step; texture_preserve / natural_look pull
the final result back toward the original to keep skin real (never plastic).
"""
from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .adapters import HairAdapter, SkinAdapter
from .config import CONFIG, RetouchConfig
from .detector import FaceParser
from .enhancer import Enhancer, face_quality
from .flyaway import FlyawayDetector
from .inference import describe
from .lama import LamaInpainter
from .masks import MaskEngine

# Production retouch engine (repo-root `retouch/` package): mole/freckle-protecting blemish
# removal, frequency-based dodge & burn, edge-aware skin smoothing. The app's skin step delegates
# to it so the Retouch sliders use the same engine everywhere. Falls back to the legacy path if
# the package can't be imported.
import sys as _sys
_ROOT = Path(__file__).resolve().parents[3]     # …/CULL&EDIT (repo root, holds retouch/)
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))
try:
    from retouch import RetouchParams as _RetouchParams
    from retouch import blemish_detector as _blemish
    from retouch import dodge_burn as _dodgeburn
    from retouch import skin_smoothing as _skinsmooth
    _ENGINE = True
except Exception:  # noqa: BLE001
    _ENGINE = False

log = logging.getLogger("cullandedit.retouch.pipeline")


@dataclass
class RetouchResult:
    image: Optional[np.ndarray]
    steps: Dict[str, str] = field(default_factory=dict)   # step -> what happened
    ok: bool = True
    error: Optional[str] = None


class RetouchPipeline:
    """Build ONCE; reuse for every image. All heavy models are lazy + cached inside the members."""

    def __init__(self, config: Optional[RetouchConfig] = None):
        self.cfg = config or CONFIG
        self.parser = FaceParser()
        self.masks = MaskEngine()
        self.flyaway = FlyawayDetector(self.masks)
        self.skin = SkinAdapter()
        self._parse_cache = {}          # img-hash -> (face_boxes, regions)
        self._fly_cache = {}            # (img-hash, strength) -> flyaway-removed full-res image
        self._body_cache = {}           # img-hash -> body-skin mask
        self._modnet = None
        self._modnet_tried = False
        self._warm_models()             # load LaMa in the background so first flyaway isn't slow

    def _warm_models(self):
        import threading

        def _warm():
            try:
                self.lama._load()       # load big-LaMa now, off the request path
            except Exception:           # noqa: BLE001
                pass
        threading.Thread(target=_warm, daemon=True).start()
        self.hair = HairAdapter()
        self.lama = LamaInpainter()
        self.enhancer = Enhancer()

    # --- status (for the UI) ------------------------------------------------ #
    def status(self) -> dict:
        return {
            "backend": describe(),
            "face_parse": self.parser.available(),
            "skin": self.skin.status(),
            "hair": self.hair.status(),
        }

    @staticmethod
    def _img_key(image: np.ndarray) -> str:
        import cv2
        import hashlib
        small = cv2.resize(image, (48, 48), interpolation=cv2.INTER_AREA)
        return hashlib.sha1(small.tobytes()).hexdigest() + f"_{image.shape}"

    def _parse_cached(self, image: np.ndarray):
        """(face_boxes, regions) for this image, cached so repeated previews of the same photo
        (every slider drag) don't re-run YuNet + per-face BiSeNet (~3-4s each time)."""
        key = self._img_key(image)
        hit = self._parse_cache.get(key)
        if hit is not None:
            return hit
        boxes = self.parser.face_boxes(image)
        regions = self.parser.parse_boxes(image, boxes) if boxes else None
        if len(self._parse_cache) > 4:
            self._parse_cache.clear()
        self._parse_cache[key] = (boxes, regions)
        return boxes, regions

    def _modnet_matte(self, image: np.ndarray):
        """MODNet portrait matte (person alpha 0..1) — reused from the shared model zoo."""
        if not self._modnet_tried:
            self._modnet_tried = True
            try:
                from .. import model_zoo
                self._modnet = model_zoo.load_onnx("modnet")
            except Exception:  # noqa: BLE001
                self._modnet = None
        sess = self._modnet
        if sess is None:
            return None
        import cv2
        h, w = image.shape[:2]
        ref = 512
        rw, rh = (ref, int(round(ref * h / w / 32) * 32)) if w <= h \
            else (int(round(ref * w / h / 32) * 32), ref)
        x = cv2.resize(image, (max(32, rw), max(32, rh))).astype(np.float32) / 127.5 - 1.0
        x = np.transpose(x, (2, 0, 1))[None]
        try:
            out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
            return cv2.resize(out[0, 0], (w, h))
        except Exception:  # noqa: BLE001
            return None

    def _body_skin_mask(self, image: np.ndarray, face_zone: np.ndarray) -> np.ndarray:
        """Exposed BODY skin (arms/neck/chest): the person matte ∩ skin-tone, minus the face —
        so the Body sliders reach the body, not clothes/hair. Cached per image."""
        key = self._img_key(image)
        if key in self._body_cache:
            return self._body_cache[key]
        import cv2
        matte = self._modnet_matte(image)
        h, w = image.shape[:2]
        if matte is None:
            body = np.zeros((h, w), dtype=bool)
        else:
            person = matte > 0.5
            ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
            cr, cb = ycrcb[..., 1], ycrcb[..., 2]
            skin_tone = (cr > 133) & (cr < 180) & (cb > 77) & (cb < 127)     # exposed skin, not cloth
            body = person & skin_tone & ~_dilate_bool(face_zone, 8)
            body = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN,
                                    np.ones((5, 5), np.uint8)).astype(bool)
        if len(self._body_cache) > 4:
            self._body_cache.clear()
        self._body_cache[key] = body
        return body

    def flyaway_only(self, image: np.ndarray, strength: int) -> np.ndarray:
        """Remove flyaways on a FULL-RES image (so fine baby hairs survive) and CACHE the result
        per (image, strength). The live preview calls this once per strength value, then applies
        the fast face/skin sliders on top — so detection stays high-quality without re-running on
        every unrelated slider drag."""
        if strength <= 0:
            return image
        # Cap the working resolution for a responsive preview (~2400px still leaves the face ~1000px,
        # so fine wisps survive). EXPORT does not use this — it runs flyaways full-res in process().
        import cv2
        cap = 2400
        if max(image.shape[:2]) > cap:
            sc = cap / max(image.shape[:2])
            image = cv2.resize(image, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        key = (self._img_key(image), int(strength))
        if self._fly_cache.get("k") == key:
            return self._fly_cache["v"]
        boxes, regions = self._parse_cached(image)
        out = image
        if boxes and regions is not None:
            mask, _ = self.flyaway.detect(image, regions.get("hair"), regions, boxes, int(strength))
            if mask.any():
                filled = self.lama.inpaint(image, _dilate_bool(mask, 2))
                out = _feather_blend(image, filled, mask, 2)
        self._fly_cache = {"k": key, "v": out}
        return out

    # --- one image ---------------------------------------------------------- #
    def process(self, image: np.ndarray, sliders: Optional[dict] = None,
                fast: bool = False) -> RetouchResult:
        """fast=True is the live-preview path: reuses cached face parse, skips the export-only
        quality steps (CodeFormer/RealESRGAN) and detects flyaways at a lower resolution — so
        dragging a slider re-renders in ~1s instead of re-running the whole heavy pipeline."""
        s = _sliders(self.cfg, sliders)
        steps: Dict[str, str] = {}
        try:
            original = image.copy()
            h, w = image.shape[:2]

            # Step 1 — face parse. Cached per-image so slider changes don't re-run YuNet+BiSeNet.
            face_boxes, regions = self._parse_cached(image)
            face_zone = _face_zone(face_boxes, (h, w))
            if face_zone is None:
                steps["face"] = ("face model unavailable" if not self.parser.available()
                                 else "no face detected") + " — returned original"
                return RetouchResult(image=original, steps=steps, ok=True)
            if regions is None:
                steps["parse"] = "face parse unavailable — returned original"
                return RetouchResult(image=original, steps=steps, ok=True)
            steps["face"] = f"{len(face_boxes)} face(s)"

            # Step 2 — masks. Skin uses the BiSeNet mask directly (SAM2 refine cost ~seconds for a
            # marginal edge gain, and the result is soft-blended anyway); flyaways at hi-res.
            skin_mask = regions.get("skin") & face_zone
            if s["hair_cleanup"] > 0:
                stray, _ = self.flyaway.detect(image, regions.get("hair"), regions,
                                               face_boxes, s["hair_cleanup"], fast=fast)
            else:
                stray = np.zeros((h, w), dtype=bool)
            steps["masks"] = f"skin={int(skin_mask.sum())}px flyaways={int(stray.sum())}px"

            # Step 3 — skin retouch via the production engine (retouch/): mole/freckle-protecting
            # blemish removal + frequency-based dodge & burn + edge-aware smoothing. Driven by the
            # granular sliders; confined to the skin mask; texture preserved.
            img = image
            if _ENGINE and skin_mask.any() and s["skin_strength"] > 0:
                p = _params_from_sliders(s)
                if p.blemish > 0:
                    remove, protected = _blemish.detect(img, skin_mask, p)
                    if remove.any():
                        m = _dilate_bool(remove, 2)
                        if fast:                              # live preview: fast Telea on tiny spots
                            import cv2
                            filled = cv2.inpaint(img, m.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
                        else:                                 # export: LaMa for best texture
                            filled = self.lama.inpaint(img, m)
                        img = _feather_blend(img, filled, remove, 2)
                    steps["blemish"] = f"removed={int(remove.sum())}px protected={int(protected.sum())}px"
                if p.dodge_burn > 0:
                    img = _dodgeburn.apply(img, skin_mask, p)
                if p.skin_smooth > 0 or p.shine > 0:
                    img = _skinsmooth.apply(img, skin_mask, p)
                steps["skin"] = "engine: blemish+dodgeburn+smooth"
            elif s["skin_strength"] > 0:                      # legacy fallback
                out, applied, msg = self.skin.retouch(img, skin_mask,
                                                       params={"strength": s["skin_strength"],
                                                               "texture_preserve": s["texture_preserve"],
                                                               "shine_reduction": s["shine_reduction"]})
                if applied:
                    img = _blend_in_mask(image, out, skin_mask, s["skin_strength"] / 100.0)
                steps["skin"] = msg
            else:
                steps["skin"] = "skin_strength=0 (off)"

            # Step 3c — BODY skin (arms / neck / chest): MODNet person matte ∩ skin-tone, minus the
            # face, so the Body sliders reach the body (not clothes/hair). Same engine as the face.
            if _ENGINE and (s.get("body_smoothen", 0) > 0 or s.get("body_blemish", 0) > 0):
                body_mask = self._body_skin_mask(image, face_zone)
                if body_mask.any():
                    bp = _params_from_sliders(s, body=True)
                    if bp.blemish > 0:
                        rem, _ = _blemish.detect(img, body_mask, bp)
                        if rem.any():
                            mm = _dilate_bool(rem, 2)
                            if fast:
                                import cv2
                                filled = cv2.inpaint(img, mm.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
                            else:
                                filled = self.lama.inpaint(img, mm)
                            img = _feather_blend(img, filled, rem, 2)
                    if bp.dodge_burn > 0:
                        img = _dodgeburn.apply(img, body_mask, bp)
                    if bp.skin_smooth > 0:
                        img = _skinsmooth.apply(img, body_mask, bp)
                    steps["body"] = f"body skin={int(body_mask.sum())}px"

            # Step 3b — per-region cosmetic ops (teeth / eyes / face brighten), each a no-op at 0.
            from .regionfx import brighten_face, eyes, teeth
            r0 = img
            img = teeth(img, regions.label_map, s["teeth_brighten"], s["teeth_whiten"])
            img = eyes(img, regions.masks, regions.label_map, s["eye_brighten"], s["eye_bags"])
            img = brighten_face(img, regions.get("face") & face_zone, s["face_brighten"])
            if not np.array_equal(img, r0):
                steps["regions"] = "teeth/eyes/brighten applied"

            # Step 4/5 — hair cleanup, confined to the stray-hair mask.
            pre_hair = img
            if s["hair_cleanup"] > 0 and stray.any():
                if self.hair.firered.runnable_here():
                    # FireRed edits the strays, then real LaMa fills any pixels it removed.
                    out, applied, msg = self.hair.cleanup(img, stray, strength=s["hair_cleanup"] / 100.0)
                    img = out if applied else img
                    steps["hair"] = msg
                    removed = stray & _changed(pre_hair, img, thresh=8)
                    if removed.any():
                        img = self.lama.inpaint(img, removed)
                        steps["inpaint"] = f"LaMa filled {int(removed.sum())}px"
                else:
                    # No FireRed here: remove flyaways with real big-LaMa, feathered so the seam
                    # is invisible and hair TEXTURE outside the mask stays pixel-exact.
                    filled = self.lama.inpaint(img, _dilate_bool(stray, 2))
                    img = _feather_blend(img, filled, stray, radius=2)
                    steps["hair"] = f"Hair: LaMa removed {int(stray.sum())}px flyaways (hi-res)"
            else:
                steps["hair"] = "no strays / hair_cleanup=0"

            # Steps 6-7 — CodeFormer + RealESRGAN are export-only quality passes (slow); the live
            # preview skips them so slider feedback is instant.
            if not fast:
                img, cf_applied, cf_msg = self.enhancer.maybe_restore_face(img, regions.get("face"),
                                                                           boxes=face_boxes)
                steps["codeformer"] = cf_msg
                img, esr_applied, esr_msg = self.enhancer.maybe_upscale(img)
                steps["realesrgan"] = esr_msg

            # Natural-look pull-back (only when asked) + identical size guarantee.
            if s["natural_look"] > 0:
                img = _natural_pullback(original, img, s["natural_look"] / 100.0)
            if img.shape[:2] != (h, w):
                import cv2
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LANCZOS4)
            return RetouchResult(image=img, steps=steps, ok=True)
        except Exception as e:  # noqa: BLE001
            log.exception("retouch failed")
            return RetouchResult(image=image, steps=steps, ok=False, error=str(e))

    # --- files (EXIF / ICC preserved) --------------------------------------- #
    def process_file(self, src: str, dst: str, sliders: Optional[dict] = None,
                     export: Optional[dict] = None) -> RetouchResult:
        """export: {"quality": 1..100, "color_space": "sRGB"|"keep"}. EXIF is always carried;
        ICC is carried when keeping the source space, or replaced with sRGB when requested."""
        from PIL import Image
        export = export or {}
        with Image.open(src) as im:
            exif = im.info.get("exif")
            icc = im.info.get("icc_profile")
            fmt = (im.format or "").upper()
            rgb = np.asarray(im.convert("RGB"))
        res = self.process(rgb, sliders)
        if res.image is None:
            return res
        out = Image.fromarray(res.image)
        save_kwargs = {}
        if exif:
            save_kwargs["exif"] = exif
        # Colour management: keep the source profile, or convert/tag to sRGB on request.
        if str(export.get("color_space", "keep")).lower().startswith("srgb"):
            srgb = _srgb_icc()
            if icc and srgb:
                out = _convert_to_srgb(out, icc)
            if srgb:
                save_kwargs["icc_profile"] = srgb
        elif icc:
            save_kwargs["icc_profile"] = icc
        ext = Path(dst).suffix.lower()
        if ext in (".jpg", ".jpeg"):
            save_kwargs.update(quality=int(export.get("quality", 95)), subsampling=0)
        if ext in (".tif", ".tiff"):
            save_kwargs.setdefault("compression", "tiff_lzw")
        out.save(dst, **save_kwargs)
        return res

    # --- batching: 1 .. 5000 images ---------------------------------------- #
    def process_batch(self, pairs: List[tuple], sliders: Optional[dict] = None,
                      progress_cb=None, export: Optional[dict] = None) -> List[RetouchResult]:
        """pairs: [(src, dst), ...]. Models load once (shared); files run across a small thread
        pool (GPU work is serialised inside the models; threads overlap I/O + pre/post)."""
        results: List[Optional[RetouchResult]] = [None] * len(pairs)
        done = 0
        workers = max(1, self.cfg.num_workers)

        def _one(i_pair):
            i, (src, dst) = i_pair
            return i, self.process_file(src, dst, sliders, export)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, res in ex.map(_one, list(enumerate(pairs))):
                results[i] = res
                done += 1
                if progress_cb:
                    progress_cb(done, len(pairs), Path(pairs[i][0]).name)
        return results  # type: ignore


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
# The granular, per-effect sliders the editor UI exposes (all default 0 = no change).
_GRANULAR = ["acne", "blemish", "freckles", "forehead", "smile_lines", "teeth_brighten",
             "teeth_whiten", "face_brighten", "smoothen", "remove_shine", "glass_glare",
             "eye_brighten", "eye_bags", "flyaways", "body_smoothen", "body_blemish",
             "cloth_dewrinkle"]


def _sliders(cfg: RetouchConfig, override: Optional[dict]) -> dict:
    """Accepts either the granular editor sliders (acne/smoothen/teeth_whiten/…) or the legacy
    core knobs (skin_strength/hair_cleanup/…). Granular values drive the core knobs the pipeline
    steps read, unless a core knob is passed explicitly (back-compat)."""
    s = {k: 0 for k in _GRANULAR}
    s.update({"texture_preserve": 70, "natural_look": 0,
              "skin_strength": 0, "hair_cleanup": 0, "shine_reduction": 0})
    ov = override or {}
    for k, v in ov.items():
        if k in s and v is not None:
            s[k] = int(max(0, min(100, v)))
    if "skin_strength" not in ov:   # face + body smoothing / blemish / wrinkle all feed the skin engine
        s["skin_strength"] = max(s["smoothen"], s["acne"], s["blemish"], s["freckles"],
                                 s["forehead"], s["smile_lines"], s["body_smoothen"], s["body_blemish"])
    if "shine_reduction" not in ov:
        s["shine_reduction"] = s["remove_shine"]
    if "hair_cleanup" not in ov:
        s["hair_cleanup"] = s["flyaways"]
    return s


def _params_from_sliders(s: dict, body: bool = False):
    """Map the granular UI sliders (0..100) to the production engine's RetouchParams. FACE and BODY
    are separated so the Body sliders act on the body-skin mask, not the face."""
    def g(k):
        return float(s.get(k, 0) or 0)
    tex = float(s.get("texture_preserve", 70)) / 100.0
    if body:
        return _RetouchParams(skin_smooth=g("body_smoothen") / 100.0, texture_preserve=tex,
                              blemish=g("body_blemish") / 100.0,
                              dodge_burn=g("body_smoothen") / 100.0 * 0.5, shine=0.0)
    smooth = max(g("smoothen"), g("forehead"), g("smile_lines"), 0.6 * g("freckles")) / 100.0
    dodge = max(g("smoothen"), g("forehead"), g("smile_lines")) / 100.0 * 0.7
    return _RetouchParams(skin_smooth=smooth, texture_preserve=tex,
                          blemish=max(g("acne"), g("blemish")) / 100.0,
                          dodge_burn=dodge, shine=g("remove_shine") / 100.0)


def _blend_in_mask(orig: np.ndarray, edited: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    m = (mask.astype(np.float32) * float(np.clip(alpha, 0, 1)))[..., None]
    return np.clip(orig.astype(np.float32) * (1 - m) + edited.astype(np.float32) * m, 0, 255).astype(np.uint8)


def _natural_pullback(orig: np.ndarray, edited: np.ndarray, natural: float) -> np.ndarray:
    """natural=1 -> keep more of the original (never over-retouch). Only meaningful if sizes match."""
    if orig.shape != edited.shape:
        return edited
    keep = 0.15 + 0.35 * float(np.clip(natural, 0, 1))   # 15%..50% original mixed back
    return np.clip(edited.astype(np.float32) * (1 - keep) + orig.astype(np.float32) * keep, 0, 255).astype(np.uint8)


def _srgb_icc() -> Optional[bytes]:
    """Bytes of an sRGB ICC profile (for tagging exported files), or None if unavailable."""
    try:
        from PIL import ImageCms
        return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    except Exception:
        return None


def _convert_to_srgb(im, src_icc: bytes):
    """Convert a PIL image from its embedded profile to sRGB (colour-accurate, not just tagged)."""
    try:
        from PIL import ImageCms
        src = ImageCms.ImageCmsProfile(io.BytesIO(src_icc))
        dst = ImageCms.createProfile("sRGB")
        return ImageCms.profileToProfile(im, src, dst, outputMode="RGB")
    except Exception:
        return im


def _face_zone(boxes: list, shape) -> Optional[np.ndarray]:
    """Boolean mask = union of YuNet face boxes, padded ~40% so forehead/hair/neck/chin are
    included. Returns None when there are no faces (=> retouch nothing). This is the hard guard
    that keeps every edit on people and off the background."""
    if not boxes:
        return None
    h, w = shape
    zone = np.zeros((h, w), dtype=bool)
    for (x, y, bw, bh) in boxes:
        px, py = int(bw * 0.40), int(bh * 0.55)          # more headroom for hair/forehead
        x0, y0 = max(0, x - px), max(0, y - py)
        x1, y1 = min(w, x + bw + px), min(h, y + bh + py)
        if x1 > x0 and y1 > y0:
            zone[y0:y1, x0:x1] = True
    return zone if zone.any() else None


def _dilate_bool(m: np.ndarray, k: int) -> np.ndarray:
    import cv2
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)


def _feather_blend(orig: np.ndarray, filled: np.ndarray, mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Blend `filled` into `orig` over `mask` with a soft (Gaussian-feathered) edge, so the inpaint
    has no visible seam and everything outside the feather stays exactly the original pixels."""
    import cv2
    m = _dilate_bool(mask, radius).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), radius)[..., None]
    return np.clip(orig.astype(np.float32) * (1 - m) + filled.astype(np.float32) * m, 0, 255).astype(np.uint8)


def _changed(a: np.ndarray, b: np.ndarray, thresh: int = 8) -> np.ndarray:
    if a.shape != b.shape:
        return np.zeros(a.shape[:2], dtype=bool)
    return (np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) > thresh)


# Process-wide singleton so the app loads models once.
_PIPELINE: Optional[RetouchPipeline] = None


def get_pipeline() -> RetouchPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = RetouchPipeline()
    return _PIPELINE
