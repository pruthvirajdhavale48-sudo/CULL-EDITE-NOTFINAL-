"""AI Auto-Straightening.

    from app.straighten import auto_straighten, StraightenSettings
    result = auto_straighten("/path/to/photo.jpg")
    result.applied_rotation   # degrees; 0.0 when it declined to rotate
    result.crop_rectangle     # only when it DID rotate

Pipeline, in order, with everything after step 1 sharing the same decoded frame:

    1. decode + downscale            once, to `settings.work_px`
    2. faces      (YuNet)            eye-line roll — free, already run for culling
    3. lines + vp (LSD + RANSAC)     structural roll; segments on people excluded
    4. scene                         portrait / architecture / landscape / …
    5. pose       (MediaPipe)        shoulder line — only when faces came back weak
    6. fuse                          scene-adaptive weights → angle + confidence
    7. decide                        confidence gate, ±max_rotation, min_rotation
    8. crop                          ONLY if step 7 actually rotated

Design notes worth knowing before you change anything:

  * **It refuses far more often than it rotates.** A wrong rotation is destructive and
    invisible until the photographer opens Lightroom; a missed 0.5° tilt costs nothing.
    Every gate here is set to fail closed.

  * **Nothing is a hard dependency.** MediaPipe missing → the pose estimator switches
    itself off. YuNet missing → faces contribute nothing. OpenCV without LSD → FLD.
    The module degrades signal by signal; it never raises into the caller.

  * **Cost.** ~30-45 ms/image on the 1800px previews the ingest already produced, so a
    5,000-image gallery costs ~2-4 minutes on the thread pool. That budget is the
    reason SAM 2 / DINOv2 / YOLO aren't in the hot path: they'd add hours for a signal
    the geometry already provides. They plug in behind the same `Estimate` interface
    if that trade ever changes.
"""
from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from . import crop as crop_mod
from . import fuse as fuse_mod
from . import scene as scene_mod
from .crop import (CropRect, aspect_crop as _aspect_crop_wh, crop_cuts_subject,
                   inscribed_crop as _inscribed_crop_wh, largest_inscribed_rect)
from .estimators import faces as faces_mod
from .estimators import lines as lines_mod
from .estimators import pose as pose_mod
from .result import Estimate, StraightenResult
from .settings import DEFAULT_WEIGHTS, SCENES, StraightenSettings

log = logging.getLogger("cullandedit.straighten")

__all__ = [
    "auto_straighten", "straighten_batch", "apply_rotation", "StraightenSettings",
    "StraightenResult", "CropRect", "Estimate", "SCENES", "DEFAULT_WEIGHTS",
    # backward-compatible surface used by delivery/service.py
    "estimate_angle", "inscribed_crop", "aspect_crop", "STRENGTH_THRESHOLD",
]

# Below this face confidence the pose estimator is worth its ~60 ms.
POSE_FALLBACK_CONF = 0.45


_IS_STRAIGHTEN = True


def _with_learned_style(s):
    """Apply the photographer's learned crop/straighten habit, when one exists.

    Only reached when the caller passed NO explicit settings — an explicit object is the
    user's own choice and must never be silently overridden. A missing or too-small
    learned style is a no-op, so the engine keeps its defaults.
    """
    try:
        from ..training.crop_style import apply_to_settings
        apply_to_settings(straighten_settings=s if _IS_STRAIGHTEN else None,
                          crop_settings=None if _IS_STRAIGHTEN else s)
    except Exception:                                # noqa: BLE001 — never break a run
        pass
    return s


def _load(image: Union[str, Path, np.ndarray],
          settings: StraightenSettings) -> Optional[np.ndarray]:
    """Decode to BGR, downscaled to the analysis resolution."""
    import cv2
    if isinstance(image, np.ndarray):
        bgr = image
    else:
        p = Path(image)
        if not p.exists():
            return None
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
    h, w = bgr.shape[:2]
    long_edge = max(h, w)
    if long_edge > settings.work_px * 2:
        # Analysis is scale-invariant, so give the detectors a frame ~2x the LSD
        # working size: enough detail for YuNet, cheap enough to decode in bulk.
        s = (settings.work_px * 2) / float(long_edge)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return bgr


def auto_straighten(image: Union[str, Path, np.ndarray],
                    settings: Optional[StraightenSettings] = None,
                    debug_path: Optional[Union[str, Path]] = None) -> StraightenResult:
    """Estimate camera roll and decide whether to correct it.

    Never raises: any failure returns a result with `applied_rotation == 0.0` and a
    `reason` explaining why, so a single unreadable file can't abort a 5,000-image run.
    """
    s = settings if settings is not None else _with_learned_style(StraightenSettings())
    result = StraightenResult()

    if not s.enabled:
        result.reason = "Auto-straightening is off"
        return result

    try:
        import cv2
    except Exception:
        result.reason = "OpenCV unavailable — straightening skipped"
        return result

    try:
        bgr = _load(image, s)
        if bgr is None:
            result.reason = "Could not read the image"
            return result
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape[:2]

        # --- 2. faces -------------------------------------------------------
        face_obs = faces_mod.detect_faces(bgr)
        e_face = faces_mod.estimate_from_faces(face_obs)

        # --- 3. lines + vanishing point -------------------------------------
        # People are masked out first: the diagonal of a dress or an outstretched arm
        # is not a reference line, and letting those vote is precisely what made the
        # old estimator rotate (and therefore crop) portraits that were already level.
        exclude = faces_mod.face_boxes(face_obs) if face_obs else []
        e_lines, e_vp, segments = lines_mod.estimate_from_lines(
            gray, work_px=s.work_px, exclude_boxes=exclude, img_wh=(W, H))

        # --- 4. scene -------------------------------------------------------
        result.scene_type = scene_mod.classify(gray, face_obs, segments, e_lines.confidence)

        # --- 5. pose (only when the faces couldn't carry the decision) -------
        e_pose = Estimate()
        if s.use_pose and e_face.confidence < POSE_FALLBACK_CONF:
            e_pose = pose_mod.estimate_from_pose(bgr)

        estimates: Dict[str, Estimate] = {
            "face": e_face, "pose": e_pose, "lines": e_lines, "vp": e_vp,
        }
        result.face_angle = e_face.angle if e_face.ok else None
        result.body_angle = e_pose.angle if e_pose.ok else None
        result.line_angle = e_lines.angle if e_lines.ok else None
        result.vanishing_point_angle = e_vp.angle if e_vp.ok else None

        # --- 6/7. fuse and decide -------------------------------------------
        angle, conf, _agree = fuse_mod.fuse(estimates, result.scene_type, s)
        result.rotation_angle = angle
        result.confidence = conf
        result.applied_rotation, result.reason = fuse_mod.decide(angle, conf, s)

        # --- 8. crop — ONLY if we actually rotated ---------------------------
        if result.applied and s.auto_crop:
            rect = _inscribed_crop_wh(W, H, result.applied_rotation)
            if rect and s.protect_subject and face_obs:
                boxes = [f.box for f in face_obs]
                if crop_cuts_subject(rect, W, H, boxes):
                    # The crop the rotation demands would cut into someone's face, so
                    # the rotation itself is unsafe — drop the whole correction rather
                    # than deliver a beheaded frame.
                    result.applied_rotation = 0.0
                    result.reason = ("Straightening would crop into a face — left as "
                                     "shot")
                    rect = None
            result.crop_rectangle = rect

        if s.debug and debug_path:
            from . import debug as debug_mod
            result.debug_image = debug_mod.render(
                bgr, result, estimates, segments, face_obs, Path(debug_path),
                work_px=s.work_px)

    except Exception as e:                       # a bad file must not kill the batch
        log.warning("auto_straighten failed on %s: %s", image, e)
        result.applied_rotation = 0.0
        result.reason = f"Analysis failed ({e}) — left as shot"

    return result


def apply_rotation(bgr: np.ndarray, angle_deg: float,
                   crop: Optional[CropRect] = None) -> np.ndarray:
    """Level an image using a `StraightenResult.applied_rotation`, and optionally crop.

    Use this rather than calling `cv2.warpAffine` yourself: the sign convention is easy
    to invert by accident (doing so doubles the tilt instead of removing it), and this
    is the one place it's defined.
    """
    import cv2
    if abs(angle_deg) < 1e-9 and crop is None:
        return bgr
    h, w = bgr.shape[:2]
    if abs(angle_deg) >= 1e-9:
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
        bgr = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    if crop is not None:
        x0, y0 = int(crop.left * w), int(crop.top * h)
        x1, y1 = int(crop.right * w), int(crop.bottom * h)
        if x1 > x0 and y1 > y0:
            bgr = bgr[y0:y1, x0:x1]
    return bgr


def straighten_batch(images: Sequence[Union[str, Path]],
                     settings: Optional[StraightenSettings] = None,
                     workers: Optional[int] = None,
                     progress_cb: Optional[Callable[[int, int, StraightenResult], None]] = None
                     ) -> List[StraightenResult]:
    """Straighten many images in parallel. Results keep the input order.

    OpenCV releases the GIL inside its own kernels, so a thread pool gives close to
    linear speed-up here without paying process-spawn or pickling costs on every frame.
    """
    s = settings if settings is not None else _with_learned_style(StraightenSettings())
    n = len(images)
    if n == 0:
        return []
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4) - 1))

    out: List[Optional[StraightenResult]] = [None] * n
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(auto_straighten, img, s): i for i, img in enumerate(images)}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                out[i] = fut.result()
            except Exception as e:               # belt and braces
                r = StraightenResult()
                r.reason = f"Analysis failed ({e}) — left as shot"
                out[i] = r
            done += 1
            if progress_cb:
                progress_cb(done, n, out[i])
    return [r or StraightenResult() for r in out]


# --------------------------------------------------------------------------- #
# Backward-compatible surface.
#
# `delivery/service.py` was written against the old classical module. These keep it
# working unchanged while routing through the new engine, so the fix reaches the
# existing edit path without a risky rewrite of the delivery flow.
# --------------------------------------------------------------------------- #

# Angle threshold per crop-strength: aggressive corrects small tilts, subtle only the
# big obvious ones. (The real gate is now confidence, not angle — this only decides
# how small a *confident* tilt is still worth correcting.)
STRENGTH_THRESHOLD = {"Aggressive": 0.15, "Balanced": 0.4, "Subtle": 0.8}

RATIOS = {"1:1": (1, 1), "4:5": (4, 5), "16:9": (16, 9), "5:4": (5, 4), "9:16": (9, 16)}


def estimate_angle(preview_path: Optional[str],
                   settings: Optional[StraightenSettings] = None) -> float:
    """Correction angle in degrees, or 0.0 when we're not confident enough to rotate."""
    if not preview_path:
        return 0.0
    return auto_straighten(preview_path, settings).applied_rotation


def inscribed_crop(angle_deg: float, aspect: float = 1.5) -> Optional[dict]:
    """Minimal crop that removes the corners a rotation exposes (legacy signature)."""
    if abs(angle_deg) < 1e-6:
        return None                      # no rotation → no crop
    # The maths only needs the aspect ratio, so any frame with that ratio will do.
    w, h = (1000, int(round(1000 / max(aspect, 1e-6))))
    rect = _inscribed_crop_wh(w, max(h, 1), angle_deg)
    return rect.as_dict() if rect else None


def aspect_crop(preview_path: Optional[str], ratio: str, orientation: Optional[int],
                angle_deg: float = 0.0) -> Optional[dict]:
    """Centred crop to a target aspect ratio, in the RAW/native space.

    The ratio is given in DISPLAY orientation, so it is inverted for 90°/270° frames.
    """
    wh = RATIOS.get(ratio)
    if not wh or not preview_path or not Path(preview_path).exists():
        return None
    try:
        from PIL import Image
        with Image.open(preview_path) as im:
            w, h = im.size
    except Exception:
        return None
    if not w or not h:
        return None

    target = wh[0] / wh[1]
    if (orientation or 1) in (6, 8):     # native is rotated 90° vs display
        target = 1.0 / target

    rect = _aspect_crop_wh(w, h, target)
    d = rect.as_dict() if rect else {"top": 0.0, "left": 0.0, "bottom": 1.0, "right": 1.0}
    d["angle"] = round(angle_deg, 3)
    return d
