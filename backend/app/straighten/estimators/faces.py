"""Face-based roll estimation.

The eye line of an upright person is horizontal, so the angle between the two eyes is
a direct read on camera roll — and in a portrait, where there is no architecture to
measure, it is the ONLY read available.

Two sources, and the difference between them is not academic. Measured on the user's
own galleries (real photos, synthetic known tilts, `tools/calibrate_straighten.py`):

    YuNet 5-point landmarks   17% within 1°   median error 2.73°   ← unusable
    MediaPipe Face Mesh       see below       sub-degree

YuNet is already loaded for culling so its eye points look free, but they are far too
coarse to level an image with: a 2.7° median error on a signal we're trying to resolve
to under a degree is noise being fed into the fusion as if it were evidence. So the
dense mesh leads, and YuNet is only a fallback that is weighted down accordingly.

The eye line is taken from the OUTER eye corners — the two landmarks furthest apart on
the horizontal axis, which minimises the angular error from any single point's jitter.

People turn and tilt their heads, so one face is never trusted much no matter how
precisely it is measured. Confidence rises with face size, detector score, and — above
all — AGREEMENT between faces: several guests independently showing the same eye-line
tilt is the camera, not their posture.
"""
from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import numpy as np

from ... import model_zoo
from ..result import Estimate

log = logging.getLogger("cullandedit.straighten.faces")

# MediaPipe Face Mesh landmark indices. The outer corners are furthest apart, so the
# angle between them is the least sensitive to per-point jitter.
RIGHT_EYE_OUTER, RIGHT_EYE_INNER = 33, 133
LEFT_EYE_OUTER, LEFT_EYE_INNER = 263, 362

_MESH = None
_MESH_TRIED = False

# A face smaller than this share of the frame can't give a trustworthy eye line.
MIN_FACE_FRAC = 0.0015
# A head rolled further than this is a pose choice, not camera tilt — ignore it.
MAX_PLAUSIBLE_ROLL = 30.0
# Faces whose eye-line tilt agree within this are "the same answer".
AGREE_BAND_DEG = 3.0
# How far a YuNet-derived roll is discounted against a mesh-derived one, from the
# measured error of each (2.73° vs sub-degree).
COARSE_LANDMARK_PENALTY = 0.35
# Cap the per-face mesh passes. Beyond this the extra faces add nothing to the roll
# estimate but do add latency to every image in a 5,000-photo gallery.
MAX_MESH_FACES = 8


class FaceObs:
    __slots__ = ("box", "roll", "area_frac", "score", "precise")

    def __init__(self, box, roll, area_frac, score, precise=False):
        self.box = box              # (x, y, w, h) in original pixels
        self.roll = roll            # eye-line tilt, degrees (+ = right eye lower)
        self.area_frac = area_frac
        self.score = score
        self.precise = precise      # True = dense mesh; False = YuNet's coarse 5 points


def _mesh():
    """Lazily build the MediaPipe FaceLandmarker; None when unavailable."""
    global _MESH, _MESH_TRIED
    if _MESH_TRIED:
        return _MESH
    _MESH_TRIED = True
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        path = model_zoo.path_for("face_landmarker")
        if path is None or not path.exists():
            log.info("Face mesh not installed — falling back to YuNet's coarse eye "
                     "points (much less accurate for straightening).")
            return None
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=8,
        )
        _MESH = vision.FaceLandmarker.create_from_options(opts)
    except Exception as e:
        log.info("MediaPipe Face Mesh unavailable (%s) — using YuNet.", e)
        _MESH = None
    return _MESH


def _roll_from(p_right, p_left) -> Optional[float]:
    dx, dy = p_left[0] - p_right[0], p_left[1] - p_right[1]
    if abs(dx) < 1e-6:
        return None
    a = math.degrees(math.atan2(dy, dx))
    return ((a + 90.0) % 180.0) - 90.0


def _mesh_roll(bgr: np.ndarray, box) -> Optional[float]:
    """Precise eye-line roll for ONE face, by meshing a square crop around it.

    The mesh is run per-face rather than on the whole frame for two reasons:

      * MediaPipe's own face detector misses badly on wide non-square images (it warns
        "NORM_RECT without IMAGE_DIMENSIONS ... only supported for the square ROI"), so
        whole-frame meshing found faces in barely a sixth of the photos YuNet did — a
        group shot of seven guests would come back empty.
      * A square crop is exactly the ROI shape the mesh is built for, and the face fills
        it, so the landmarks land where they should.

    YuNet finds them, the mesh measures them. Each does the job it's actually good at.
    """
    lm = _mesh()
    if lm is None:
        return None
    try:
        import cv2
        import mediapipe as mp

        H, W = bgr.shape[:2]
        x, y, w, h = box
        # Square ROI, centred on the face, with room for the whole head.
        side = int(max(w, h) * 1.8)
        cx, cy = x + w / 2.0, y + h / 2.0
        x0 = max(0, int(cx - side / 2)); y0 = max(0, int(cy - side / 2))
        x1 = min(W, x0 + side); y1 = min(H, y0 + side)
        if x1 - x0 < 24 or y1 - y0 < 24:
            return None
        crop = bgr[y0:y1, x0:x1]

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    except Exception as e:
        log.debug("face mesh failed: %s", e)
        return None

    if not res or not res.face_landmarks:
        return None
    pts = res.face_landmarks[0]
    ch, cw = crop.shape[:2]
    try:
        r_out = (pts[RIGHT_EYE_OUTER].x * cw, pts[RIGHT_EYE_OUTER].y * ch)
        l_out = (pts[LEFT_EYE_OUTER].x * cw, pts[LEFT_EYE_OUTER].y * ch)
        r_in = (pts[RIGHT_EYE_INNER].x * cw, pts[RIGHT_EYE_INNER].y * ch)
        l_in = (pts[LEFT_EYE_INNER].x * cw, pts[LEFT_EYE_INNER].y * ch)
    except (IndexError, AttributeError):
        return None

    # Two independent reads of the same eye line (outer corners and inner corners);
    # averaging them cancels some landmark jitter.
    rolls = [r for r in (_roll_from(r_out, l_out), _roll_from(r_in, l_in)) if r is not None]
    if not rolls:
        return None
    # They disagree only when the mesh is unsure — extreme yaw, occlusion, sunglasses.
    if len(rolls) == 2 and abs(rolls[0] - rolls[1]) > 6.0:
        return None
    return float(np.mean(rolls))


def _detect_yunet(bgr: np.ndarray, yunet_score: float = 0.6) -> List[FaceObs]:
    """Fallback: YuNet's 5 landmarks. Already loaded for culling, but its eye points
    are coarse (~2.7° median error), so these observations are weighted right down."""
    try:
        import cv2
        path = model_zoo.path_for("yunet")
        if path is None or not path.exists():
            return []
        det = cv2.FaceDetectorYN_create(path.as_posix(), "", (0, 0), yunet_score, 0.3, 5000)
        det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = det.detect(bgr)
    except Exception as e:
        log.debug("YuNet face detect failed: %s", e)
        return []
    if faces is None:
        return []

    H, W = bgr.shape[:2]
    frame_area = float(W * H)
    out: List[FaceObs] = []
    for f in faces:
        x, y, w, h = (float(v) for v in f[:4])
        # YuNet landmark order: right eye, left eye, nose, right mouth, left mouth.
        roll = _roll_from((float(f[4]), float(f[5])), (float(f[6]), float(f[7])))
        if roll is None:
            continue
        area = (w * h) / frame_area if frame_area else 0.0
        if area < MIN_FACE_FRAC or abs(roll) > MAX_PLAUSIBLE_ROLL:
            continue
        out.append(FaceObs((int(x), int(y), int(w), int(h)), roll, area,
                           float(f[14]), precise=False))
    return out


def detect_faces(bgr: np.ndarray, yunet_score: float = 0.6) -> List[FaceObs]:
    """Faces with an eye-line roll: YuNet detects, the mesh refines.

    When the mesh model isn't installed the YuNet roll is kept, but flagged imprecise so
    fusion discounts it. Even then the detections earn their keep: the face BOXES are
    what keep line detection off people and stop the crop cutting into a head, and those
    only need to be roughly right.
    """
    faces = _detect_yunet(bgr, yunet_score)
    if not faces or _mesh() is None:
        return faces

    # Refine the largest faces only. A face too small to mesh reliably is also too small
    # to carry the decision, and this bounds the cost on a 200-guest group shot.
    faces.sort(key=lambda f: -f.area_frac)
    for f in faces[:MAX_MESH_FACES]:
        roll = _mesh_roll(bgr, f.box)
        if roll is not None and abs(roll) <= MAX_PLAUSIBLE_ROLL:
            f.roll = roll
            f.precise = True
    return faces


def estimate_from_faces(faces: List[FaceObs]) -> Estimate:
    """Fuse the eye lines of every usable face into one roll estimate."""
    if not faces:
        return Estimate()

    # Never average a mesh reading with a YuNet one. Mixing a sub-degree measurement
    # with a 2.7°-error measurement doesn't split the difference — it just drags the
    # good number toward the bad one. If any face was meshed, only meshed faces vote.
    precise_faces = [f for f in faces if f.precise]
    if precise_faces:
        faces = precise_faces

    rolls = np.array([f.roll for f in faces], dtype=np.float64)
    # Weight by face size (bigger = better resolved) and detector score.
    wts = np.array([math.sqrt(f.area_frac) * max(f.score, 0.1) for f in faces])
    if wts.sum() <= 0:
        return Estimate()

    med = float(np.median(rolls))
    inlier = np.abs(rolls - med) <= AGREE_BAND_DEG
    if not inlier.any():
        return Estimate(detail={"reason": "faces disagree"})

    roll = float(np.average(rolls[inlier], weights=wts[inlier]))

    # Confidence. One small face tilting its head is weak evidence. Several faces
    # agreeing is strong: people pose independently, so a shared tilt is the camera.
    n = int(inlier.sum())
    agreement = float(inlier.sum() / len(faces))
    biggest = float(max(f.area_frac for f in faces))
    size_conf = min(1.0, math.sqrt(biggest / 0.02))          # ~14% of frame → full
    multi = min(1.0, (n - 1) / 3.0)                           # 4+ agreeing faces → full
    conf = float(np.clip(0.45 * size_conf + 0.35 * multi + 0.20 * agreement, 0.0, 1.0))
    # A lone face is inherently uncertain — a person can simply tilt their head.
    if n == 1:
        conf *= 0.55

    # A measurement is only as good as the ruler. YuNet's 5 coarse points carry a
    # ~2.7° median error, which is larger than most of the tilts we're trying to
    # correct — treating that like a mesh reading would feed noise into the fusion
    # dressed up as evidence.
    precise = all(f.precise for f in faces)
    if not precise:
        conf *= COARSE_LANDMARK_PENALTY

    # The measured eye-line tilt IS the correction — see the note in lines.py.
    return Estimate(angle=roll, confidence=conf, detail={
        "n_faces": len(faces), "n_agree": n, "biggest_frac": round(biggest, 4),
        "precise": precise,
    })


def face_boxes(faces: List[FaceObs], pad: float = 1.6) -> List[Tuple[int, int, int, int]]:
    """Padded face boxes, so line detection can ignore hair, collars and shoulders —
    the edges of a person are not reference lines."""
    out = []
    for f in faces:
        x, y, w, h = f.box
        cx, cy = x + w / 2.0, y + h / 2.0
        nw, nh = w * pad, h * pad * 2.2       # taller: covers neck/shoulders below
        out.append((int(cx - nw / 2), int(cy - nh / 4), int(nw), int(nh)))
    return out
