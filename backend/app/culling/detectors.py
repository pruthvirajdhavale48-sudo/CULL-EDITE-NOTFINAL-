"""Per-frame detectors for culling — all run on the embedded JPEG preview.

Model handles come from `model_zoo` only. When a model weight or its runtime is
unavailable, each detector falls back to a classical numpy/PIL algorithm so the
culling pipeline still produces a sensible (if coarser) verdict.

Outputs per frame feed the three-bucket classifier:
  quality_score, blink_flag, focus_flag, plus grouping features (phash, embedding).
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from .. import model_zoo
from . import creative_intent as _creative_intent

log = logging.getLogger("cullandedit.detectors")


@dataclass
class FaceObs:
    box: Tuple[int, int, int, int]  # x, y, w, h
    sharpness: float
    eyes_open: Optional[bool]       # None == unknown
    expression: float               # 0..1, higher = better (smile/neutral open eyes)
    embedding: Optional[np.ndarray] = None
    eye_score: float = 0.5          # 0..1 openness (1 = wide open, 0 = shut)
    area_frac: float = 0.0          # face area / frame area — how much this face matters
    cropped: bool = False           # box runs into a frame edge -> a cut-off face
    frontality: float = 0.5         # 0..1 (1 = facing camera, 0 = full profile); 0.5 unknown
    gender: Optional[str] = None    # 'M'/'F' from InsightFace genderage, or None (YuNet path)
    pitch: float = 0.0              # head pitch, degrees: NEGATIVE = looking DOWN (InsightFace pose)
    yaw: float = 0.0                # head yaw, degrees: |large| = turned away from the camera


@dataclass
class FrameSignals:
    quality_score: float
    blink_flag: bool
    focus_flag: bool                # True == focus problem
    faces: List[FaceObs] = field(default_factory=list)
    phash: int = 0
    embedding: np.ndarray = field(default_factory=lambda: np.zeros(64, dtype=np.float32))
    exposure_ok: bool = True
    composition: float = 0.5        # 0..1 rule-of-thirds / balance score
    expression: float = 0.5         # 0..1 best-face expression quality
    n_faces: int = 0
    sharpness: float = 0.0          # raw variance-of-Laplacian (for adaptive reject)
    # Sharpness NORMALISED by the frame's own contrast (variance of Laplacian ÷ variance
    # of gray). Raw variance-of-Laplacian conflates "out of focus" with "low-texture scene":
    # a perfectly in-focus family in white ponchos in waterfall mist has little high-freq
    # detail and reads as soft, so the blur gate binned 154 good photos on one shoot. The
    # normalised value stays high for an in-focus low-contrast frame (numerator and
    # denominator both small) and only collapses when focus is genuinely smeared, so it is
    # the term that separates the two. See service._flag_blur.
    sharp_norm: float = 0.0
    eye_score: float = 0.5          # 0..1 openness of the SUBJECT's eyes
    face_prominence: float = 0.0    # 0..1 how much of the frame the subject fills
    tone: float = 0.5               # 0..1 exposure/contrast health
    aesthetic: float = 0.0          # shoot-relative score, filled in by the service
    # Learned quality/aesthetic ensemble (NIMA+MUSIQ+MANIQA), 0..1, when CULLEDIT_CULL_IQA is
    # on AND weights are present — else 0.0 (unused). A SIGNAL only: it does NOT change the
    # culling decision until a measurement earns it a weight (project law). See _iqa_signal.
    iqa_score: float = 0.0
    # --- vision/ modules (spec §1-11), populated by _vision_augment when enabled; neutral/None
    #     when a module is off or its weights are absent, so the score engine just skips it. ---
    v_blur: Optional[float] = None          # §8 FFT+face blur fusion
    v_composition: Optional[float] = None   # §9 composition
    v_pose: Optional[float] = None          # §2 RTMPose
    v_subject: Optional[float] = None       # §3 SAM2
    v_face_quality: Optional[float] = None  # §4/§5 SER-FIQ ⊕ FaceQNet
    v_eye_open: Optional[float] = None       # §1 OpenSeeFace
    v_scene: str = ""                       # §10 SigLIP2 scene_type
    v_scene_conf: float = 0.0
    v_event: str = ""                       # §11 SigLIP2 event_type
    v_event_conf: float = 0.0
    overall_score: float = 0.0              # §12 fused 0-100 (set by the service)
    intent: str = "candid"          # photographic intent; set by the service (intent.py)
    subject_sharpness: float = 0.0  # sharpness WHERE FOCUS LANDED (no-face frames)
    creative_intent: str = "none"   # dominant creative style (creative_intent.py), or "none"
    creative_score: float = 0.0     # 0..1 "deliberate look"; protects craft from a defect reject
    background_separation: float = 0.5  # 0..1 subject pops from a soft bg; THOROUGH mode only
    embrace: bool = False           # two prominent faces in close contact (kiss / cheek-to-cheek
                                    # hug). Closed eyes here are INTENTIONAL, never a blink reject,
                                    # and the moment is a protected keeper (never binned).


# --------------------------------------------------------------------------- #
# Low-level helpers (numpy/PIL only)
# --------------------------------------------------------------------------- #
def _load_gray(path: str, size: Tuple[int, int] = (256, 256)) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as im:
            g = im.convert("L").resize(size)
            return np.asarray(g, dtype=np.float32)
    except Exception:
        return None


def _laplacian_var(gray: np.ndarray) -> float:
    """Variance of the Laplacian — the classic focus/sharpness measure."""
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    g = gray
    # 2D convolution (valid) via manual shifts to avoid scipy dependency.
    lap = (
        -4 * g[1:-1, 1:-1]
        + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    )
    return float(lap.var())


def _dhash(path: str, hash_size: int = 8) -> int:
    """Difference hash (64-bit) for near-duplicate grouping."""
    try:
        with Image.open(path) as im:
            g = np.asarray(im.convert("L").resize((hash_size + 1, hash_size)), dtype=np.int32)
    except Exception:
        return 0
    diff = g[:, 1:] > g[:, :-1]
    bits = 0
    for v in diff.flatten():
        bits = (bits << 1) | int(v)
    return bits


# How near-duplicate grouping gets its per-frame similarity embedding:
#   "legacy"  — InsightFace identity vector for face frames, else an 8x8 intensity signature
#               (the crude signature is why DETAIL shots — rings, decor, bouquets, venue —
#               group poorly: two different rings look alike at 8x8).
#   "dinov2"  — a DINOv2 image embedding for every frame (strong general features).
#   "auto"    — dinov2 when the encoder is installed, else legacy.
# Default is legacy so grouping behaviour is UNCHANGED until the cosine threshold
# (GroupConfig.embed_min_cosine) is re-tuned for DINOv2 on real bursts — a DINOv2 cosine
# distribution is not the old one, so flipping it blind would silently re-group the shoot.
_GROUP_EMBED_MODE = os.getenv("CULLEDIT_GROUP_EMBED", "auto").lower()


def _dinov2_group_embedding(preview_path: str) -> Optional[np.ndarray]:
    """A DINOv2 image embedding for grouping, or None when DINOv2 isn't the active encoder
    (so we never mistake the classical 48-dim fallback for a DINOv2 vector). Cosine in
    grouping returns 0 on a dim mismatch, so a None here just leaves the frame ungrouped —
    the safe direction (never over-merges, never wrongly culls a keeper)."""
    try:
        from ..training.encoders import active_encoder, encode
        if active_encoder() != "dinov2":
            return None
        v = encode(preview_path)
        if v is None or int(np.asarray(v).shape[0]) <= 64:
            return None
        return np.asarray(v, dtype=np.float32)
    except Exception as e:
        log.debug("dinov2 grouping embedding failed (%s)", e)
        return None


def _cheap_embedding(gray: np.ndarray) -> np.ndarray:
    """8x8 normalized intensity signature as a fallback similarity embedding."""
    small = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((8, 8)), dtype=np.float32)
    v = small.flatten()
    v = v - v.mean()
    n = np.linalg.norm(v) + 1e-6
    return (v / n).astype(np.float32)


def _exposure_ok(gray: np.ndarray, prof=None) -> bool:
    """Reject ONLY a frame with no usable picture in it — lens cap, total whiteout,
    a misfire. Never a photograph that merely contains a lot of bright or dark pixels.

    The old rule counted clipped pixels: blown >= 0.35 or black >= 0.45 failed. That is
    not a test for a destroyed exposure, it is a test for CONTRAST, and it threw away
    the photographer's real work. MEASURED on the Kitty's 50th shoot (5,715 frames): it
    rejected 374 photos whose MEDIAN frame was 51% ordinary mid-tone detail and whose
    median contrast (std 72.9) was HIGHER than the frames it kept (66.2). Every one of a
    random 12 sampled was a good photo — group shots against an overcast sky, snow,
    white boats, and a deliberately moody dark restaurant interior (67% black, and the
    darkness is the point).

    A backlit window is not a destroyed photo; a night scene is not a destroyed photo.
    What actually makes a frame unusable is that NOTHING in it carries detail. So:
    keep the frame if a meaningful share of it sits in the usable tonal range, and if
    it does not, keep it anyway when the pixels still vary (there is structure). Only a
    frame that is both featureless AND flat is genuinely destroyed.
    """
    frac_usable = float(((gray >= 12) & (gray <= 243)).mean())
    min_usable = getattr(prof, "min_usable", 0.05)
    if frac_usable >= min_usable:
        return True
    # Almost every pixel is pure black or pure white. Structure still rescues it (a
    # high-key silhouette, a stage in a black room); a flat void does not.
    min_detail = getattr(prof, "min_detail", 8.0)
    return float(gray.std()) >= min_detail


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# --------------------------------------------------------------------------- #
# Face detection / analysis via model_zoo (with fallback)
# --------------------------------------------------------------------------- #
def _detect_faces_yunet(path: str, score: float = None):
    """(faces, gray) — faces is YuNet's raw Nx15 array: box + 5 landmarks + score.

    The landmarks (right eye, left eye, nose tip, both mouth corners) are what make
    blink and smile detection possible; the old code took only f[:4] and threw them
    away, which is why blink detection could never fire.
    """
    sess = model_zoo.load_onnx("yunet")
    if sess is None:
        return None, None
    try:
        import cv2  # opencv provides the YuNet wrapper
        # YuNet's default score threshold (0.9) misses every face in a full-body
        # wedding frame (the face is only 30–90px of a 1620px preview), which left
        # blink/expression scoring with nothing to work on. 0.6 finds them.
        det = cv2.FaceDetectorYN_create(
            model_zoo.path_for("yunet").as_posix(), "", (0, 0),
            YUNET_SCORE if score is None else float(score), 0.3, 5000)
        img = cv2.imread(path)
        if img is None:
            return None, None
        det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = det.detect(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return (faces if faces is not None else np.empty((0, 15))), gray
    except Exception as e:
        log.debug("YuNet detect failed, using fallback: %s", e)
        return None, None


def _eye_openness(gray: np.ndarray, cx: float, cy: float, face_w: float) -> float:
    """0..1 openness of ONE eye, from a patch around its landmark.

    An OPEN eye shows a dark iris/pupil that spans several rows of the patch; a CLOSED
    eye is a thin dark lash line over smooth skin. So we measure the VERTICAL EXTENT of
    the dark pixels — tall dark blob = open, thin dark line = shut. Vertical extent is
    used rather than plain darkness because lashes and shadow are dark too.
    """
    h, w = gray.shape
    ew = max(6, int(face_w * 0.30))          # patch a bit wider than the eye
    eh = max(4, int(face_w * 0.22))
    x0, x1 = max(0, int(cx - ew / 2)), min(w, int(cx + ew / 2))
    y0, y1 = max(0, int(cy - eh / 2)), min(h, int(cy + eh / 2))
    patch = gray[y0:y1, x0:x1]
    if patch.size < 24 or patch.shape[0] < 4:
        return 0.5                            # too small to judge — stay neutral
    p = patch - patch.mean()
    sd = float(p.std())
    if sd < 1e-3:
        return 0.0                            # flat skin, no eye structure -> shut
    dark = p < -0.6 * sd                      # iris / pupil / lash
    rows = dark.any(axis=1)
    extent = float(rows.sum()) / dark.shape[0]        # how many rows contain dark
    frac = float(dark.mean())                          # how much of the patch is dark
    # An open eye: dark spans a good share of rows AND isn't just a hairline.
    return float(np.clip(extent * 1.35 * (0.5 + min(frac, 0.35) / 0.35 * 0.5), 0.0, 1.0))


# 68-point (dlib-order) eye-contour indices for the Eye Aspect Ratio.
_EYE_R_68 = (36, 37, 38, 39, 40, 41)
_EYE_L_68 = (42, 43, 44, 45, 46, 47)
# EAR -> 0..1 openness on the SAME scale the old patch metric used, so the existing
# closed-eyes slider and thresholds keep working unchanged: a shut eye (EAR<=0.10) -> 0, a
# wide-open eye (EAR>=0.30) -> 1. EAR is eye HEIGHT / WIDTH from the eyelid contour — the
# standard, resolution-robust blink measure. MEASURED (Kitty's 50th airport frames): the old
# dark-pixel patch INVERTED a shut vs open eye on a 99px face (0.79 vs 0.77); EAR orders them
# correctly (0.205 shut vs 0.274 open). It needs the 68-pt landmarks (InsightFace path); the
# YuNet 5-pt path has only eye CENTRES, so it falls back to the patch metric.
_EAR_SHUT, _EAR_OPEN = 0.10, 0.30


def _ear_openness(lm68) -> Optional[float]:
    """0..1 eye openness from 68-point landmarks via the Eye Aspect Ratio, or None if the
    landmarks aren't usable. Averages both eyes."""
    if lm68 is None:
        return None
    try:
        pts = np.asarray(lm68, dtype=np.float32)[:, :2]
    except Exception:
        return None
    if pts.shape[0] < 48:
        return None

    def ear(idx) -> float:
        p = pts[list(idx)]
        d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))   # noqa: E731
        w = d(0, 3)
        return ((d(1, 5) + d(2, 4)) / (2.0 * w)) if w > 1e-3 else 0.0

    e = (ear(_EYE_R_68) + ear(_EYE_L_68)) / 2.0
    return float(np.clip((e - _EAR_SHUT) / (_EAR_OPEN - _EAR_SHUT), 0.0, 1.0))


# --- learned eye-state model (open/closed CNN) --------------------------------------
# A compact CNN on pose-aligned eye crops, trained on 7,700+ frames across two catalogs with
# EAR weak-labels on FRONTAL faces (where EAR is trustworthy) then distilled to PIXELS so it
# generalises to the angled/downcast/small faces where EAR and the dark-pixel patch both fail.
# MEASURED: held-out ranking AUC 0.89 (open median 0.81 vs closed 0.19); the airport frame that
# both heuristics got wrong reads OPEN=1.00 vs 0.10. Its open-probability IS the eye_score.
_EYE_STATE_SESS = None
_EYE_STATE_TRIED = False


def _eye_state_session():
    global _EYE_STATE_SESS, _EYE_STATE_TRIED
    if _EYE_STATE_TRIED:
        return _EYE_STATE_SESS
    _EYE_STATE_TRIED = True
    try:
        import onnxruntime as ort
        from pathlib import Path
        p = Path(__file__).resolve().parents[2] / "models" / "eye_state.onnx"
        if p.is_file():
            _EYE_STATE_SESS = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    except Exception as e:
        log.debug("eye_state model unavailable (%s) — using EAR", e)
    return _EYE_STATE_SESS


def _aligned_eye_crop(gray, pts, outer, inner, cw=48, ch=24):
    """Level, fixed-size grayscale crop of one eye (the exact transform the model trained on)."""
    import cv2
    o, i = pts[outer], pts[inner]
    ang = float(np.degrees(np.arctan2(i[1] - o[1], i[0] - o[0])))
    cx, cy = float((o[0] + i[0]) / 2.0), float((o[1] + i[1]) / 2.0)
    w = float(np.linalg.norm(np.asarray(i) - np.asarray(o)))
    if w < 2.0:
        return None
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    rot = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]))
    bw, bh = int(w * 2.0), int(w * 1.0)
    x0, y0 = int(cx - bw / 2), int(cy - bh / 2)
    c = rot[max(0, y0):y0 + bh, max(0, x0):x0 + bw]
    if c.size < 20 or c.shape[0] < 4 or c.shape[1] < 4:
        return None
    return cv2.resize(c, (cw, ch)).astype(np.float32) / 255.0


def _eye_state_openness(full_gray, lm68) -> Optional[float]:
    """0..1 open-probability (mean of both eyes) from the learned model, or None if it can't
    run (no model, no landmarks, unusable crops)."""
    sess = _eye_state_session()
    if sess is None or lm68 is None or full_gray is None:
        return None
    try:
        pts = np.asarray(lm68, dtype=np.float32)[:, :2]
    except Exception:
        return None
    if pts.shape[0] < 48:
        return None
    probs = []
    for outer, inner in ((36, 39), (42, 45)):
        c = _aligned_eye_crop(full_gray, pts, outer, inner)
        if c is None:
            continue
        lg = sess.run(None, {"eye": c[None, None].astype(np.float32)})[0][0]
        e = np.exp(lg - lg.max())
        probs.append(float(e[1] / e.sum()))
    return float(np.mean(probs)) if probs else None


def _background_separation(preview_path: str, gray256: np.ndarray) -> float:
    """0..1 how cleanly the subject stands out from a SOFT background (good portrait bokeh).

    THOROUGH mode only — runs the MODNet matte, which is a heavy per-frame model pass. Uses
    the alpha to split subject vs background and compares their sharpness: a sharp subject
    over a soft background reads high; an everything-sharp or no-subject frame reads neutral.
    """
    try:
        from ..masking import _modnet_matte
        matte = _modnet_matte(preview_path)
        if matte is None:
            return 0.5
        g = np.asarray(gray256, dtype=np.float32)
        if matte.shape != g.shape:
            import cv2
            matte = cv2.resize(matte.astype(np.float32), (g.shape[1], g.shape[0]))
        subj = matte > 0.6
        bg = matte < 0.4
        if subj.sum() < 50 or bg.sum() < 50:
            return 0.5                       # no clear subject/background split to judge
        # variance-of-Laplacian in each region as a sharpness proxy
        import cv2
        lap = cv2.Laplacian(g, cv2.CV_32F)
        s_sharp = float(lap[subj].var())
        b_sharp = float(lap[bg].var())
        if s_sharp < 1e-6:
            return 0.5
        # bg much softer than subject -> separation near 1; equally sharp -> near 0
        return float(max(0.0, min(1.0, 1.0 - b_sharp / s_sharp)))
    except Exception as e:
        log.debug("background separation failed (%s)", e)
        return 0.5


def _frontality(lm) -> float:
    """0..1 how much the face is turned toward the camera, from the 5 landmarks.

    On a frontal face the nose sits centred between the two eyes; as the head turns, the
    nose slides toward the near eye. Frontality = how centred the nose is between the eyes.
    Not a defect on its own (a profile can be a fine portrait), so heads weight it lightly.
    """
    try:
        ex1, ex2 = float(lm[0]), float(lm[2])       # the two eye x-coordinates
        nose_x = float(lm[4])
    except Exception:
        return 0.5
    eye_mid = (ex1 + ex2) / 2.0
    half = abs(ex1 - ex2) / 2.0
    if half < 1e-3:
        return 0.5
    off = abs(nose_x - eye_mid) / half              # 0 centred -> 1 at an eye (full profile)
    return float(max(0.0, min(1.0, 1.0 - off)))


def _smile_score(lm: np.ndarray, face_w: float) -> float:
    """0..1 expression score from nose + mouth-corner landmarks.

    A smile lifts the mouth corners relative to the nose and widens the mouth. Crude
    but real — and infinitely better than the hardcoded 0.5 it replaces.
    """
    try:
        nose = lm[4:6]
        rm, lm_ = lm[6:8], lm[8:10]
    except Exception:
        return 0.5
    if face_w <= 0:
        return 0.5
    mouth_w = float(np.linalg.norm(rm - lm_)) / face_w          # wider = smiling
    mouth_cy = (rm[1] + lm_[1]) / 2.0
    lift = float(nose[1] - mouth_cy) / face_w                    # corners raised toward nose
    width_s = np.clip((mouth_w - 0.32) / 0.20, 0.0, 1.0)
    lift_s = np.clip((lift + 0.22) / 0.16, 0.0, 1.0)
    return float(np.clip(0.35 + 0.4 * width_s + 0.25 * lift_s, 0.0, 1.0))


def _box_overlap_frac(a, b) -> float:
    """Intersection area of two (x, y, w, h) boxes as a fraction of the SMALLER box."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    smaller = min(aw * ah, bw * bh)
    return float(inter) / float(smaller) if smaller > 0 else 0.0


def _faces_embrace(faces, overlap_t: float = 0.08, prox_t: float = 1.15) -> bool:
    """True when two PROMINENT faces are cheek-to-cheek — a kiss or a hug.

    A cheek kiss has the faces SIDE BY SIDE, so their boxes barely overlap (measured: the
    airport kiss 7F6A0053 overlaps only 7%); the reliable signal is PROXIMITY — the face
    centres sit within ~1 face-width of each other. In an ordinary group people stand a good
    1.5–2 face-widths apart, so this fires on an embrace, not on a crowd. Used to (1) suppress
    the eyes-closed blink reject — a kiss shuts eyes on purpose — and (2) stop the ranking
    penalising the kiss frame for the kisser's closed eyes (see _face_first_key).
    """
    if not faces or len(faces) < 2:
        return False
    biggest = max(f.area_frac for f in faces)
    prom = [f for f in faces if f.area_frac >= max(biggest * 0.5, MIN_SUBJECT_AREA)]
    for i in range(len(prom)):
        for j in range(i + 1, len(prom)):
            a, b = prom[i], prom[j]
            if _box_overlap_frac(a.box, b.box) >= overlap_t:
                return True
            ax, ay, aw, ah = a.box
            bx, by, bw, bh = b.box
            dist = (((ax + aw / 2) - (bx + bw / 2)) ** 2
                    + ((ay + ah / 2) - (by + bh / 2)) ** 2) ** 0.5
            avg_w = (aw + bw) / 2.0
            if avg_w > 0 and dist <= prox_t * avg_w:
                return True
    return False


def _analyze_faces_insight(path: str):
    """(faces, full_gray) — faces carry bbox, embedding and the 5 landmarks.

    The gray comes back because eye openness must be measured on the FULL-RES image the
    boxes and landmarks are in; the caller's 256x256 thumbnail cannot resolve an eye.
    """
    app = model_zoo.load_insightface()
    if app is None:
        return None, None
    try:
        import cv2
        img = cv2.imread(path)
        if img is None:
            return None, None
        out = []
        for f in app.get(img):
            box = tuple(int(v) for v in f.bbox[:4])
            emb = getattr(f, "normed_embedding", None)
            out.append({"bbox": box, "embedding": emb, "kps": getattr(f, "kps", None),
                        "landmark_3d_68": getattr(f, "landmark_3d_68", None),
                        "pose": getattr(f, "pose", None),      # [pitch, yaw, roll] degrees
                        "gender": getattr(f, "sex", None)})   # 'M'/'F' from genderage
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return out, gray
    except Exception as e:
        log.debug("InsightFace analyze failed: %s", e)
        return None, None


def _build_face(box, lm, full_gray, gray256, preview_path, frame_area, opts, prof,
                lm68=None) -> FaceObs:
    """One FaceObs from a box + 5 landmarks — shared by BOTH detectors.

    It exists because the two branches had drifted: YuNet's did the real work (eye
    openness, smile, area_frac) while InsightFace's hardcoded `eyes_open=None,
    expression=0.6` and never set area_frac. Once InsightFace was installed its branch
    won on 88% of frames, and blink/expression/prominence — 44% of the culling score —
    silently became constants. One path means that cannot drift apart again.

    `lm` is a flat 10-float array: eye, eye, nose, mouth, mouth. YuNet emits
    (right_eye, left_eye, ...) and InsightFace (left_eye, right_eye, ...); the order is
    irrelevant here because both eyes are averaged and the smile uses nose + both mouth
    corners.
    """
    x, y, fw, fh = box
    fsharp = _region_sharpness(gray256, (x, y, fw, fh), preview_path)
    eye, eyes_open, expr = 0.5, None, 0.5

    if lm is not None and len(lm) >= 10 and full_gray is not None:
        # Only judge eyes when the face is big enough to resolve them, the photographer
        # asked for it, and the genre has eyes worth judging. On a 30px face the patch is
        # a handful of pixels — any verdict is noise, and a false blink costs a keeper.
        if opts.detect_closed_eyes and prof.judge_eyes and fw >= opts.min_eye_face_px:
            # Preference order for eye openness, most reliable first:
            #   1) learned open/closed CNN (generalises to angled/downcast/small faces)
            #   2) EAR from 68-pt eyelid contours (reliable on FRONTAL faces)
            #   3) dark-pixel patch (last resort — YuNet 5-pt path, no contour)
            model_o = _eye_state_openness(full_gray, lm68)
            if model_o is not None:
                eye = model_o
            else:
                ear_o = _ear_openness(lm68)
                if ear_o is not None:
                    eye = ear_o
                else:
                    re_o = _eye_openness(full_gray, lm[0], lm[1], fw)
                    le_o = _eye_openness(full_gray, lm[2], lm[3], fw)
                    eye = float((re_o + le_o) / 2.0)
            eyes_open = eye >= EYE_OPEN_T
        expr = _smile_score(np.asarray(lm, dtype=np.float32), float(fw))
        frontality = _frontality(lm)
    else:
        frontality = 0.5

    # A face whose box runs into a frame edge is cut off — the thing that spoils a group
    # shot ("nobody cropped"). Detectors clamp boxes to the frame, so a truly cropped face
    # sits AT the boundary; allow a small margin for faces that merely graze it.
    cropped = False
    if full_gray is not None:
        H, W = full_gray.shape[:2]
        m = max(2, int(0.01 * min(W, H)))
        cropped = x <= m or y <= m or (x + fw) >= (W - m) or (y + fh) >= (H - m)

    return FaceObs(
        box=(x, y, fw, fh), sharpness=fsharp, eyes_open=eyes_open, eye_score=eye,
        expression=expr,
        area_frac=(fw * fh) / frame_area if frame_area else 0.0,
        cropped=cropped, frontality=frontality,
    )


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
# Mean luminance (0..255) below which a detected face counts as "no visible subject" — set near
# pure black so it only catches genuine underexposed misses, never a correctly-exposed dark face.
_SUBJECT_DARK = float(os.environ.get("CULLEDIT_SUBJECT_DARK", "30"))


def _face_box_of(f):
    """(x,y,w,h) for a FaceObs, however it stores its box — else None."""
    for attr in ("box", "bbox", "rect"):
        b = getattr(f, attr, None)
        if b is not None and len(b) >= 4:
            return tuple(int(v) for v in b[:4])
    if all(hasattr(f, a) for a in ("x", "y", "w", "h")):
        return int(f.x), int(f.y), int(f.w), int(f.h)
    return None


def _vision_augment(preview_path: str, sig, faces) -> None:
    """Fill the vision-module signals on `sig` (spec §1-11). Fully gated by vision/config.py and
    wrapped so a module NEVER fails a cull. Heavy/weight-gated modules only run when enabled AND
    their weights resolve; the cheap CV ones (blur, composition) run whenever enabled."""
    try:
        from vision.config import get_config
        cfg = get_config()
    except Exception:  # noqa: BLE001
        return
    if not any(cfg.enabled(m) for m in ("blur", "composition", "siglip2", "openseeface",
                                        "rtmpose", "sam2", "serfiq", "faceqnet")):
        return
    try:
        import cv2
        bgr = cv2.imread(str(preview_path))
        if bgr is None:
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:  # noqa: BLE001
        return
    boxes = [b for f in (faces or []) if (b := _face_box_of(f)) is not None]

    def _guard(fn):
        try:
            return fn()
        except Exception:  # noqa: BLE001
            return None

    if cfg.enabled("blur"):
        from vision.blur import blur_report
        r = _guard(lambda: blur_report(rgb, boxes))
        if r is not None:
            sig.v_blur = r.blur_score
    if cfg.enabled("composition"):
        from vision.composition import composition_report
        r = _guard(lambda: composition_report(rgb, boxes, boxes))
        if r is not None:
            sig.v_composition = r.composition_score
    if cfg.enabled("siglip2"):
        from vision.scene import get_scene_model
        m = get_scene_model()
        if m.available:
            r = _guard(lambda: m.classify(rgb))
            if r is not None:
                sig.v_scene, sig.v_scene_conf = r.scene_type, r.scene_confidence
                sig.v_event, sig.v_event_conf = r.event_type, r.event_confidence
    # face-crop modules — largest face only (cost control)
    if boxes and any(cfg.enabled(m) for m in ("openseeface", "serfiq", "faceqnet")):
        x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
        crop = rgb[max(0, y):y + h, max(0, x):x + w]
        if crop.size:
            if cfg.enabled("openseeface"):
                from vision.face import OpenSeeFace
                eg = _guard(lambda: OpenSeeFace().predict(crop))
                if eg is not None:
                    sig.v_eye_open = 0.5 * (eg.eye_open_left + eg.eye_open_right)
            if cfg.enabled("serfiq") or cfg.enabled("faceqnet"):
                from vision.face import face_quality_score, sharp_face_score
                from vision.face.faceqnet import combine_face_quality
                s = _guard(lambda: face_quality_score(crop)) if cfg.enabled("serfiq") else None
                fq = _guard(lambda: sharp_face_score(crop)) if cfg.enabled("faceqnet") else None
                sig.v_face_quality = combine_face_quality(s, fq)
    if cfg.enabled("rtmpose"):
        from vision.pose import pose_score
        sig.v_pose = _guard(lambda: pose_score(rgb, boxes[0] if boxes else None))
    if cfg.enabled("sam2"):
        from vision.segment import subject_score
        sig.v_subject = _guard(lambda: subject_score(rgb, boxes[0] if boxes else None))


def analyze_frame(preview_path: Optional[str], opts=None) -> FrameSignals:
    """Compute all culling signals for one frame from its preview.

    `opts` is a CullOptions (the photographer's detection settings). None = defaults.
    """
    from .options import CullOptions
    opts = opts or CullOptions()
    if not preview_path or not Path(preview_path).exists():
        # No preview => cannot judge quality; treat as neutral pass, unknown blink.
        return FrameSignals(quality_score=0.5, blink_flag=False, focus_flag=False)

    gray = _load_gray(preview_path)
    if gray is None:
        return FrameSignals(quality_score=0.5, blink_flag=False, focus_flag=False)

    prof = opts.profile              # the DECLARED genre — see genre.py
    global_sharp = _laplacian_var(gray)
    # Contrast of the whole frame — the denominator that makes sharpness focus-specific
    # rather than texture-specific. Measured on the frame we already have in hand.
    _contrast = float(np.asarray(gray, dtype=np.float32).std())
    phash = _dhash(preview_path)
    exposure_ok = _exposure_ok(gray, prof) if opts.detect_exposure else True

    # --- faces: InsightFace (boxes + identity embedding) else YuNet. BOTH now go
    # through _build_face, so eyes / expression / prominence come from real landmarks
    # either way. The two had diverged — InsightFace's branch hardcoded
    # `eyes_open=None, expression=0.6` and never set area_frac — and the moment the
    # library was installed that branch won on 88% of frames and silently froze 44% of
    # the culling score into constants.
    faces: List[FaceObs] = []
    embedding = _cheap_embedding(gray)
    insight, full_gray = _analyze_faces_insight(preview_path)
    if insight:
        frame_area = float(full_gray.shape[0] * full_gray.shape[1])
        for f in insight:
            x, y, w, h = _xywh(f["bbox"])
            kps = f.get("kps")
            lm = np.asarray(kps, dtype=np.float32).flatten() if kps is not None else None
            fo = _build_face((x, y, w, h), lm, full_gray, gray, preview_path,
                             frame_area, opts, prof, lm68=f.get("landmark_3d_68"))
            fo.embedding = f.get("embedding")   # kept per-face for identity uses
            fo.gender = f.get("gender")
            _pose = f.get("pose")
            if _pose is not None and len(_pose) >= 2:
                fo.pitch = float(_pose[0])      # NEGATIVE = looking down
                fo.yaw = float(_pose[1])        # |large| = turned away
            faces.append(fo)
        # NOTE: the frame-level grouping embedding stays `_cheap_embedding` (a scene
        # signature), it is NOT overridden with the first face's IDENTITY embedding.
        # That override was a real bug: (1) it made the vector 512-dim for single-face
        # frames but left it 64-dim for group shots, and grouping._cosine returns 0.0 on a
        # dimension mismatch — so a burst of near-identical family photos NEVER grouped and
        # every frame became its own "Best shot" (measured: 11 identical shots → 8 Selected
        # instead of 2+1). (2) Even without the bug, a face-identity vector groups by "same
        # person", not "same scene" — two different moments of the same guest would wrongly
        # merge. Grouping must compare the picture, not the face.
    # DINOv2 grouping embedding (opt-in) OVERRIDES the legacy one for EVERY frame — face or
    # not — so a burst clusters on scene content rather than face identity (which would wrongly
    # merge two different moments of the same person). Legacy stays the fallback when DINOv2
    # can't produce a vector.
    if _GROUP_EMBED_MODE in ("dinov2", "auto"):
        _dv = _dinov2_group_embedding(preview_path)
        if _dv is not None:
            embedding = _dv
    if not insight:
        rows, full_gray = _detect_faces_yunet(preview_path, opts.yunet_score)
        if rows is not None and len(rows):
            frame_area = float(full_gray.shape[0] * full_gray.shape[1])
            for r in rows:
                x, y, fw, fh = (int(v) for v in r[:4])
                faces.append(_build_face((x, y, fw, fh),
                                         np.asarray(r[4:14], dtype=np.float32),
                                         full_gray, gray, preview_path,
                                         frame_area, opts, prof))

    # --- focus: face regions first, FOCUS TARGET second ---
    # With no face, this used the whole frame — which measures the BACKGROUND as much as
    # the subject. A ring macro or a flower detail is a small sharp subject in deliberate
    # bokeh: the bokeh dominates the pixel count, so whole-frame variance reads "soft"
    # and the photographer's most careful work scores worst. `_focus_target_sharpness`
    # asks the question that actually matters — is ANYTHING in this frame sharp, i.e.
    # where did autofocus land — so intentional background blur is never a defect, and a
    # genuinely missed frame (nothing sharp anywhere) still reads soft.
    # The sharpest thing ANYWHERE in the frame — "did the autofocus land, is any plane
    # sharp". Computed for face frames too, not just faceless ones: a portrait's face is
    # often the SMOOTHEST surface in the shot (skin has little texture), so its region
    # variance reads low even in perfect focus. MEASURED: a clearly-sharp keeper (a man
    # holding a finely-printed sign, Kitty's 50th 7F6A0013) had a face region of 276 but a
    # grid-max of 3041 — the sign proved the focus plane was sharp, yet the gate binned it
    # "Out of focus" because it only looked at the face. Taking the max means a frame is
    # called soft only when NOTHING in it is sharp — genuine, total blur.
    subject_sharp = _focus_target_sharpness(gray)
    focus_ref = max([subject_sharp, global_sharp] + [f.sharpness for f in faces])
    focus_flag = focus_ref < _FOCUS_MIN

    # --- blink: ONLY the subject's eyes matter -------------------------------
    # A guest blinking in the background of a great group shot must never bin it.
    # So we judge blink on the PROMINENT faces only: the biggest face, plus any
    # face at least half its size. A photo fails only if a prominent face is shut.
    blink_flag = False
    embrace = _faces_embrace(faces)
    if faces:
        biggest = max(f.area_frac for f in faces)
        subjects = [f for f in faces
                    if f.area_frac >= max(biggest * 0.5, MIN_SUBJECT_AREA)]
        # A blink only counts on a face we could actually SEE (eyes_open is not None).
        judged = [f for f in subjects if f.eyes_open is not None]
        # A GROUP MOMENT (3+ faces in frame) is NEVER hard-rejected for eyes. In any candid of
        # several people someone is always mid-blink or looking DOWN at the action — a champagne
        # pop, a hug, a toast — and binning the whole moment for it is wrong. Ranking still
        # prefers the frame with the most eyes open, so the best frame of the moment wins. Only
        # 1–2 person shots (a portrait or a couple) can blink-reject.
        group_moment = len(faces) >= 3
        # For 1–2 person shots the verdict is about the SUBJECT — the LARGEST face. A bystander,
        # or a parent leaning in to look DOWN at a child, must never bin the frame; but if the
        # SUBJECT'S OWN eyes are shut, that is a real blink and the frame is rejected.
        subject = max(subjects, key=lambda f: f.area_frac) if subjects else None
        # ONLY a subject FACING THE CAMERA can be blink-rejected. A person looking DOWN (at a
        # watch, a phone, a drink) or turned away has lowered/averted eyelids the eye model reads
        # as "closed" (measured: 7F6A0216 looking down at a watch reads 0.11 openness, pitch -29°)
        # — that is a candid, not a blink. Head pose (InsightFace) gives the truth the 2D eye
        # crop can't: |pitch|>22° (looking up/down) or |yaw|>32° (turned away) => not a portrait
        # blink. Faces with no pose (YuNet path, pitch/yaw default 0) are treated as facing.
        facing_camera = subject is None or (abs(subject.pitch) <= 22.0 and abs(subject.yaw) <= 32.0)
        subject_shut = bool(
            not group_moment and facing_camera and subject is not None
            and subject.eyes_open is False and subject.eye_score < opts.eye_shut_t)
        if subject_shut:
            # RESCUE only the "child in front, adult leaning in and looking down" pattern: a
            # comparably-large face that is OPEN and clearly MORE front-on than the shut subject
            # is the real subject, so it isn't a blink. The frontality MARGIN keeps this narrow —
            # a posed portrait where the main subject simply blinked has no such rival and still
            # rejects, so closed-eyes photos are caught.
            rival = any(f is not subject and f.eyes_open
                        and f.area_frac >= 0.8 * subject.area_frac
                        and f.frontality >= subject.frontality + 0.20
                        for f in subjects)
            subject_shut = not rival
        # A KISS / cheek-to-cheek HUG closes eyes on purpose — never a blink reject there.
        blink_flag = (not embrace) and subject_shut
        subject_eye = min((f.eye_score for f in judged), default=0.5)
        expression = max((f.expression for f in subjects), default=0.5)
        face_prominence = float(np.clip(biggest / 0.06, 0.0, 1.0))
    else:
        subject_eye, expression, face_prominence = 0.5, 0.5, 0.0

    composition = _composition_score(gray, faces, preview_path)

    # Creative intent (low/high-key, backlit, silhouette, directional motion) — cheap numpy
    # stats over the gray we already have. Additive: it only fills two new fields; it does
    # NOT change any existing signal or reject decision here. The reject-protection use is
    # deferred to the (flag-gated) scene layer so live culling is untouched until the A/B.
    ci = _creative_intent.detect(gray, face_boxes=[f.box for f in faces],
                                 sharpness_low=focus_flag)
    creative_style = next((k for k in ("silhouette", "backlit", "low_key", "high_key")
                           if getattr(ci, k)), "none")
    if creative_style == "none" and ci.motion_directionality >= 0.6:
        creative_style = "motion"

    # THOROUGH mode only: the heavy MODNet subject matte -> background separation. Guarded so
    # the default culling path never pays for the extra model pass. Neutral 0.5 when off.
    bg_sep = 0.5
    if getattr(opts, "thorough", False) and faces:
        bg_sep = _background_separation(preview_path, gray)

    # Subject-underexposure: a detected FACE that is nearly BLACK — in a frame that is NOT a
    # deliberate silhouette / backlit / low-key look — is an underexposed MISS (the subject is
    # unusable), not a moody keeper. The threshold sits near pure black, well below any normally
    # exposed skin (including dark skin in shade, ~60-110), so it cannot bin a good dark photo;
    # and it is skipped entirely when creative intent says the darkness is deliberate.
    if faces and creative_style == "none" and opts.detect_exposure and full_gray is not None:
        pf = max(faces, key=lambda f: float(getattr(f, "area_frac", 0.0) or 0.0))
        bx, by, bw, bh = (int(v) for v in pf.box)
        H, W = full_gray.shape[:2]
        x0, y0, x1, y1 = max(0, bx), max(0, by), min(W, bx + bw), min(H, by + bh)
        if x1 > x0 and y1 > y0 and float(full_gray[y0:y1, x0:x1].mean()) < _SUBJECT_DARK:
            exposure_ok = False       # -> _quality_score applies the underexposure penalty

    # Raw quality; the shoot-relative aesthetic score is computed in the service,
    # where the whole set is known (a single frame can't be ranked in isolation).
    quality = _quality_score(focus_ref, exposure_ok, blink_flag, bool(faces),
                             composition, expression)
    iqa = _iqa_signal(preview_path)     # 0.0 unless CULLEDIT_CULL_IQA is on + weights present

    sig = FrameSignals(
        quality_score=quality, blink_flag=blink_flag, focus_flag=focus_flag,
        faces=faces, phash=phash, embedding=embedding, exposure_ok=exposure_ok,
        composition=composition, expression=expression, n_faces=len(faces),
        sharpness=float(focus_ref),
        sharp_norm=float(focus_ref) / (_contrast * _contrast + 1e-6),
        eye_score=subject_eye,
        face_prominence=face_prominence, tone=_tone_quality(gray, prof),
        iqa_score=iqa,
        subject_sharpness=float(subject_sharp),
        creative_intent=creative_style, creative_score=float(ci.score),
        background_separation=float(bg_sep), embrace=embrace,
    )
    _vision_augment(preview_path, sig, faces)     # spec §1-11: fill v_* from the enabled modules
    return sig


# How finely to search for the focus target. 6x6 tiles of a 256px preview = ~42px cells:
# small enough to isolate a ring or a flower from its bokeh, large enough that a tile
# still holds enough pixels for variance-of-Laplacian to mean anything.
_FOCUS_GRID = int(os.environ.get("CULLEDIT_FOCUS_GRID", "6"))


def _focus_target_sharpness(gray: np.ndarray, grid: int = None) -> float:
    """Sharpness of the sharpest REGION — i.e. wherever the lens actually focused.

    Answers "is the subject sharp?" rather than "is the average pixel sharp?". For a
    frame with intentional shallow depth of field these are opposite answers, and the
    old whole-frame measure gave the wrong one.
    """
    grid = grid or _FOCUS_GRID
    H, W = gray.shape
    th, tw = H // grid, W // grid
    if th < 8 or tw < 8:
        return _laplacian_var(gray)
    best = 0.0
    for i in range(grid):
        for j in range(grid):
            tile = gray[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            v = _laplacian_var(tile)
            if v > best:
                best = v
    return float(best)


def _tone_quality(gray: np.ndarray, prof=None) -> float:
    """0..1 exposure/contrast health: good tonal spread, nothing crushed or blown.

    On a DARK-SCENE genre the crushed-blacks penalty is dropped. `(1 - crushed*4)`
    zeroes at 25% crushed, and tone carries 0.26 of a no-face frame's aesthetic — so a
    night, concert or astro frame that survived the gate still ranked last in its own
    shoot, for being dark on purpose. Spread is measured against the frame's OWN range
    there, because a night sky legitimately has almost none.
    """
    g = gray / 255.0
    blown = float((g > 0.98).mean())
    crushed = float((g < 0.02).mean())
    if getattr(prof, "dark_scene", False):
        # Judge only what is LIT: the tonal spread of the non-black pixels. A good
        # night frame has bright, separated highlights (stars, a spotlit face) against
        # its black; a bad one is uniformly murky.
        lit = g[g >= 0.02]
        if lit.size < 32:
            return 0.0                    # essentially nothing there at all
        spread = float(np.clip(lit.std() / 0.20, 0.0, 1.0))
        return float(np.clip(spread * (1 - min(blown * 6, 1)), 0.0, 1.0))
    spread = float(np.clip(g.std() / 0.24, 0.0, 1.0))     # flat, muddy frames score low
    return float(np.clip(spread * (1 - min(blown * 6, 1)) * (1 - min(crushed * 4, 1)), 0.0, 1.0))


def _composition_score(gray256: np.ndarray, faces, preview_path: str) -> float:
    """Reward subjects sitting near a rule-of-thirds power point.

    With faces, score the strongest face's centre; otherwise use the centroid of
    image energy (edges) as a saliency proxy. A learned composition model
    (registered in model_zoo) supersedes this when weights are present.
    """
    thirds = np.array([1 / 3, 2 / 3], dtype=np.float32)
    try:
        with Image.open(preview_path) as im:
            W, H = im.size
    except Exception:
        W, H = 256, 256
    if faces:
        f = max(faces, key=lambda x: x.box[2] * x.box[3])
        cx = (f.box[0] + f.box[2] / 2) / max(1, W)
        cy = (f.box[1] + f.box[3] / 2) / max(1, H)
    else:
        gx = np.abs(np.diff(gray256, axis=1)).sum(axis=0)
        gy = np.abs(np.diff(gray256, axis=0)).sum(axis=1)
        cx = float((np.arange(gx.size) * gx).sum() / (gx.sum() + 1e-6)) / gray256.shape[1]
        cy = float((np.arange(gy.size) * gy).sum() / (gy.sum() + 1e-6)) / gray256.shape[0]
    dx = float(np.min(np.abs(thirds - cx)))
    dy = float(np.min(np.abs(thirds - cy)))
    dist = (dx ** 2 + dy ** 2) ** 0.5
    return float(np.clip(1.0 - dist / 0.47, 0.0, 1.0))


# Focus threshold on variance-of-Laplacian of a 256x256 preview. Tunable.
_FOCUS_MIN = 12.0

# Eye thresholds. EYE_SHUT_T is deliberately LOW: we only call a blink when the eye
# is convincingly shut, because rejecting a keeper is far costlier than letting a
# half-blink through to Extra. EYE_OPEN_T is the softer "looks open" mark.
EYE_SHUT_T = 0.22
EYE_OPEN_T = 0.40
# A face at or above this frontality (nose centred between the eyes -> looking at the camera)
# with open eyes is a "hero" subject: its presence suppresses the blink reject, so a bystander
# looking down/away can't bin a frame that has a wide-awake, camera-facing subject.
HERO_FRONTAL_T = 0.55
# A face smaller than this share of the frame is a bystander, not the subject.
MIN_SUBJECT_AREA = 0.004
# YuNet confidence. 0.9 (its default) found ZERO faces in full-body wedding frames.
YUNET_SCORE = float(os.environ.get("CULLEDIT_YUNET_SCORE", "0.6"))
# Below this face width (px in the preview) the eyes are simply not resolvable — we
# report openness as UNKNOWN rather than guessing, so a blink can never be invented
# on a distant subject and bin a good photo.
MIN_EYE_FACE_PX = float(os.environ.get("CULLEDIT_MIN_EYE_FACE_PX", "60"))


def _xywh(box) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    if x2 > x1 and y2 > y1 and (x2 - x1) < 5000:
        return int(x1), int(y1), int(x2 - x1), int(y2 - y1)
    return int(box[0]), int(box[1]), int(box[2]), int(box[3])


def _region_sharpness(gray256: np.ndarray, box, preview_path: str) -> float:
    """Sharpness of a face box; box coords are in the ORIGINAL preview space."""
    try:
        with Image.open(preview_path) as im:
            W, H = im.size
    except Exception:
        return _laplacian_var(gray256)
    x, y, w, h = box
    sx, sy = 256.0 / max(1, W), 256.0 / max(1, H)
    x0, y0 = max(0, int(x * sx)), max(0, int(y * sy))
    x1, y1 = min(256, int((x + w) * sx)), min(256, int((y + h) * sy))
    crop = gray256[y0:y1, x0:x1]
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return _laplacian_var(gray256)
    return _laplacian_var(crop)


def _iqa_signal(preview_path: str) -> float:
    """Learned quality/aesthetic ensemble score in [0,1], or 0.0 when disabled/unavailable.

    Gated by CULLEDIT_CULL_IQA (default off) so culling is byte-identical until it is measured
    to help — this only ATTACHES the signal to each frame; it never enters the decision score
    here. Wrapped so a missing model or a bad preview can never fail a cull run."""
    import os as _os
    if _os.environ.get("CULLEDIT_CULL_IQA", "0") in ("0", "", "false", "False"):
        return 0.0
    try:
        import cv2
        from ..quality.ensemble import score_image
        bgr = cv2.imread(str(preview_path))
        if bgr is None:
            return 0.0
        return float(score_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).overall)
    except Exception:  # noqa: BLE001
        return 0.0


def _quality_score(focus_ref: float, exposure_ok: bool, blink: bool,
                   has_face: bool, composition: float = 0.5,
                   expression: float = 0.5) -> float:
    # Sharpness is the backbone; composition & expression modulate the ranking so
    # the *best* frame in a burst wins (Aftershoot-style), while hard defects
    # (blink, blown exposure) still fail outright.
    sharp = float(np.clip(1.0 - np.exp(-focus_ref / 60.0), 0.0, 1.0))
    score = 0.7 * sharp + 0.18 * composition + 0.12 * (expression if has_face else 0.5)
    score = float(np.clip(score, 0.0, 1.0))
    if not exposure_ok:
        score *= 0.25
    if blink:
        score *= 0.30
    return round(score, 4)
