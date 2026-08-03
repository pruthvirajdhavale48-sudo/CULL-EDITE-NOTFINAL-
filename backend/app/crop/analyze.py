"""Build the crop 'scene graph' — run detection ONCE, cache it, reuse for every candidate.

This is the multi-stage analysis (spec #1/#16): faces, a soft subject region, a saliency
map, and the scene class, merged into one `SceneGraph`. Candidate crops are then scored
against this cached graph — the models never re-run per crop.

Which detectors are real here, honestly:
  * FACES — YuNet + MediaPipe FaceMesh, via the straighten package. Already upright and
    high-precision (eye line to sub-degree). This is the load-bearing signal for weddings.
  * SUBJECT REGION — MODNet portrait matte when the model is present (covers the whole
    person incl. dress/veil), else the union of padded face boxes. This is what "never crop
    the dress" leans on.
  * SALIENCY — a fast gradient-energy map (OpenCV's saliency module isn't in this build).
    Coarse, but enough to keep visual weight off the edges.
  * HORIZON — the straighten line/RANSAC estimator, reused verbatim.

RT-DETR / RTMPose / SAM2 / BiRefNet / CLIP are NOT wired (not installed). Each would slot
in behind one field of this graph (person boxes, keypoints, precise matte, better saliency,
scene label) without changing the scorer — the interface is designed for that.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger("cullandedit.crop.analyze")


@dataclass
class Face:
    box: Tuple[int, int, int, int]        # x, y, w, h in analysis pixels
    eye_y: float                          # eye-line height in analysis pixels
    area_frac: float
    precise: bool


@dataclass
class SceneGraph:
    w: int
    h: int
    faces: List[Face] = field(default_factory=list)
    people: List = field(default_factory=list)     # pose.Person list (body keypoints)
    subject_mask: Optional[np.ndarray] = None     # float 0..1, the person/subject region
    saliency: Optional[np.ndarray] = None         # float 0..1, visual-weight map
    horizon_angle: float = 0.0                     # degrees; correction to level (0 if none)
    scene: str = "default"

    @property
    def has_people(self) -> bool:
        return bool(self.faces) or (self.subject_mask is not None
                                    and float(self.subject_mask.mean()) > 0.02)

    def subject_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        """Normalised (l, t, r, b) enclosing everything we must keep: faces + body
        keypoints + subject mask. None when there is no subject (a venue/landscape with no
        people). Keypoints matter here: they extend the subject to the whole BODY (dress,
        feet, hands), not just the face — so 'keep the dress' actually has bounds to keep."""
        boxes = []
        for f in self.faces:
            x, y, bw, bh = f.box
            boxes.append((x, y, x + bw, y + bh))
        for p in self.people:
            # CORE (head-to-hips), not full body: a waist-up crop must be allowed. Legs/feet
            # are protected by the joint reject, not by forcing them into the kept region.
            bb = p.core_bbox()
            if bb:
                boxes.append(bb)
        if self.subject_mask is not None and self.subject_mask.any():
            ys, xs = np.nonzero(self.subject_mask > 0.5)
            if len(xs):
                boxes.append((xs.min(), ys.min(), xs.max(), ys.max()))
        if not boxes:
            return None
        l = min(b[0] for b in boxes) / self.w
        t = min(b[1] for b in boxes) / self.h
        r = max(b[2] for b in boxes) / self.w
        b_ = max(b[3] for b in boxes) / self.h
        return (l, t, r, b_)


def _saliency(gray: np.ndarray) -> np.ndarray:
    """Cheap saliency: local gradient energy, blurred. Bright = visually busy/important."""
    import cv2
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = np.hypot(gx, gy)
    energy = cv2.GaussianBlur(energy, (0, 0), max(gray.shape) / 50.0)
    mx = float(energy.max())
    return (energy / mx) if mx > 1e-6 else energy


def _subject_matte(bgr: np.ndarray) -> Optional[np.ndarray]:
    """MODNet person matte, resized to the frame. None when the model isn't available."""
    from .. import model_zoo
    sess = model_zoo.load_onnx("modnet")
    if sess is None:
        return None
    import cv2
    H, W = bgr.shape[:2]
    try:
        rz = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA)
        rgb = rz[..., ::-1].astype(np.float32) / 255.0
        rgb = (rgb - 0.5) / 0.5
        x = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32)
        alpha = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
        return cv2.resize(alpha.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    except Exception as e:
        log.debug("subject matte failed: %s", e)
        return None


def analyze(bgr: np.ndarray, work_px: int = 1024, use_matte: bool = False) -> SceneGraph:
    """Run detection once and return the cached scene graph.

    `use_matte` toggles the MODNet person matte (precise but ~450 ms). Off by default —
    faces + saliency drive a fast, face-safe crop; the matte is a quality upgrade.
    """
    import cv2

    h, w = bgr.shape[:2]
    if max(h, w) > work_px:
        s = work_px / float(max(h, w))
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # --- faces (reuse the straighten detector: YuNet + mesh, upright) ---
    faces: List[Face] = []
    try:
        from ..straighten.estimators.faces import detect_faces
        for fo in detect_faces(bgr):
            x, y, bw, bh = fo.box
            eye_y = y + bh * 0.38                    # mesh eye line ~38% down the box
            faces.append(Face((x, y, bw, bh), eye_y, fo.area_frac, fo.precise))
    except Exception as e:
        log.debug("face detect failed: %s", e)

    # Body keypoints (RTMPose) — fast (~46 ms) and the basis for not cropping through
    # joints. Empty when rtmlib isn't installed; the engine then runs on faces alone.
    from . import pose
    people = pose.detect(bgr)

    matte = _subject_matte(bgr) if use_matte else None
    sal = _saliency(gray)

    # --- horizon (reuse straighten's line estimator; only trust a confident, small tilt) ---
    horizon = 0.0
    try:
        from ..straighten.estimators.lines import estimate_from_lines
        line_est, _vp, _segs = estimate_from_lines(gray, work_px=work_px)
        if line_est.ok and line_est.confidence > 0.6 and abs(line_est.angle) <= 5.0:
            horizon = float(line_est.angle)
    except Exception as e:
        log.debug("horizon estimate failed: %s", e)

    g = SceneGraph(w=W, h=H, faces=faces, people=people, subject_mask=matte, saliency=sal,
                   horizon_angle=horizon)
    g.scene = classify(g)
    return g


def classify(g: SceneGraph) -> str:
    """Scene class from face count/size + subject presence. Coarse but scene-adaptive
    (spec #2). A learned CLIP/SigLIP classifier drops in here without touching callers."""
    from .settings import COUPLE, DETAIL, GROUP, PORTRAIT, SCENE_DEFAULT
    n = len(g.faces)
    biggest = max((f.area_frac for f in g.faces), default=0.0)
    if n >= 4:
        return GROUP
    if n == 2:
        return COUPLE
    if n == 1:
        # A big face with no meaningful subject mask elsewhere = a tight portrait; a tiny
        # face in a big scene is really a candid/venue, treated as default.
        return PORTRAIT if biggest > 0.010 else SCENE_DEFAULT
    # No faces: a detail shot if the subject matte is compact, else default (venue/landscape).
    if g.subject_mask is not None and 0.01 < float(g.subject_mask.mean()) < 0.35:
        return DETAIL
    return SCENE_DEFAULT
