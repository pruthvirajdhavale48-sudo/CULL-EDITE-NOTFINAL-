"""What must NEVER be pulled down.

Highlight recovery is destructive where it doesn't belong. Drag the exposure off a
bride's forehead and her skin goes grey and flat; drag it off her dress and the lace
texture dies; drag it off a catchlight and her eyes go dead. Wedding photography is
exactly the case where the bright things are often the things you must not touch — a
white dress IS supposed to be near-white.

So the protection mask is built first, and it wins over everything downstream.

  faces / eyes / teeth   BiSeNet face parsing (CelebAMask-HQ), which labels skin, eyes,
                         brows, lips and teeth as separate classes — this is the model
                         that knows a tooth from a highlight. YuNet + MediaPipe supply the
                         boxes it runs on.
  skin (whole body)      the same parser's skin class, plus a skin-tone chroma test for
                         arms and shoulders outside the face crop.
  people / dresses       MODNet portrait matting — a soft alpha over the whole person,
                         which is what covers the dress, the veil and the suit.
  specular reflections   handled in analyze.py (small + high local contrast), because
                         they are a property of the highlight, not of a subject.

Everything here degrades: if a model is missing the protection shrinks to what the
remaining ones can see, and the caller is told (`sources`) so it can be conservative
rather than confidently wrong.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .. import model_zoo

log = logging.getLogger("cullandedit.highlights.protect")

# CelebAMask-HQ / BiSeNet class indices. The whole reason this model is here: it can tell
# skin from teeth from an eyeball, which no brightness threshold ever will.
BISENET_CLASSES = {
    "skin": 1, "brow_l": 2, "brow_r": 3, "eye_l": 4, "eye_r": 5, "glasses": 6,
    "ear_l": 7, "ear_r": 8, "earring": 9, "nose": 10, "mouth": 11, "lip_u": 12,
    "lip_l": 13, "neck": 14, "necklace": 15, "cloth": 16, "hair": 17, "hat": 18,
}
# The classes we refuse to recover. Teeth live inside "mouth"; eyes and the whites of the
# eyes inside eye_l/eye_r — both read as blown highlights on a bright smile.
PROTECTED_FACE_CLASSES = ("skin", "brow_l", "brow_r", "eye_l", "eye_r", "nose",
                          "mouth", "lip_u", "lip_l", "neck", "ear_l", "ear_r")

BISENET_SIZE = 512
# Alpha above which MODNet's matte counts as "this is a person".
MATTE_T = 0.35
# Grow the protection slightly past the subject so recovery never bites the edge of a
# face or a shoulder — a hard boundary there is exactly what shows up as a halo.
DILATE_PX = 9
FEATHER_PX = 21


@dataclass
class Protection:
    mask: np.ndarray                       # float 0..1; 1 = never touch
    sources: List[str] = field(default_factory=list)
    face_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    person_frac: float = 0.0


def _feather(mask: np.ndarray) -> np.ndarray:
    """Grow, then blur. A binary protection edge would print a halo onto the result."""
    import cv2
    m = (mask > 0.5).astype(np.uint8)
    if DILATE_PX > 0:
        m = cv2.dilate(m, np.ones((DILATE_PX, DILATE_PX), np.uint8))
    f = m.astype(np.float32)
    k = FEATHER_PX | 1
    return cv2.GaussianBlur(f, (k, k), 0)


def _face_parse(bgr: np.ndarray, boxes) -> Optional[np.ndarray]:
    """Per-pixel face-part protection from BiSeNet (CelebAMask-HQ)."""
    sess = model_zoo.load_onnx("bisenet_parse")
    if sess is None or not boxes:
        return None
    import cv2

    H, W = bgr.shape[:2]
    out = np.zeros((H, W), np.float32)
    inp = sess.get_inputs()[0].name
    wanted = {BISENET_CLASSES[c] for c in PROTECTED_FACE_CLASSES}

    for (x, y, w, h) in boxes:
        # Pad out to the whole head — the parser wants a head crop, not a tight box.
        cx, cy = x + w / 2.0, y + h / 2.0
        side = int(max(w, h) * 2.0)
        x0, y0 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
        x1, y1 = min(W, x0 + side), min(H, y0 + side)
        if x1 - x0 < 32 or y1 - y0 < 32:
            continue
        crop = bgr[y0:y1, x0:x1]

        try:
            rz = cv2.resize(crop, (BISENET_SIZE, BISENET_SIZE), interpolation=cv2.INTER_AREA)
            rgb = rz[..., ::-1].astype(np.float32) / 255.0
            rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / \
                  np.array([0.229, 0.224, 0.225], np.float32)
            x_in = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32)
            logits = sess.run(None, {inp: x_in})[0][0]        # (C, h, w)
        except Exception as e:
            log.debug("face parse failed: %s", e)
            continue

        cls = logits.argmax(axis=0).astype(np.uint8)
        prot = np.isin(cls, list(wanted)).astype(np.float32)
        prot = cv2.resize(prot, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], prot)

    return out


def _matte(bgr: np.ndarray) -> Optional[np.ndarray]:
    """Soft alpha over the whole person — this is what protects the wedding dress.

    A dress is the hardest case for any brightness rule: it is genuinely near-white, it
    is large, and it is flat. Every luminance test in the world says "blown". Only a
    model that knows where the PERSON is can save it.
    """
    sess = model_zoo.load_onnx("modnet")
    if sess is None:
        return None
    import cv2

    H, W = bgr.shape[:2]
    try:
        rz = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA)
        rgb = rz[..., ::-1].astype(np.float32) / 255.0
        rgb = (rgb - 0.5) / 0.5
        x_in = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32)
        alpha = sess.run(None, {sess.get_inputs()[0].name: x_in})[0][0, 0]
    except Exception as e:
        log.debug("matting failed: %s", e)
        return None
    return cv2.resize(alpha.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def _skin_chroma(bgr: np.ndarray) -> np.ndarray:
    """Skin-tone test in YCrCb, for the arms and shoulders that fall outside a face crop.

    Crude next to a parser, but it costs nothing and it catches the bare shoulder that
    the face box missed and the matte cut off.
    """
    import cv2
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycc[..., 1].astype(np.float32), ycc[..., 2].astype(np.float32)
    return (((cr > 133) & (cr < 180) & (cb > 77) & (cb < 128))).astype(np.float32)


def build(bgr: np.ndarray, face_boxes: Optional[List] = None,
          use_matte: bool = True) -> Protection:
    """The full protect-mask. 1 = never recover here."""
    H, W = bgr.shape[:2]
    mask = np.zeros((H, W), np.float32)
    sources: List[str] = []

    boxes = face_boxes or []
    if not boxes:
        try:
            from ..straighten.estimators.faces import detect_faces
            boxes = [f.box for f in detect_faces(bgr)]
        except Exception as e:
            log.debug("face detect failed: %s", e)
            boxes = []

    parsed = _face_parse(bgr, boxes) if boxes else None
    if parsed is not None:
        mask = np.maximum(mask, parsed)
        sources.append("face_parse")

    person_frac = 0.0
    if use_matte:
        alpha = _matte(bgr)
        if alpha is not None:
            person = (alpha > MATTE_T).astype(np.float32)
            person_frac = float(person.mean())
            mask = np.maximum(mask, person)
            sources.append("portrait_matte")

    if boxes:
        # Skin chroma, but only near people — otherwise a terracotta wall reads as an arm.
        skin = _skin_chroma(bgr)
        if "portrait_matte" in sources:
            pass                                    # the matte already covers the body
        else:
            near = np.zeros((H, W), np.float32)
            for (x, y, w, h) in boxes:
                x0, y0 = max(0, x - w), max(0, y - h)
                x1, y1 = min(W, x + 2 * w), min(H, y + 4 * h)
                near[y0:y1, x0:x1] = 1.0
            mask = np.maximum(mask, skin * near)
            sources.append("skin_chroma")

    if mask.any():
        mask = np.clip(_feather(mask), 0.0, 1.0)

    return Protection(mask=mask, sources=sources, face_boxes=list(boxes),
                      person_frac=person_frac)
