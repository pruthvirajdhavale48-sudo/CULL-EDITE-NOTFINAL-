"""STEP 2 — face parsing (BiSeNet, CelebAMask-HQ 19 classes).

Parses each detected face crop at full resolution (reliable — a global parse on a wide frame
mislabels), then composites region masks back into the full frame. The SKIN mask explicitly
excludes eyes, eyebrows, lips, hair, ears and background, as required.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .face_detector import Face
from .models import ModelBundle

log = logging.getLogger("retouch.face_parser")

# BiSeNet (CelebAMask-HQ) label ids.
LABELS = {1: "skin", 2: "l_brow", 3: "r_brow", 4: "l_eye", 5: "r_eye", 6: "eyeglass",
          7: "l_ear", 8: "r_ear", 9: "earring", 10: "nose", 11: "mouth", 12: "u_lip",
          13: "l_lip", 14: "neck", 15: "necklace", 16: "cloth", 17: "hair", 18: "hat"}
REGION_CLASSES = {
    "skin": (1,), "eyebrows": (2, 3), "eyes": (4, 5), "nose": (10,),
    "mouth": (11, 12, 13), "ears": (7, 8), "hair": (17,), "neck": (14,),
}
_INPUT = 512
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class Parsing:
    masks: Dict[str, np.ndarray]     # region -> bool HxW
    label_map: np.ndarray            # int HxW

    def get(self, name: str) -> np.ndarray:
        return self.masks.get(name, np.zeros(self.label_map.shape, bool))

    def skin_only(self) -> np.ndarray:
        """Skin with eyes/brows/lips/hair/ears removed (belt-and-suspenders over the label)."""
        m = self.get("skin").copy()
        for k in ("eyes", "eyebrows", "mouth", "hair", "ears"):
            m &= ~self.get(k)
        return m


class FaceParser:
    def __init__(self, models: ModelBundle):
        self.models = models

    def _run(self, crop_rgb: np.ndarray) -> Optional[np.ndarray]:
        sess = self.models.parser()
        if sess is None:
            return None
        import cv2
        h, w = crop_rgb.shape[:2]
        inp = cv2.resize(crop_rgb, (_INPUT, _INPUT), interpolation=cv2.INTER_LINEAR)
        x = (inp.astype(np.float32) / 255.0 - _MEAN) / _STD
        x = np.transpose(x, (2, 0, 1))[None]
        try:
            out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
            lab = out[0].argmax(0).astype(np.int32)
            return cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
        except Exception as e:  # noqa: BLE001
            log.warning("parse failed (%s)", e)
            return None

    def parse(self, image_rgb: np.ndarray, faces: List[Face]) -> Optional[Parsing]:
        H, W = image_rgb.shape[:2]
        label_map = np.zeros((H, W), np.int32)
        masks = {k: np.zeros((H, W), bool) for k in REGION_CLASSES}
        any_ok = False
        for f in faces:
            x, y, w, h = f.box
            px, py = int(w * 0.6), int(h * 0.6)
            x0, y0 = max(0, x - px), max(0, y - py)
            x1, y1 = min(W, x + w + px), min(H, y + h + py)
            crop = image_rgb[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            lab = self._run(crop)
            if lab is None:
                continue
            any_ok = True
            label_map[y0:y1, x0:x1] = np.where(lab > 0, lab, label_map[y0:y1, x0:x1])
            for name, ids in REGION_CLASSES.items():
                masks[name][y0:y1, x0:x1] |= np.isin(lab, ids)
        if not any_ok:
            return self._skin_tone_fallback(image_rgb, faces)
        return Parsing(masks=masks, label_map=label_map)

    def _skin_tone_fallback(self, image_rgb: np.ndarray, faces: List[Face]) -> Optional[Parsing]:
        """No parser: approximate the skin mask by skin-tone within the face boxes (YCrCb)."""
        import cv2
        if not faces:
            return None
        H, W = image_rgb.shape[:2]
        ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
        cr, cb = ycrcb[..., 1], ycrcb[..., 2]
        tone = (cr > 133) & (cr < 180) & (cb > 77) & (cb < 127)
        box_zone = np.zeros((H, W), bool)
        for (x, y, w, h) in (f.box for f in faces):
            box_zone[max(0, y):min(H, y + h), max(0, x):min(W, x + w)] = True
        skin = tone & box_zone
        masks = {k: np.zeros((H, W), bool) for k in REGION_CLASSES}
        masks["skin"] = skin
        return Parsing(masks=masks, label_map=skin.astype(np.int32))
