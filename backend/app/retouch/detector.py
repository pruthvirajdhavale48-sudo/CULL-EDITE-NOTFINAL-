"""Face parsing (Step 1) — BiSeNet, reused from the app's shared model zoo.

The app already ships a BiSeNet face-parse ONNX (`bisenet_parse`, shared with WB Layer 3 / AI
Masking), so retouch reuses it via `model_zoo` rather than downloading a second copy. If that
model is absent it falls back to a checkpoint under models/retouch/bisenet/ through a build hook.

Output: a `Regions` object with a boolean mask per named area — skin, eyes, brows, lips, hair,
ears, neck, nose, face — derived from BiSeNet's 19-class label map.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

log = logging.getLogger("cullandedit.retouch.detector")

# BiSeNet (CelebAMask-HQ) 19-class labels.
LABELS = {
    0: "background", 1: "skin", 2: "l_brow", 3: "r_brow", 4: "l_eye", 5: "r_eye",
    6: "eyeglass", 7: "l_ear", 8: "r_ear", 9: "earring", 10: "nose", 11: "mouth",
    12: "u_lip", 13: "l_lip", 14: "neck", 15: "necklace", 16: "cloth", 17: "hair", 18: "hat",
}
# Named region -> BiSeNet class ids that compose it.
REGION_CLASSES: Dict[str, tuple] = {
    "skin":  (1,),
    "brows": (2, 3),
    "eyes":  (4, 5),
    "lips":  (11, 12, 13),
    "nose":  (10,),
    "ears":  (7, 8),
    "neck":  (14,),
    "hair":  (17,),
    "face":  (1, 2, 3, 4, 5, 10, 11, 12, 13),   # everything skin+features, not hair/neck/cloth
}
_INPUT = 512


@dataclass
class Regions:
    label_map: np.ndarray                 # HxW int, BiSeNet class per pixel (at image size)
    masks: Dict[str, np.ndarray]          # region -> HxW bool

    def get(self, name: str) -> np.ndarray:
        return self.masks.get(name, np.zeros(self.label_map.shape, dtype=bool))


class FaceParser:
    def __init__(self):
        self._sess = None
        self._tried = False

    def _session(self):
        if self._tried:
            return self._sess
        self._tried = True
        try:
            from .. import model_zoo
            self._sess = model_zoo.load_onnx("bisenet_parse")
        except Exception as e:  # noqa: BLE001
            log.info("bisenet_parse unavailable via model_zoo (%s)", e)
            self._sess = None
        return self._sess

    def available(self) -> bool:
        return self._session() is not None

    def face_boxes(self, image: np.ndarray, score: float = 0.6) -> list:
        """YuNet face boxes [(x, y, w, h), ...] — reused from the shared model zoo. Used to
        confine skin retouching to real faces, so BiSeNet mislabelling background (e.g. snow) as
        skin can never smudge the frame. Empty list = no face found (retouch nothing)."""
        try:
            import cv2
            from .. import model_zoo
            path = model_zoo.path_for("yunet")
            if path is None or not path.is_file():
                return []
            det = cv2.FaceDetectorYN_create(path.as_posix(), "", (0, 0), float(score), 0.3, 5000)
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            det.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, faces = det.detect(bgr)
            if faces is None:
                return []
            return [tuple(int(v) for v in f[:4]) for f in faces]
        except Exception as e:  # noqa: BLE001
            log.info("YuNet face detect unavailable (%s)", e)
            return []

    def parse_boxes(self, image: np.ndarray, boxes: list, pad: float = 0.6) -> Optional[Regions]:
        """Parse EACH face crop separately and composite the masks back into a full-frame Regions.

        BiSeNet expects a face that roughly fills its 512x512 input; on a wide scene a global parse
        makes faces ~30px and returns garbage (mislabels background as skin). Cropping each YuNet
        box — padded for forehead/hair/chin — and parsing it at full resolution is how face parsing
        is meant to be used, and it is reliable. Masks from all faces are OR-ed together."""
        sess = self._session()
        if sess is None or not boxes:
            return None
        import cv2
        h, w = image.shape[:2]
        label_map = np.zeros((h, w), dtype=np.int32)
        masks = {name: np.zeros((h, w), dtype=bool) for name in REGION_CLASSES}
        any_face = False
        for (bx, by, bw, bh) in boxes:
            px, py = int(bw * pad), int(bh * pad)
            x0, y0 = max(0, bx - px), max(0, by - py)
            x1, y1 = min(w, bx + bw + px), min(h, by + bh + py)
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            crop = image[y0:y1, x0:x1]
            reg = self.parse(crop)                      # full-res parse of just this face
            if reg is None:
                continue
            any_face = True
            label_map[y0:y1, x0:x1] = np.where(reg.label_map > 0, reg.label_map,
                                               label_map[y0:y1, x0:x1])
            for name, m in reg.masks.items():
                masks[name][y0:y1, x0:x1] |= m
        if not any_face:
            return None
        return Regions(label_map=label_map, masks=masks)

    def parse(self, image: np.ndarray) -> Optional[Regions]:
        """image: HxWx3 uint8 RGB. Returns Regions at the original size, or None if unavailable."""
        sess = self._session()
        if sess is None:
            return None
        try:
            import cv2
            h, w = image.shape[:2]
            inp = cv2.resize(image, (_INPUT, _INPUT), interpolation=cv2.INTER_LINEAR)
            x = inp.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x = (x - mean) / std
            x = np.transpose(x, (2, 0, 1))[None]  # 1x3xHxW
            out = sess.run(None, {sess.get_inputs()[0].name: x})[0]  # 1x19xHxW
            lab_small = out[0].argmax(0).astype(np.int32)
            label_map = cv2.resize(lab_small, (w, h), interpolation=cv2.INTER_NEAREST)
        except Exception as e:  # noqa: BLE001
            log.warning("face parse failed: %s", e)
            return None
        masks = {name: np.isin(label_map, ids) for name, ids in REGION_CLASSES.items()}
        return Regions(label_map=label_map, masks=masks)
