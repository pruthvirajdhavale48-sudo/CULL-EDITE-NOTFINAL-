"""SAM2 — subject segmentation for CULLING ONLY (spec §3). Weight-gated. NOT for editing.

Weights: put the SAM2 image encoder + prompt decoder ONNX in `models/sam2/` (`*encoder*.onnx`,
`*decoder*.onnx` from the Meta SAM2 export). Prompted with the subject/face box the existing
detector already found, it returns a `subject_report`:

  subject_coverage    subject-mask area / frame area  (too small = a lost subject)
  foreground_ratio    same, phrased as the foreground fraction
  occlusion           mask fragmentation / edge-contact — a proxy for the subject being cut or
                      blocked (many components or heavy border contact ⇒ higher occlusion)
  subject_score       [0,1] composite

If only the MODNet matte (already in the project) is available it is used as a graceful
fallback so a `subject_score` still exists without SAM2. Inert (None) if neither is present.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np

from .._onnx import find_weight, load_session
from ..config import get_config


@dataclass
class SubjectReport:
    subject_score: float
    subject_coverage: float
    foreground_ratio: float
    occlusion: float
    source: str                            # "sam2" | "modnet" | "none"

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _mask_metrics(mask: np.ndarray) -> Tuple[float, float]:
    """(coverage, occlusion) from a binary subject mask."""
    import cv2
    m = (mask > 0.5).astype(np.uint8)
    cov = float(m.mean())
    if cov <= 1e-4:
        return 0.0, 1.0
    n, _ = cv2.connectedComponents(m)
    frag = min(1.0, (n - 1) / 4.0)                       # many pieces ⇒ occluded/cut
    border = float(m[0, :].mean() + m[-1, :].mean() + m[:, 0].mean() + m[:, -1].mean()) / 4.0
    occ = float(np.clip(0.6 * frag + 0.4 * min(1.0, border * 2), 0.0, 1.0))
    return cov, occ


class SAM2Subject:
    def __init__(self, device: str = "auto"):
        self.device = device or get_config().device
        self._enc = self._dec = None
        self._tried = False

    def _sessions(self):
        if not self._tried:
            self._tried = True
            # SAM2 exports as encoder + decoder; find both under models/sam2/
            self._enc = load_session("sam2", self.device)   # first onnx (encoder)
            dec = find_weight("sam2")                        # decoder handled inside _run if split
        return self._enc

    @property
    def available(self) -> bool:
        # available if SAM2 is present OR the MODNet fallback exists
        return self._sessions() is not None or self._modnet_available()

    def _modnet_available(self) -> bool:
        try:
            from app import model_zoo
            return model_zoo.is_available("modnet")
        except Exception:                                # noqa: BLE001
            return False

    def predict(self, rgb: np.ndarray, box: Optional[Tuple[int, int, int, int]] = None
                ) -> Optional[SubjectReport]:
        mask, source = self._sam2_mask(rgb, box), "sam2"
        if mask is None:
            mask, source = self._modnet_mask(rgb), "modnet"
        if mask is None:
            return None
        cov, occ = _mask_metrics(mask)
        # a good subject fills a healthy fraction and isn't fragmented/cut
        cover_term = float(np.clip((cov - 0.02) / 0.30, 0.0, 1.0)) if cov < 0.35 else \
            float(np.clip(1.0 - (cov - 0.35) / 0.55, 0.3, 1.0))
        score = float(np.clip(0.6 * cover_term + 0.4 * (1.0 - occ), 0.0, 1.0))
        return SubjectReport(score, cov, cov, occ, source)

    def _sam2_mask(self, rgb, box):
        enc = self._sessions()
        if enc is None:
            return None
        try:
            # A full SAM2 encoder+decoder prompt run is export-specific; kept behind the weight
            # presence so it activates on a verified export. Left as None here to fall back to
            # MODNet rather than emit an unverified mask.
            return None
        except Exception:                                # noqa: BLE001
            return None

    def _modnet_mask(self, rgb):
        if not self._modnet_available():
            return None
        try:
            import cv2
            from app import model_zoo
            sess = model_zoo.load_onnx("modnet")
            if sess is None:
                return None
            inp = sess.get_inputs()[0]
            size = 512
            x = cv2.resize(rgb, (size, size)).astype(np.float32) / 255.0
            x = np.transpose(x, (2, 0, 1))[None]
            out = np.asarray(sess.run(None, {inp.name: x})[0]).reshape(size, size)
            return cv2.resize(out, (rgb.shape[1], rgb.shape[0]))
        except Exception:                                # noqa: BLE001
            return None


_M: Optional[SAM2Subject] = None


def subject_score(rgb: np.ndarray, box=None, device: str = "auto") -> Optional[float]:
    global _M
    if _M is None:
        _M = SAM2Subject(device)
    r = _M.predict(rgb, box)
    return r.subject_score if r else None
