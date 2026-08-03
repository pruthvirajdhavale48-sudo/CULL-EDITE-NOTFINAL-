"""Precise masks (Step 2) — SAM2 refines the coarse BiSeNet regions.

BiSeNet gives good semantic regions; SAM2 sharpens their boundaries (hairline, ear edges, lip
line) so downstream edits stay exactly inside the intended area. When SAM2 is not installed the
coarse BiSeNet mask is used as-is — correct, just softer at the edges — so the pipeline runs
either way.

Also builds the STRAY-HAIR mask for the hair step: the thin hair pixels that sit OUTSIDE the
main hair body (flyaways over skin/background), which is what FireRed should clean.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .config import CONFIG

log = logging.getLogger("cullandedit.retouch.masks")


class MaskEngine:
    def __init__(self):
        self._predictor = None
        self._tried = False

    # --- SAM2 ---------------------------------------------------------------- #
    def _sam2(self):
        if self._tried:
            return self._predictor
        self._tried = True
        try:
            from .adapters.base import BaseAdapter  # noqa: F401 (keeps import graph explicit)
            from .inference import select_backend
            import glob
            import os
            spec = CONFIG.spec("sam2")
            ckpts = glob.glob(os.path.join(str(spec.dir), "**", "*.pt"), recursive=True)
            if not ckpts:
                return None
            from sam2.build_sam import build_sam2  # type: ignore
            from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
            device = select_backend().device
            # cfg name is shipped alongside the checkpoint in the HF snapshot.
            cfg = _find_cfg(spec.dir) or "sam2_hiera_l.yaml"
            model = build_sam2(cfg, ckpts[0], device=device)
            self._predictor = SAM2ImagePredictor(model)
        except Exception as e:  # noqa: BLE001
            log.info("SAM2 unavailable (%s) — using BiSeNet masks as-is", e)
            self._predictor = None
        return self._predictor

    def refine(self, image: np.ndarray, coarse: np.ndarray) -> np.ndarray:
        """Sharpen a coarse boolean region using SAM2 (points sampled from the region)."""
        pred = self._sam2()
        if pred is None or coarse.sum() < 25:
            return coarse.astype(bool)
        try:
            pred.set_image(image)
            ys, xs = np.where(coarse)
            idx = np.linspace(0, len(xs) - 1, num=min(8, len(xs))).astype(int)
            pts = np.stack([xs[idx], ys[idx]], axis=1).astype(np.float32)
            labels = np.ones(len(pts), dtype=np.int32)
            masks, scores, _ = pred.predict(point_coords=pts, point_labels=labels,
                                            multimask_output=True)
            best = masks[int(np.argmax(scores))].astype(bool)
            # Keep the refinement anchored to the semantic region (never grow beyond a dilation).
            return best & _dilate(coarse, 12)
        except Exception as e:  # noqa: BLE001
            log.info("SAM2 refine failed (%s) — coarse mask kept", e)
            return coarse.astype(bool)

    # --- stray-hair mask ----------------------------------------------------- #
    def stray_hair(self, hair_mask: np.ndarray) -> np.ndarray:
        """Thin hair pixels outside the main hair body = flyaways/strays to clean."""
        body = _erode(hair_mask, 6)              # the solid hairstyle
        strays = hair_mask & ~_dilate(body, 4)   # thin bits hanging off it
        return strays

    def flyaway_mask(self, image: np.ndarray, hair_mask: Optional[np.ndarray], regions,
                     boxes: list, strength: float = 60.0) -> np.ndarray:
        """Detect real flyaways — thin HAIR strands crossing OUTSIDE the solid hairstyle, over
        background or skin — which BiSeNet's hair blob never captures.

        Two signals combined (so it works over BOTH bright and dark backgrounds):
          • line-ness: max(black-hat, top-hat) morphology → thin structures of EITHER polarity
            (dark strands on light bg AND light strands on dark bg).
          • hair-colour: the pixel matches the subject's own hair colour (Lab distance), which is
            what tells a flyaway apart from lace / necklace / foliage / a dark chair.
        Restricted to a head-halo zone (from face boxes + dilated hair) that excludes the dense
        hairstyle body and the facial features. Only elongated components are kept. Strength lowers
        the line threshold and widens the colour tolerance.
        """
        import cv2
        h, w = image.shape[:2]
        s = float(np.clip(strength, 0, 100))
        has_hair = hair_mask is not None and hair_mask.any()
        # Zone = a band HUGGING the hair edge (flyaways emanate from the hair, not the whole head).
        # This is the key guard: glasses, jewellery, an object in-hand, clothing patterns — all far
        # from the hair — are never in scope. If no hair was parsed, look only just ABOVE the face.
        if has_hair:
            d = int(25 + 0.5 * s)                    # 25..75px halo, wider at higher strength
            zone = _dilate(hair_mask, d) & ~_erode(hair_mask, 12)
        else:
            zone = np.zeros((h, w), dtype=bool)
            for (x, y, bw, bh) in boxes:
                x0, x1 = max(0, int(x - 0.3 * bw)), min(w, int(x + bw + 0.3 * bw))
                y0, y1 = max(0, int(y - 1.0 * bh)), max(0, int(y - 0.05 * bh))
                zone[y0:y1, x0:x1] = True
        # Exclude facial features AND accessories via BiSeNet labels (glasses/earring/necklace/
        # cloth/hat) so dark frames or patterns are never mistaken for hair.
        lm = regions.label_map
        for cls in (2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 15, 16, 18):
            zone &= ~_dilate(lm == cls, 9)
        if zone.sum() < 50:
            return np.zeros((h, w), dtype=bool)

        # 1) thin line structures, either polarity
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        line = np.maximum(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker),
                          cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, ker))
        thin = line > max(5.0, 24.0 - 0.16 * s)

        # 2) hair-colour gate (Lab distance to the subject's own hair)
        haircolor = np.ones((h, w), dtype=bool)
        core = _erode(hair_mask, 5) if has_hair else None
        if core is not None and core.sum() > 60:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
            cpx = lab[core]
            mu = cpx.mean(0)
            spread = float(np.percentile(np.linalg.norm(cpx - mu, axis=1), 80))
            tol = spread * (1.1 + 0.010 * s) + 14.0
            haircolor = np.linalg.norm(lab - mu, axis=2) < tol

        cand = (thin & haircolor & zone).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
        keep = np.zeros_like(cand)
        zarea = int(zone.sum())
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw_, bh_ = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < 4:
                continue
            fill = area / float(max(1, bw_ * bh_))                 # sparse in bbox
            elong = max(bw_, bh_) / float(max(1, min(bw_, bh_)))   # or clearly elongated
            if area < 0.03 * zarea and (fill < 0.55 or elong > 2.5):
                keep[lbl == i] = 1
        return cv2.dilate(keep, np.ones((3, 3), np.uint8)).astype(bool)


def _find_cfg(d) -> Optional[str]:
    import glob
    import os
    for y in glob.glob(os.path.join(str(d), "**", "*.yaml"), recursive=True):
        return os.path.basename(y)
    return None


def _dilate(m: np.ndarray, k: int) -> np.ndarray:
    try:
        import cv2
        return cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    except Exception:
        return m.astype(bool)


def _erode(m: np.ndarray, k: int) -> np.ndarray:
    try:
        import cv2
        return cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    except Exception:
        return m.astype(bool)
