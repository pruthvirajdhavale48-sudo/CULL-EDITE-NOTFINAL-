"""High-resolution flyaway/baby-hair detector.

The old detector ran on the whole (often 512-scale) frame with a single black-hat kernel, so it
missed 1-3px strands, baby hairs, and low-contrast hair. This detects at HIGH resolution on a
head crop and combines several signals, then scores each strand so only confident hair is removed:

  1. crop a 2.5x face ROI and upscale its long edge to ~2048px  (thin hairs survive)
  2. hair mask   = BiSeNet hair (optionally ∪ SAM2), closed(3)/opened(1), edges softened
  3. boundary    = a band hugging the hair edge — the only place strands are sought
  4. thin lines  = ridge filter (Sato/Frangi, BOTH polarities) + Scharr/Sobel/Laplacian edges,
                   adaptively thresholded
  5. confidence  = connection-to-hair · hair-colour · thinness · ridge-strength  (keep > thr)
  6. exclusions  = eyes/brows/lips/nose + glasses/earring/necklace/cloth/hat (BiSeNet labels),
                   and anything NOT connected to the hair (leaves, branches, lace, veil, bg edges)

Returns a full-resolution boolean flyaway mask plus optional debug layers. Everything outside the
returned mask is left pixel-exact by the caller, so hair texture/highlight/colour is never touched.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger("cullandedit.retouch.flyaway")

# BiSeNet classes to never treat as hair (features + accessories).
_EXCLUDE_CLASSES = (2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 15, 16, 18)


class FlyawayDetector:
    def __init__(self, mask_engine=None, use_sam2: bool = False):
        self.masks = mask_engine          # for optional SAM2 hair refinement
        try:
            from .p3m import get_p3m       # trained matting -> accurate hair silhouette
            self.p3m = get_p3m()
        except Exception:                  # noqa: BLE001
            self.p3m = None
        # SAM2 hair refinement is OFF by default: at 2048px it costs ~15s/face AND, because a dark
        # chair/background reads like dark hair, it bleeds the mask outward (false strands). BiSeNet
        # hair + morphology is tighter and ~10x faster; flip this on only if you have a reason.
        self.use_sam2 = use_sam2
        self._target = 2048               # long-edge detection resolution

    # ------------------------------------------------------------------ #
    def detect(self, image: np.ndarray, hair_mask: Optional[np.ndarray], regions,
               boxes: list, strength: float = 60.0, want_debug: bool = False,
               fast: bool = False):
        """Returns (mask HxW bool, debug dict of HxW bool layers). fast=True lowers the detection
        resolution and uses fewer ridge scales for a quick live-preview."""
        import cv2
        # Always detect the head ROI at ~2048 (cropped from the SOURCE res, so fine wisps survive,
        # then standardised so ridge cost is bounded). Resolution is NOT lowered for `fast` — that
        # would drop sub-pixel baby hairs; speed comes from caching the pass instead.
        target = self._target
        H, W = image.shape[:2]
        full = np.zeros((H, W), dtype=bool)
        dbg = {k: np.zeros((H, W), dtype=bool) for k in
               ("hair", "boundary", "flyaways")} if want_debug else {}
        if not boxes:
            return full, dbg
        lm = regions.label_map
        hair = hair_mask if hair_mask is not None else np.zeros((H, W), bool)
        for (x, y, bw, bh) in boxes:
            cx, cy = x + bw / 2.0, y + bh / 2.0
            rw, rh = bw * 2.5, bh * 2.5
            x0, x1 = max(0, int(cx - rw / 2)), min(W, int(cx + rw / 2))
            y0, y1 = max(0, int(cy - rh / 2)), min(H, int(cy + rh / 2))
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            crop = image[y0:y1, x0:x1]
            hair_c = hair[y0:y1, x0:x1]
            lm_c = lm[y0:y1, x0:x1]
            # standardise the ROI to ~target: upscale small crops (survive tiny hairs) AND
            # downscale huge full-res crops (bound the ridge-filter cost).
            scale = min(4.0, target / max(crop.shape[:2]))
            if abs(scale - 1.0) > 0.05:
                interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
                hi = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=interp)
                hair_hi = cv2.resize(hair_c.astype(np.uint8), (hi.shape[1], hi.shape[0]),
                                     interpolation=cv2.INTER_NEAREST).astype(bool)
                lm_hi = cv2.resize(lm_c, (hi.shape[1], hi.shape[0]), interpolation=cv2.INTER_NEAREST)
            else:
                hi, hair_hi, lm_hi, scale = crop, hair_c.astype(bool), lm_c, 1.0

            # Prefer P3M's trained matte for the hair silhouette (BiSeNet mislabels faces as hair);
            # fall back to BiSeNet + morphology when P3M isn't available.
            p3m_ok = False
            if self.p3m is not None and self.p3m.available():
                matte = self.p3m.matte(hi, long_edge=1024)
                if matte is not None and (matte > 0.5).sum() > 500:
                    hair_hi = matte > 0.5
                    p3m_ok = True
            if not p3m_ok:
                hair_hi = self._refine_hair(hi, hair_hi)
            mask_hi, layers = self._detect_crop(hi, hair_hi, lm_hi, strength, scale,
                                                want_debug, fast, from_matte=p3m_ok)

            # map back to ROI resolution and place into the full frame
            def _back(m):
                mm = cv2.resize(m.astype(np.uint8), (x1 - x0, y1 - y0),
                                interpolation=cv2.INTER_NEAREST).astype(bool)
                return mm
            full[y0:y1, x0:x1] |= _back(mask_hi)
            if want_debug:
                for k in dbg:
                    if k in layers:
                        dbg[k][y0:y1, x0:x1] |= _back(layers[k])

        # HARD FACE GUARD (geometry, not segmentation): flyaways only exist at the crown and the
        # outer hair silhouette — NEVER on eyes/nose/mouth/cheeks. Whatever BiSeNet mislabels, we
        # blank the face interior below the hairline so the retouch can never damage the face.
        protect = self._face_protect(boxes, (H, W))
        full &= ~protect
        if want_debug:
            dbg["flyaways"] = dbg.get("flyaways", np.zeros((H, W), bool)) & ~protect
        return full, dbg

    @staticmethod
    def _face_protect(boxes, shape):
        """Boolean mask of the face interior to never touch: an ellipse over each face from just
        below the hairline (~15% down) to the chin — leaves the crown/forehead-top and the sides
        (where real flyaways are) free."""
        import cv2
        H, W = shape
        m = np.zeros((H, W), dtype=np.uint8)
        for (x, y, bw, bh) in boxes:
            cx = int(x + bw / 2.0)
            cy = int(y + 0.60 * bh)              # centre of the lower-face ellipse
            ax = int(bw * 0.52)                  # a bit wider than the face
            ay = int(bh * 0.50)                  # from ~15% down to the chin
            cv2.ellipse(m, (cx, cy), (ax, ay), 0, 0, 360, 1, -1)
        return m.astype(bool)

    # ------------------------------------------------------------------ #
    def _refine_hair(self, crop: np.ndarray, hair: np.ndarray) -> np.ndarray:
        """BiSeNet hair ∪ SAM2 (if available), then close(3)/open(1) + soft edges."""
        import cv2
        m = hair.astype(np.uint8)
        if self.use_sam2 and self.masks is not None and hair.sum() > 200:
            try:
                sam = self.masks.refine(crop, hair)     # SAM2-sharpened hair, anchored to BiSeNet
                m = (m.astype(bool) | sam.astype(bool)).astype(np.uint8)
            except Exception:  # noqa: BLE001
                pass
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(3))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disk(1))
        return m.astype(bool)

    # ------------------------------------------------------------------ #
    def _detect_crop(self, crop, hair, lm, strength, scale, want_debug, fast=False, from_matte=False):
        import cv2
        from skimage.filters import sato
        h, w = crop.shape[:2]
        s = float(np.clip(strength, 0, 100))
        px = scale                                   # 1 original px ≈ `scale` hi-res px

        if hair.sum() < 50:
            return np.zeros((h, w), bool), {}
        # boundary band around the hair edge (where strands live). Width grows with strength so the
        # slider spans CONSERVATIVE (narrow, near the edge) -> AGGRESSIVE (reaches far-out wisps).
        d_out = int((8 + 1.3 * s) * max(1.0, px))
        boundary = _dilate(hair, d_out) & ~_erode(hair, int(4 * max(1, px)))
        for cls in _EXCLUDE_CLASSES:
            boundary &= ~_dilate(lm == cls, int(6 * max(1, px)))
        if boundary.sum() < 30:
            return np.zeros((h, w), bool), {}

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        # ridge/tubeness — detect BOTH bright-on-dark and dark-on-bright strands
        sig = [1.0 * px, 2.0 * px, 3.0 * px]
        ridge = np.maximum(sato(gray, sigmas=sig, black_ridges=True),
                           sato(gray, sigmas=sig, black_ridges=False))
        ridge = _norm(np.nan_to_num(ridge))
        # fine edges (Scharr + Laplacian) catch 1px hairs the ridge filter under-weights
        sch = cv2.magnitude(cv2.Scharr(gray, cv2.CV_32F, 1, 0), cv2.Scharr(gray, cv2.CV_32F, 0, 1))
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        edges = _norm(sch) * 0.6 + _norm(lap) * 0.4
        resp = ridge * 0.6 + edges * 0.4

        # adaptive threshold within the boundary band (more sensitive as strength rises)
        vals = resp[boundary]
        thr = float(vals.mean() + (1.0 - 0.008 * s) * vals.std())
        ridge_cand = (resp > thr) & boundary

        # hair-colour reference (Lab distance to the subject's own hair)
        core = _erode(hair, int(4 * max(1, px)))
        if from_matte and core.any():
            # P3M's silhouette is the whole person (face/neck included); sample the colour reference
            # only from the CROWN (top of the silhouette) so it's real hair, not skin.
            ys = np.where(core.any(axis=1))[0]
            cut = ys[0] + int(0.45 * (ys[-1] - ys[0]))
            core = core.copy()
            core[cut:, :] = False
        if core.sum() > 60:
            lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
            mu = lab[core].mean(0)
            spread = float(np.percentile(np.linalg.norm(lab[core] - mu, axis=1), 80))
            tol = spread * (1.1 + 0.010 * s) + 16.0
            cdist = np.linalg.norm(lab - mu, axis=2)
            ridge_cand &= cdist < tol
            cand = ridge_cand
            if s >= 45:
                outer = _dilate(hair, d_out) & ~_dilate(hair, int(2 * max(1, px)))
                for cls in _EXCLUDE_CLASSES:
                    outer &= ~_dilate(lm == cls, int(6 * max(1, px)))
                cand = ridge_cand | (outer & (cdist < (0.55 + 0.002 * s) * tol))
        else:
            lab, mu, tol = None, None, None
            cand = ridge_cand

        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, _disk(2)).astype(bool)
        # strict per-strand scoring (connectivity + thinness) — this is what keeps it SAFE (it is
        # what prevents grabbing face-adjacent pixels and smudging the background onto the face).
        keep, _ = self._score(cand, hair, resp, lab, mu, tol, s, px)
        if want_debug:
            return keep, {"hair": hair, "boundary": boundary, "flyaways": keep}
        return keep, {}

    # ------------------------------------------------------------------ #
    @staticmethod
    def _score(cand, hair, resp, lab, mu, tol, s, px):
        """Confidence = connection · colour · thinness · ridge. Keep > threshold (falls with
        strength). The connection term hard-rejects anything not attached to the hair."""
        import cv2
        h, w = cand.shape
        keep = np.zeros((h, w), np.uint8)
        if cand.sum() == 0:
            return keep.astype(bool), 0.0
        # distance (in px) from every pixel to the hair body
        dist_to_hair = cv2.distanceTransform((~hair).astype(np.uint8), cv2.DIST_L2, 3)
        # Connectivity + confidence both scale with strength: low slider = CONSERVATIVE (strand must
        # root very close to the hair, high confidence), high slider = AGGRESSIVE (reach + accept
        # fainter strands). This is what makes the single slider a safe->aggressive dial.
        conn_max = (6.0 + 0.13 * s) * max(1.0, px)  # ~8px (safe) .. ~19px (aggressive)
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
        thr = 0.86 - 0.006 * s                      # 0.86 (very safe) .. 0.26 (aggressive)
        max_area = 0.05 * float(hair.sum())
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw_, bh_ = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < 2 or area > max_area:
                continue
            comp = lbl == i
            root = float(dist_to_hair[comp].min())          # nearest approach to hair
            if root > conn_max:
                continue                                     # not attached → leaf/branch/lace/bg
            length = float(max(bw_, bh_))
            width = area / max(1.0, length)                  # mean thickness
            elong = length / max(1.0, min(bw_, bh_))
            conn_score = float(np.clip(1.0 - root / conn_max, 0, 1))
            thin_score = float(np.clip(1.0 - (width - 1.0) / (7.0 * px), 0, 1))
            long_score = float(np.clip((elong - 1.2) / 3.0, 0, 1))
            ridge_score = float(np.clip(resp[comp].mean(), 0, 1))
            color_score = 1.0
            if lab is not None:
                cd = float(np.linalg.norm(lab[comp] - mu, axis=1).mean())
                color_score = float(np.clip(1.0 - cd / (tol + 1e-3), 0, 1))
            conf = (0.34 * conn_score + 0.22 * color_score + 0.20 * thin_score
                    + 0.12 * long_score + 0.12 * ridge_score)
            if conf >= thr:
                keep[comp] = 1
        # expand 2px + a touch of dilation so the whole strand (not just its core) is covered
        keep = cv2.dilate(keep, _disk(int(round(2 * max(1, px)))))
        return keep.astype(bool), thr


# --------------------------------------------------------------------------- #
def _disk(r):
    import cv2
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dilate(m, k):
    import cv2
    return cv2.dilate(m.astype(np.uint8), _disk(k)).astype(bool) if k > 0 else m.astype(bool)


def _erode(m, k):
    import cv2
    return cv2.erode(m.astype(np.uint8), _disk(k)).astype(bool) if k > 0 else m.astype(bool)


def _norm(x):
    x = x.astype(np.float32)
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
