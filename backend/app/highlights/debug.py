"""Debug overlay — what the recovery actually saw.

Red = blown regions it will recover. Blue = regions it refused (skin, dress, too mild).
Green = the protection mask (faces, skin, dress, people). Plus the decision per region.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger("cullandedit.highlights.debug")


def render(bgr: np.ndarray, analysis, protection, result, out_path: Path) -> Optional[str]:
    try:
        import cv2
    except Exception:
        return None
    try:
        img = bgr.copy()
        H, W = img.shape[:2]

        # Protection in green — everything we promised not to touch.
        if protection.mask.any():
            g = np.zeros_like(img)
            g[..., 1] = (protection.mask * 255).astype(np.uint8)
            img = cv2.addWeighted(img, 1.0, g, 0.35, 0)

        for region, rr in zip(analysis.regions, result.regions):
            colour = (60, 60, 235) if rr.applied else (235, 160, 60)   # red / blue
            edge = cv2.morphologyEx(region.mask.astype(np.uint8), cv2.MORPH_GRADIENT,
                                    np.ones((3, 3), np.uint8))
            img[edge > 0] = colour
            l, t, r, b = region.bbox
            cv2.putText(img, f"{rr.label} {rr.severity:.0%}",
                        (int(l * W) + 4, max(14, int(t * H) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)

        rows = [f"blown {result.blown_frac:.1%}",
                f"protect: {'+'.join(protection.sources) or 'none'}",
                result.reason]
        for rr in result.regions:
            if rr.applied and rr.strength:
                rows.append(f"  {rr.label}: Exp {rr.strength.exposure:+.2f}  "
                            f"Hi {rr.strength.highlights:+.0f}  Wh {rr.strength.whites:+.0f}")

        pad, lh = 12, 20
        box_h = lh * len(rows) + pad * 2
        ov = img.copy()
        cv2.rectangle(ov, (pad, pad), (pad + 430, pad + box_h), (20, 20, 20), -1)
        cv2.addWeighted(ov, 0.62, img, 0.38, 0, img)
        y = pad + lh
        for r in rows:
            cv2.putText(img, r[:56], (pad * 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (245, 245, 245), 1, cv2.LINE_AA)
            y += lh

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return str(out_path)
    except Exception as e:
        log.warning("highlight debug overlay failed: %s", e)
        return None
