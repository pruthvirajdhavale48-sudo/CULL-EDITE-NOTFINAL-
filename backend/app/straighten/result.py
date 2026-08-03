"""Result types for AI Auto-Straightening."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class Estimate:
    """One estimator's opinion: a roll correction in degrees, plus how sure it is.

    `angle` is the correction to APPLY (rotate the image by this much to level it),
    not the measured tilt. Sign convention: positive = counter-clockwise.
    """
    angle: float = 0.0
    confidence: float = 0.0                 # 0..1
    detail: Dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.confidence > 0.0


@dataclass
class CropRect:
    """Normalised crop (0..1) plus the angle it was computed for."""
    top: float = 0.0
    left: float = 0.0
    bottom: float = 1.0
    right: float = 1.0
    angle: float = 0.0

    def as_dict(self) -> dict:
        return {"top": self.top, "left": self.left, "bottom": self.bottom,
                "right": self.right, "angle": round(self.angle, 3)}


@dataclass
class StraightenResult:
    """The public result of `auto_straighten()`."""
    rotation_angle: float = 0.0        # what the fusion believes, before gating
    confidence: float = 0.0
    scene_type: str = "unknown"

    face_angle: Optional[float] = None
    body_angle: Optional[float] = None
    line_angle: Optional[float] = None
    vanishing_point_angle: Optional[float] = None

    applied_rotation: float = 0.0      # 0.0 when gated out by confidence/limits
    crop_rectangle: Optional[CropRect] = None
    reason: str = ""                   # why it did (or didn't) rotate — user-facing
    debug_image: Optional[str] = None  # path to the overlay, when debug is on

    @property
    def applied(self) -> bool:
        return abs(self.applied_rotation) > 0.0

    def as_dict(self) -> dict:
        return {
            "rotation_angle": round(self.rotation_angle, 3),
            "confidence": round(self.confidence, 3),
            "scene_type": self.scene_type,
            "face_angle": None if self.face_angle is None else round(self.face_angle, 3),
            "body_angle": None if self.body_angle is None else round(self.body_angle, 3),
            "line_angle": None if self.line_angle is None else round(self.line_angle, 3),
            "vanishing_point_angle": (None if self.vanishing_point_angle is None
                                      else round(self.vanishing_point_angle, 3)),
            "applied_rotation": round(self.applied_rotation, 3),
            "crop_rectangle": self.crop_rectangle.as_dict() if self.crop_rectangle else None,
            "reason": self.reason,
            "debug_image": self.debug_image,
        }
