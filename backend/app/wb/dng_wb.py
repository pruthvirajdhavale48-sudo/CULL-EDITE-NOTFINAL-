"""DNG camera neutral conversion. Mirrored in Learner and CULL&EDIT.

Follow Adobe DNG color specification: AnalogBalance * CameraCalibration *
ColorMatrix, interpolated in reciprocal temperature. Neutral channel spread
alone cannot identify missing WB: Smart Previews rescale stored channels.
"""
import numpy as np

TAGS = ("AsShotNeutral", "AnalogBalance", "ColorMatrix1", "ColorMatrix2",
        "CameraCalibration1", "CameraCalibration2", "CalibrationIlluminant1",
        "CalibrationIlluminant2", "CameraCalibrationSignature", "ProfileCalibrationSignature")
ILLUMINANTS = {17: 2856., 18: 4874., 19: 6774., 20: 5503., 21: 6504.,
               22: 7504., 23: 5003., 24: 3200.}


def from_tags(tags, uv_to_temp_tint):
    """Return Kelvin/tint or None for incomplete/invalid camera metadata."""
    def values(key):
        v = tags.get(key)
        if isinstance(v, str):
            v = v.replace(',', ' ').split()
        return np.asarray(v, dtype=float).reshape(-1)
    try:
        neutral = values("AsShotNeutral")
        if neutral.size != 3 or not np.all(np.isfinite(neutral)) or np.any(neutral <= 0):
            return None
        balance = values("AnalogBalance") if "AnalogBalance" in tags else np.ones(3)
        if balance.size != 3 or not np.all(np.isfinite(balance)) or np.any(balance <= 0):
            return None
        matched = tags.get("CameraCalibrationSignature", "") == tags.get("ProfileCalibrationSignature", "")
        matrices = []
        for i in (1, 2):
            if f"ColorMatrix{i}" not in tags:
                continue
            cm = values(f"ColorMatrix{i}").reshape(3, 3)
            cc = (values(f"CameraCalibration{i}").reshape(3, 3)
                  if matched and f"CameraCalibration{i}" in tags else np.eye(3))
            matrix = np.diag(balance) @ cc @ cm
            if not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix)) < 1e-12:
                return None
            illum = values(f"CalibrationIlluminant{i}")[0] if f"CalibrationIlluminant{i}" in tags else 0
            matrices.append((ILLUMINANTS.get(int(illum)), matrix))
        if not matrices:
            return None
        temperature = 5000.
        for _ in range(40):
            matrix = matrices[-1][1]
            if len(matrices) == 2:
                (t1, m1), (t2, m2) = matrices
                if t1 and t2 and t1 != t2:
                    weight = np.clip((1 / temperature - 1 / t2) / (1 / t1 - 1 / t2), 0, 1)
                    matrix = weight * m1 + (1 - weight) * m2
            xyz = np.linalg.solve(matrix, neutral)
            if not np.all(np.isfinite(xyz)) or np.any(xyz <= 0):
                return None
            x, y = xyz[:2] / xyz.sum()
            denominator = -2 * x + 12 * y + 3
            result = uv_to_temp_tint(4 * x / denominator, 6 * y / denominator)
            if not result or not np.all(np.isfinite(result)):
                return None
            updated, tint = result
            if not 1500 <= updated <= 20000 or abs(tint) >= 149:
                return None
            if abs(updated - temperature) < .01:
                return float(updated), float(tint)
            temperature = updated
        return None
    except (TypeError, ValueError, IndexError, np.linalg.LinAlgError, OverflowError):
        return None
