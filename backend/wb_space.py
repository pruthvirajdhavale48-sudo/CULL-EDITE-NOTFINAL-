"""
wb_space.py — White balance target space and as-shot conditioning.

WHY THIS EXISTS
---------------
Lightroom's Temperature slider is in Kelvin, which is a *reciprocal* scale.
A 200K error at 2900K is a strongly visible shift; a 200K error at 8000K is
invisible. Regressing on Kelvin therefore gives a loss surface dominated by
the high end, and the network's least-bad compromise is to predict near the
dataset mean. That single failure produces BOTH observed symptoms:

    outdoor 7500K  --shrunk toward mean-->  5200K  => renders TOO BLUE
    indoor  2900K  --shrunk toward mean-->  4300K  => renders TOO WARM

The fix is to regress in mired space (MK^-1 = 1e6 / K), which is perceptually
near-uniform, then z-score it so both output dims have unit scale.

This module owns the ONLY conversion between model units and Lightroom units.
Nothing else in the codebase should call 1e6/K by hand.

Dependencies: numpy. exiftool binary on PATH (as-shot extraction only).
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# --------------------------------------------------------------------------
# Hard limits. Lightroom's Temp slider for raw files is 2000K..50000K, but
# nothing in a wedding catalog lives outside this window. Clamping here stops
# a single mislabeled frame from wrecking the z-score statistics.
# --------------------------------------------------------------------------
KELVIN_MIN = 2000.0
KELVIN_MAX = 12000.0
MIRED_MIN = 1e6 / KELVIN_MAX   # ~83.3
MIRED_MAX = 1e6 / KELVIN_MIN   # 500.0

TINT_MIN = -150.0
TINT_MAX = 150.0


def kelvin_to_mired(k: np.ndarray | float) -> np.ndarray:
    """Kelvin -> micro-reciprocal degrees. Perceptually near-uniform."""
    k = np.clip(np.asarray(k, dtype=np.float64), KELVIN_MIN, KELVIN_MAX)
    return 1e6 / k


def mired_to_kelvin(m: np.ndarray | float) -> np.ndarray:
    """Micro-reciprocal degrees -> Kelvin."""
    m = np.clip(np.asarray(m, dtype=np.float64), MIRED_MIN, MIRED_MAX)
    return 1e6 / m


# --------------------------------------------------------------------------
# Target space
# --------------------------------------------------------------------------

@dataclass
class WBTargetSpace:
    """
    Bidirectional map between Lightroom (Temp K, Tint) and the 2-D normalized
    vector the network regresses.

    Two modes:

      residual=False (default)
          target = z( mired(Temp_final) ), z( Tint_final )
          Model predicts the absolute illuminant. As-shot is supplied as a
          conditioning INPUT instead (see AsShot below), which gets most of
          the benefit of a residual formulation without requiring the as-shot
          Kelvin to be on the same calibration scale as Lightroom's.

      residual=True
          target = z( mired(Temp_final) - mired(Temp_asshot) ), z( Tint_final - Tint_asshot )
          Lower target variance and therefore easier to fit, BUT only valid if
          your as-shot Temp/Tint are genuinely on Lightroom's scale. Canon's
          EXIF ColorTemperature tag is NOT identical to Lightroom's as-shot
          number -- Lightroom derives its value from AsShotNeutral through the
          DNG colour profile. Verify before enabling (see verify_asshot_scale).

    Statistics MUST be fit on the training split only.
    """

    mired_mean: float
    mired_std: float
    tint_mean: float
    tint_std: float
    residual: bool = False

    # ---------------- construction ----------------

    @classmethod
    def fit(
        cls,
        temps_k: Sequence[float],
        tints: Sequence[float],
        asshot_temps_k: Sequence[float] | None = None,
        asshot_tints: Sequence[float] | None = None,
        residual: bool = False,
    ) -> "WBTargetSpace":
        temps_k = np.asarray(temps_k, dtype=np.float64)
        tints = np.clip(np.asarray(tints, dtype=np.float64), TINT_MIN, TINT_MAX)

        m = kelvin_to_mired(temps_k)
        t = tints

        if residual:
            if asshot_temps_k is None or asshot_tints is None:
                raise ValueError("residual=True requires as-shot temps and tints")
            m = m - kelvin_to_mired(np.asarray(asshot_temps_k, dtype=np.float64))
            t = t - np.clip(np.asarray(asshot_tints, dtype=np.float64), TINT_MIN, TINT_MAX)

        m_std = float(m.std())
        t_std = float(t.std())
        if m_std < 1e-6 or t_std < 1e-6:
            raise ValueError(
                f"Degenerate target spread (mired std={m_std:.4g}, tint std={t_std:.4g}). "
                "Check that you are reading edited develop settings, not as-shot defaults."
            )

        return cls(
            mired_mean=float(m.mean()),
            mired_std=m_std,
            tint_mean=float(t.mean()),
            tint_std=t_std,
            residual=residual,
        )

    # ---------------- encode / decode ----------------

    def encode(
        self,
        temps_k: Sequence[float],
        tints: Sequence[float],
        asshot_temps_k: Sequence[float] | None = None,
        asshot_tints: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Lightroom units -> (N, 2) normalized target for the loss."""
        m = kelvin_to_mired(np.asarray(temps_k, dtype=np.float64))
        t = np.clip(np.asarray(tints, dtype=np.float64), TINT_MIN, TINT_MAX)

        if self.residual:
            if asshot_temps_k is None or asshot_tints is None:
                raise ValueError("residual space requires as-shot values at encode time")
            m = m - kelvin_to_mired(np.asarray(asshot_temps_k, dtype=np.float64))
            t = t - np.clip(np.asarray(asshot_tints, dtype=np.float64), TINT_MIN, TINT_MAX)

        return np.stack(
            [(m - self.mired_mean) / self.mired_std,
             (t - self.tint_mean) / self.tint_std],
            axis=-1,
        ).astype(np.float32)

    def decode(
        self,
        y: np.ndarray,
        asshot_temps_k: Sequence[float] | None = None,
        asshot_tints: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """(N, 2) network output -> (Temp Kelvin, Tint) for the XMP writer."""
        y = np.asarray(y, dtype=np.float64).reshape(-1, 2)
        m = y[:, 0] * self.mired_std + self.mired_mean
        t = y[:, 1] * self.tint_std + self.tint_mean

        if self.residual:
            if asshot_temps_k is None or asshot_tints is None:
                raise ValueError("residual space requires as-shot values at decode time")
            m = m + kelvin_to_mired(np.asarray(asshot_temps_k, dtype=np.float64))
            t = t + np.clip(np.asarray(asshot_tints, dtype=np.float64), TINT_MIN, TINT_MAX)

        temps = mired_to_kelvin(m)
        tints = np.clip(t, TINT_MIN, TINT_MAX)
        return temps, tints

    # ---------------- persistence ----------------

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "WBTargetSpace":
        return cls(**json.loads(Path(path).read_text()))


# --------------------------------------------------------------------------
# As-shot conditioning
# --------------------------------------------------------------------------

@dataclass
class AsShot:
    """As-shot white balance read from a Smart Preview DNG (preferred) or CR3."""
    neutral_r: float          # AsShotNeutral R component
    neutral_g: float
    neutral_b: float
    canon_temp_k: float | None   # Canon EXIF ColorTemperature; NOT Lightroom's scale
    source: str


_EXIFTOOL_TAGS = [
    "-AsShotNeutral",
    "-ColorTemperature",
    "-WB_RGGBLevelsAsShot",
]


def read_asshot(path: str | Path, exiftool: str = "exiftool") -> AsShot:
    """
    Read as-shot WB.

    Prefer the Smart Preview DNG over the original CR3: Adobe writes
    AsShotNeutral into the Smart Preview itself, so the value is guaranteed
    self-consistent with the develop settings you are training against.
    """
    path = str(path)
    out = subprocess.run(
        [exiftool, "-j", "-n", *_EXIFTOOL_TAGS, path],
        capture_output=True, text=True, check=True,
    )
    meta = json.loads(out.stdout)[0]

    neutral = meta.get("AsShotNeutral")
    if isinstance(neutral, str):
        neutral = [float(v) for v in neutral.split()]

    if neutral is None:
        # CR3 fallback: derive neutral from the RGGB as-shot levels.
        levels = meta.get("WB_RGGBLevelsAsShot")
        if levels is None:
            raise ValueError(f"No AsShotNeutral or WB_RGGBLevelsAsShot in {path}")
        if isinstance(levels, str):
            levels = [float(v) for v in levels.split()]
        r, g1, g2, b = levels[:4]
        g = 0.5 * (g1 + g2)
        # Levels are the divisors' inverse: neutral is proportional to 1/level.
        neutral = [g / r, 1.0, g / b]
        neutral = [1.0 / v for v in neutral]
        src = "cr3:WB_RGGBLevelsAsShot"
    else:
        src = "dng:AsShotNeutral"

    ct = meta.get("ColorTemperature")
    ct = float(ct) if ct not in (None, "", 0) else None

    return AsShot(
        neutral_r=float(neutral[0]),
        neutral_g=float(neutral[1]),
        neutral_b=float(neutral[2]),
        canon_temp_k=ct,
        source=src,
    )


def asshot_feature_vector(a: AsShot) -> np.ndarray:
    """
    3-D conditioning vector to concatenate onto the pooled ConvNeXt features.

    Uses log channel ratios (scale-invariant, symmetric around neutral) plus
    the camera's own temperature estimate in mired space. Because these are
    INPUTS rather than target offsets, they do not need to be calibrated to
    Lightroom's scale -- they only need to be internally consistent.
    """
    r = max(a.neutral_r, 1e-6)
    g = max(a.neutral_g, 1e-6)
    b = max(a.neutral_b, 1e-6)

    log_rg = float(np.log(r / g))
    log_bg = float(np.log(b / g))

    if a.canon_temp_k:
        cam_mired = float(kelvin_to_mired(a.canon_temp_k))
    else:
        cam_mired = float(0.5 * (MIRED_MIN + MIRED_MAX))

    # Centre roughly on daylight so an untrained head starts near zero.
    cam_mired_n = (cam_mired - 185.0) / 100.0   # ~5400K centre, ~100 mired scale

    return np.array([log_rg, log_bg, cam_mired_n], dtype=np.float32)


def verify_asshot_scale(
    asshot_temps_k: Iterable[float],
    lightroom_asshot_temps_k: Iterable[float],
    tol_mired: float = 12.0,
) -> dict:
    """
    Before enabling residual=True, confirm your as-shot source agrees with
    Lightroom's own 'As Shot' reading. Collect a few dozen photos you have NOT
    edited (Lightroom shows as-shot Temp/Tint for those) and compare.

    A median absolute error above ~12 mired means the two are on different
    scales and residual mode will inject a systematic bias.
    """
    a = kelvin_to_mired(np.asarray(list(asshot_temps_k), dtype=np.float64))
    b = kelvin_to_mired(np.asarray(list(lightroom_asshot_temps_k), dtype=np.float64))
    err = a - b
    mae = float(np.median(np.abs(err)))
    return {
        "median_abs_error_mired": mae,
        "bias_mired": float(np.median(err)),
        "safe_for_residual_mode": mae <= tol_mired,
        "n": int(len(err)),
    }


__all__ = [
    "kelvin_to_mired", "mired_to_kelvin",
    "WBTargetSpace", "AsShot", "read_asshot",
    "asshot_feature_vector", "verify_asshot_scale",
    "KELVIN_MIN", "KELVIN_MAX", "MIRED_MIN", "MIRED_MAX", "TINT_MIN", "TINT_MAX",
]
