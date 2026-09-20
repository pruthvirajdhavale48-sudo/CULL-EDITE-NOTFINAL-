"""EXIF conditioning features for scene-aware WB (Step 2 §1).

Root cause #2: the camera's as-shot Kelvin — the strongest illuminant cue — is used only as the
delta anchor, never as an INPUT the fusion can attend to. This builds the conditioning vector that
becomes a dedicated fusion token (see models.fusion_model), so the transformer can modulate the
visual features by illuminant class rather than only correcting the final scalar.

Features (continuous, NOT bucketed — the indoor/mixed/outdoor buckets are for loss+gate only):
  k_norm     = (log(ColorTempAsShot) - log(5000)) / log(2)   # primary; perceptual (multiplicative)
  ev_proxy_n = normalized log2(ISO * (1/shutter) / f^2)      # separates dim interiors from bright
                                                              #   overcast, which k_norm conflates
  has_exif_wb                                                 # 1 if as-shot Kelvin is a real reading

DERIVED-FROM-CACHE NOTE: the shipping s-cache stores `as_shot_temp` (→ k_norm, exact) and the
normalized metadata token (iso/exposure/aperture), from which ev_proxy is RECONSTRUCTED here — so
Step 2 needs no re-embed. `ColorTempMeasured` and a per-frame true `has_exif_wb` require raw EXIF
(RAWs are offline) and are a future re-embed; until then has_exif_wb defaults to 1. Missing/zeroed
conditioning + has_exif_wb=0 is honored for any sample whose as-shot is absent.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

REF_KELVIN = 5000.0
COND_DIM = 2                                    # [k_norm, has_exif_wb]
_LOG2 = math.log(2.0)
# NOTE: ev_proxy is intentionally DROPPED this round. Its metadata normalization is global (fixed
# constants in dataset.metadata._norm, not fit per-shoot), so it does NOT leak shoot identity — but
# the reconstruction from the cached token was miscalibrated and it is redundant with the metadata
# token the fusion already sees. Ship k_norm + has_exif_wb only; revisit ev_proxy from raw EXIF in
# a future re-embed if the ablation shows the conditioning token earns its keep.
_EV_CENTER, _EV_SCALE = 12.0, 4.0


def k_norm(as_shot_temp: Optional[float]) -> float:
    if as_shot_temp is None or not np.isfinite(as_shot_temp) or as_shot_temp <= 0:
        return 0.0
    return (math.log(float(as_shot_temp)) - math.log(REF_KELVIN)) / _LOG2


def _ev_proxy_from_metadata(meta: np.ndarray) -> float:
    """Reconstruct ev_proxy from the normalized metadata token (see dataset.metadata._norm):
    meta[0]=log2(iso/100)/8, meta[1]=log2(shutter_s)/10, meta[2]=(aperture-4)/4. Approximate — the
    aperture unit (f-number vs APEX) is ambiguous in the catalog, but the proxy only needs to be
    monotone in scene brightness. Returns a centred/scaled value; 0 when metadata is degenerate."""
    try:
        log2_iso = math.log2(100.0) + 8.0 * float(meta[0])
        log2_shutter = 10.0 * float(meta[1])                 # shutter seconds
        f_number = max(0.7, 4.0 * float(meta[2]) + 4.0)      # treat aperture field as ~f-number
        ev = log2_iso - log2_shutter - 2.0 * math.log2(f_number)
        return (ev - _EV_CENTER) / _EV_SCALE
    except (ValueError, IndexError, TypeError):
        return 0.0


def conditioning_vector(sample, has_exif_wb: bool = True) -> np.ndarray:
    """The (COND_DIM,) conditioning vector for one X10Sample, from cached fields only.

    A future clean re-embed can attach a precomputed `sample.cond`; if present it is used verbatim.
    Otherwise k_norm comes from the exact cached `as_shot_temp` and ev_proxy is reconstructed from
    the metadata token. `has_exif_wb=False` zero-fills the WB cue and flags the frame."""
    pre = getattr(sample, "cond", None)
    if pre is not None:
        return np.asarray(pre, np.float32)[:COND_DIM]
    if not has_exif_wb or sample.as_shot_temp is None:
        return np.array([0.0, 0.0], np.float32)                  # zero-filled + has_exif_wb=0
    return np.array([k_norm(sample.as_shot_temp), 1.0], np.float32)


def has_exif_wb_of(sample) -> bool:
    """Whether this sample carries a real as-shot WB reading (drives stratum + the indicator)."""
    pre = getattr(sample, "cond", None)
    if pre is not None:
        return bool(np.asarray(pre)[2] >= 0.5)
    return sample.as_shot_temp is not None
