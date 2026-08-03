"""Camera identity as a model INPUT — so edits are camera-aware, not generic.

WHY, measured on this photographer's own 62,225 hand-edited photos across 14 bodies.
For two cameras shooting the SAME 10-minute window (same light, same scene), the
temperature they were given by hand:

    BETWEEN two bodies, same window : median |Δtemp|  501 K   (n=1627)
    NULL, one body split at random  : median |Δtemp|   82 K   (n=6066)
    ratio 6.13x, Mann-Whitney p ≈ 0  -> the camera CARRIES REAL SIGNAL

The null is the same statistic on the same window with no camera difference by
construction, so 501 K is not the photographer's noise — it is a decision they make per
body, six times larger than their own frame-to-frame variation. The model has been blind
to it: `extract_features` returns 48 pixel statistics and nothing else, so it cannot tell
a Canon R5 from a Sony A7M4 and must average them. That averaging is exactly the R5-vs-R6
split (1279 K) seen on the couple set.

WHY ONE-HOT AND NOT A 128-D EMBEDDING. The shipped model is a linear ridge
(`HeteroscedasticRidge`), not a network. For a linear model a dense learned embedding is
not merely overkill — it is meaningless: there is no hidden layer for it to interact with,
so any embedding collapses to a per-camera constant. A one-hot IS the embedding here, and
the weight it earns IS the learned per-camera offset. If the torch ConvNeXt backbone ever
becomes the default, THAT is when a dense embedding starts to pay.

THE REGISTRY IS BUILT FROM THE CATALOGS AT TRAIN TIME, not hand-maintained. A curated
table of 25 manufacturers would be a list of guesses about bodies this photographer may
never own, and would still miss the next one they buy. The bodies that matter are the ones
in their catalogs, and an unseen camera degrades to the generic behaviour that ships today
rather than to a wrong guess.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger("cullandedit.training.camera")

# LEGACY widths. These were fixed constants, and `from_models` truncated the sorted camera
# list to fit — so on a catalog with 31 bodies, 8 were silently dropped ALPHABETICALLY (not
# by rarity) and every frame from them encoded as all-zeros, getting no per-body correction
# at all. Registries are now sized to the data (see `width`); these remain only so a model
# trained under the old fixed layout keeps its exact dimensions and its weights stay valid.
LEGACY_CAMERA_SLOTS = 24
CAMERA_SLOTS = LEGACY_CAMERA_SLOTS        # back-compat alias for existing importers
UNKNOWN_SLOT = CAMERA_SLOTS - 1


@dataclass
class CameraMetadata:
    """What we know about the body that took a frame. Only fields we can actually READ
    and actually USE — a field the model never sees is a field that misleads whoever
    reads this next."""
    model: Optional[str] = None          # "Canon EOS R5"
    make: Optional[str] = None           # "Canon"
    lens: Optional[str] = None
    iso: Optional[float] = None
    focal: Optional[float] = None
    aperture: Optional[float] = None
    shutter: Optional[float] = None

    @property
    def key(self) -> str:
        """The identity the registry keys on. The MODEL, not the make: an R5 and an R6 are
        different sensors that this photographer measurably edits differently, while
        'Canon' tells us nothing about which."""
        return (self.model or "").strip().lower()


@dataclass
class CameraRegistry:
    """camera model -> slot index. Learned from the training catalogs and SAVED WITH THE
    MODEL, because a model's weights are meaningless without the mapping that produced
    them: slot 3 means whatever camera was slot 3 at train time."""
    slots: Dict[str, int] = field(default_factory=dict)
    # Width of the one-hot this registry produces. None = the legacy fixed width, so a
    # schema saved before registries were self-sizing still yields its original dimensions.
    n_slots: Optional[int] = None

    @property
    def width(self) -> int:
        """One column per known camera plus ONE trailing slot for a body never seen in
        training. Sized to the data: no camera is ever dropped to make it fit."""
        if self.n_slots is not None:
            return int(self.n_slots)
        if not self.slots:
            return LEGACY_CAMERA_SLOTS
        return max(LEGACY_CAMERA_SLOTS, max(self.slots.values()) + 2)

    @classmethod
    def from_models(cls, models) -> "CameraRegistry":
        """Assign slots deterministically (sorted), so the same catalogs always give the
        same registry — a registry that shuffles between runs would silently invalidate
        every weight. EVERY distinct model gets its own slot; the width grows to fit."""
        uniq = sorted({(m or "").strip().lower() for m in models if m and str(m).strip()})
        # +1 trailing slot for a body that appears only at inference time.
        return cls(slots={name: i for i, name in enumerate(uniq)}, n_slots=len(uniq) + 1)

    def index(self, camera_key: Optional[str]) -> int:
        if not camera_key:
            return UNKNOWN_SLOT
        return self.slots.get(camera_key.strip().lower(), UNKNOWN_SLOT)

    def to_dict(self) -> dict:
        return {"slots": self.slots, "n_slots": self.width}

    @classmethod
    def from_dict(cls, d) -> "CameraRegistry":
        d = d or {}
        n = d.get("n_slots")
        return cls(slots=dict(d.get("slots") or {}),
                   n_slots=int(n) if n is not None else None)


def camera_features(meta: Optional[CameraMetadata],
                    registry: Optional[CameraRegistry]) -> np.ndarray:
    """One-hot camera slot. All-zeros when the camera is unknown to the registry, which is
    deliberately NOT the same as the unknown slot: zeros mean "no camera opinion", so the
    prediction falls back to the shared behaviour instead of borrowing whatever the
    unknown slot happened to learn."""
    width = registry.width if registry is not None else LEGACY_CAMERA_SLOTS
    v = np.zeros(width, dtype=np.float32)
    if meta is None or registry is None or not registry.slots:
        return v
    key = meta.key
    if key and key in registry.slots:
        v[registry.slots[key]] = 1.0
    return v


def metadata_from_exif(rec: dict) -> CameraMetadata:
    """CameraMetadata from an exiftool record (ingest) or a catalog row."""
    rec = rec or {}
    model = rec.get("Model") or rec.get("camera") or rec.get("cameraModel")
    return CameraMetadata(
        model=str(model) if model else None,
        make=str(rec.get("Make")) if rec.get("Make") else None,
        lens=str(rec.get("LensModel")) if rec.get("LensModel") else None,
        iso=_f(rec.get("ISO")),
        focal=_f(rec.get("FocalLength")),
        aperture=_f(rec.get("Aperture")),
        shutter=_f(rec.get("ShutterSpeed")),
    )


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# --- lens ---------------------------------------------------------------------------
# Fewer slots than cameras: a photographer owns more lenses than bodies, but lens identity
# is a weaker signal than sensor identity (it changes rendering far less than a different
# colour matrix does). 16 covers the 28 lenses in the training catalogs' most-used tail
# with the rest sharing "unknown".
LEGACY_LENS_SLOTS = 16
LENS_SLOTS = LEGACY_LENS_SLOTS            # back-compat alias
LENS_UNKNOWN = LENS_SLOTS - 1


@dataclass
class LensRegistry:
    """Same contract as CameraRegistry — learned from the catalogs, saved with the model."""
    slots: Dict[str, int] = field(default_factory=dict)
    n_slots: Optional[int] = None

    @property
    def width(self) -> int:
        if self.n_slots is not None:
            return int(self.n_slots)
        if not self.slots:
            return LEGACY_LENS_SLOTS
        return max(LEGACY_LENS_SLOTS, max(self.slots.values()) + 2)

    # Junk the catalogs actually contain — placeholders, not lenses. A one-hot column for
    # "----" is a column of pure noise.
    JUNK = frozenset({"----", "-", "0.0 mm f/0.0", "0mm f/0", "unknown", "n/a"})

    @classmethod
    def from_models(cls, names, min_support: int = 1) -> "LensRegistry":
        """Every lens that clears `min_support` gets its own slot.

        Two different bugs live near this method, and only one of them is fixed by keeping
        everything. The ORIGINAL bug truncated a SORTED list, discarding the alphabetical
        tail regardless of how often those lenses were used — arbitrary, and it threw away
        heavily-used optics. Keeping all of them instead exposed the OTHER problem:
        MEASURED on kishor 1, 176 distinct lens strings over 19,995 frames, of which 29
        appear exactly ONCE and 62 appear four times or fewer. A one-hot column backed by
        one sample cannot generalise — it fits that sample's residual and calls it a lens
        effect.

        So `min_support` drops by RARITY, which is defensible, rather than by alphabet,
        which never was. Default 1 keeps every lens (previous behaviour); the right value
        is an empirical question — see tools/experiment_lens_support.py.

        Deliberately NOT merging similar names: 'fe 24-70mm f2.8 gm ii' and '24-70mm f2.8
        dg dn | art 019' are a Sony and a Sigma. Same focal length, different glass.
        """
        from collections import Counter
        counts = Counter((n or "").strip().lower() for n in names
                         if n and str(n).strip())
        for junk in cls.JUNK:
            counts.pop(junk, None)
        uniq = sorted(n for n, c in counts.items() if c >= max(1, int(min_support)))
        return cls(slots={n: i for i, n in enumerate(uniq)}, n_slots=len(uniq) + 1)

    def index(self, key: Optional[str]) -> int:
        if not key:
            return LENS_UNKNOWN
        return self.slots.get(key.strip().lower(), LENS_UNKNOWN)

    def to_dict(self) -> dict:
        return {"slots": self.slots, "n_slots": self.width}

    @classmethod
    def from_dict(cls, d) -> "LensRegistry":
        d = d or {}
        n = d.get("n_slots")
        return cls(slots=dict(d.get("slots") or {}),
                   n_slots=int(n) if n is not None else None)


def lens_features(meta: Optional[CameraMetadata],
                  registry: Optional["LensRegistry"]) -> np.ndarray:
    """One-hot lens. Zeros when unknown — same reasoning as the camera."""
    width = registry.width if registry is not None else LEGACY_LENS_SLOTS
    v = np.zeros(width, dtype=np.float32)
    if meta is None or registry is None or not registry.slots:
        return v
    key = (meta.lens or "").strip().lower()
    if key and key in registry.slots:
        v[registry.slots[key]] = 1.0
    return v


# --- shooting scalars ---------------------------------------------------------------
# ISO / shutter / aperture / focal, on scales a LINEAR model can use. Raw ISO spans
# 100..25600 — a linear weight on that is dominated by the tail, so every one of these is
# log-scaled (which is also how photographers think: stops, not counts) and then centred
# to roughly [-1, 1] so no single scalar swamps the 48 image features during
# standardisation. A missing value is 0.0 = "the middle", never a guess.
SCALAR_DIM = 4


def scalar_features(meta: Optional[CameraMetadata]) -> np.ndarray:
    v = np.zeros(SCALAR_DIM, dtype=np.float32)
    if meta is None:
        return v
    if meta.iso and meta.iso > 0:
        v[0] = float(np.clip((np.log2(meta.iso) - 8.6) / 3.5, -2, 2))      # ~ISO 400 centre
    if meta.aperture and meta.aperture > 0:
        # Lightroom's catalog stores APEX aperture (f/2.8 -> ~3.6), exiftool stores f-number.
        # Both are monotonic in the same direction, and the model standardises anyway; what
        # matters is that ONE source is used consistently — see CameraMetadata.aperture.
        v[1] = float(np.clip((float(meta.aperture) - 4.0) / 4.0, -2, 2))
    if meta.focal and meta.focal > 0:
        v[2] = float(np.clip((np.log2(meta.focal) - 5.3) / 2.0, -2, 2))    # ~40mm centre
    if meta.shutter is not None:
        v[3] = float(np.clip((float(meta.shutter) - 7.0) / 5.0, -2, 2))    # APEX-ish
    return v
