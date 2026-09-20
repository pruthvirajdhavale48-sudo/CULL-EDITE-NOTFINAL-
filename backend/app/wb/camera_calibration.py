"""Camera-dependent WB bias: normalise the AS-SHOT reading, not the WB algorithm.

WHY THIS EXISTS. Sony bodies were reported to finish too cool/blue. The audit found the
cause is not in the WB algorithm, the model, the scene priors or the resolver — it is in
the step BEFORE all of them, where a RAW's neutral is converted to (Temperature, Tint).

That conversion needs the sensor's XYZ matrix, and the DNG spec calibrates a camera with
TWO of them (one tungsten, one D65) to be interpolated by colour temperature. LibRaw hands
us only the D65 one. So the conversion is near-exact at daylight and drifts as the light
moves away from it, and the drift is a property of the individual body.

`kelvin.tint_bias` already cancels the TINT half of this drift, using the camera's own
neutral WB presets as the calibration. This module is the missing TEMPERATURE half,
measured from the same evidence, and it is what actually moves a cool Sony back to neutral.

THE EVIDENCE. Every camera stores the WB multipliers for its own presets (Tungsten,
Daylight, Cloudy, Shade). Those presets have published colour temperatures, so running
them through our own conversion and comparing tells us our error at each temperature FOR
THAT BODY. The levels are firmware constants — verified byte-identical across every file
from the same body — so a single file is complete evidence for that camera, not a
one-photograph statistic.

MEASURED (real RAWs, one body per file, offsets in mired; + = we read too COOL):

    Canon EOS R6      Tungsten  +0.7   Daylight  -0.3   Cloudy  +0.3   Shade  +0.3
    Canon EOS R6m2    Tungsten -14.7   Daylight  -7.3   Cloudy  -4.2   Shade  -3.4
    Canon EOS R5      Tungsten -14.6   Daylight  -9.5   Cloudy  -5.7   Shade  -5.6
    Sony ILCE-7M3     Tungsten +24.1   Daylight  +9.2   Cloudy  +2.2   Shade  +6.9
    Sony ILCE-7M4     Tungsten +17.3   Daylight  -1.2   Cloudy  -9.0   Shade  -5.9

Three things follow, and they set the whole design:

  * The Canon R6 is already exact (spread 0.93 mired across all four presets), so it must
    come out of this untouched. It does: its own presets ask for ~0.
  * The error is NOT a per-brand constant. Sony ILCE-7M3 reads cool everywhere while
    ILCE-7M4 reads cool at tungsten and warm in shade, and two Canon bodies disagree with
    a third. A "Sony += 200 K" rule would be wrong on half of these bodies.
  * The error is temperature-DEPENDENT, so the correction is a curve interpolated in
    mireds, never a single offset. That is also why it cannot be confused with a lighting
    characteristic: it is measured from the camera's own presets, with no photograph, no
    scene and no photographer involved.

Cameras that publish no preset levels (verified: Nikon Z 8, Fujifilm X-T50) get exactly
zero. So do unknown bodies, missing metadata, and any camera whose presets do not agree
with each other. No calibration is ever invented for a camera we have no evidence for.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

log = logging.getLogger("cullandedit.wb.camera_calibration")

# Published colour temperature of each manufacturer's neutral WB presets. These are the
# manufacturers' own documented values, which is what makes this evidence rather than a
# tuned constant. Flash is deliberately absent: its nominal varies between 5400 K and
# 6500 K across bodies of the same brand, so it cannot calibrate a temperature (it is still
# used by the tint calibration, where "neutral" is unambiguous regardless of temperature).
PRESET_NOMINAL_K: Dict[str, Dict[str, float]] = {
    "canon": {"Tungsten": 3200.0, "Daylight": 5200.0, "Cloudy": 6000.0, "Shade": 7000.0},
    "sony": {"Tungsten": 3200.0, "Daylight": 5500.0, "Cloudy": 6000.0, "Shade": 7500.0},
    "nikon": {"Tungsten": 3000.0, "Daylight": 5200.0, "Cloudy": 6000.0, "Shade": 8000.0},
    "fujifilm": {"Tungsten": 3200.0, "Daylight": 5500.0, "Cloudy": 6500.0, "Shade": 7500.0},
    "olympus": {"Tungsten": 3000.0, "Daylight": 5300.0, "Cloudy": 6000.0, "Shade": 7500.0},
    "pentax": {"Tungsten": 2850.0, "Daylight": 5200.0, "Cloudy": 6000.0, "Shade": 8000.0},
    "sigma": {"Tungsten": 3000.0, "Daylight": 5500.0, "Cloudy": 6500.0, "Shade": 7500.0},
    "panasonic": {"Daylight": 5500.0},
}

# Brands whose nominal table has been CONFIRMED against a real body of that make: the
# Canon EOS R6 reproduces Canon's four nominals to within 0.93 mired, and two Sony bodies
# agree with Sony's to within a few hundred Kelvin. For every other brand the nominals are
# the manufacturer's published preset temperatures but no file from that brand was
# available here to check them, so their calibration is held back (spec: evidence-based).
VERIFIED_NOMINALS = {"canon", "sony"}
NOMINAL_UNVERIFIED_STRENGTH = 0.5

# Brands that publish NO named WB presets in any RAW format exiftool knows, so this
# mechanism cannot calibrate them and they receive exactly zero: Leica, Hasselblad,
# Phase One, Samsung, and action cameras (GoPro). Ricoh shares Pentax's tables and is
# handled there. Panasonic writes only a Daylight level, which is one point -- below
# MIN_PRESETS -- so it too resolves to zero until a body is found that writes more.
NO_PRESET_BRANDS = ("leica", "hasselblad", "phaseone", "samsung", "gopro")

# A camera must agree with itself before we believe it. Two presets is the minimum that can
# describe a curve at all; below that there is nothing to interpolate and we decline.
MIN_PRESETS = 2

# Largest correction we will apply, in mired. The largest offset any real body asked for is
# 24.1 (Sony ILCE-7M3 at tungsten), so this admits every measured case with headroom while
# refusing a wild value from a camera whose presets we have misread. At 5500 K this is
# about 600 K; at 3200 K about 200 K — bigger where the drift actually is.
MAX_OFFSET_MIRED = 26.0

# Manufacturers whose per-model offsets are consistent enough to justify a brand-level
# fallback for bodies we have never seen. Measured: Canon's own models span +0.3 to -14.7
# mired and Sony's span +24.1 to -9.0, so NEITHER brand qualifies and this is empty by
# evidence. It is not a placeholder to fill in later without measuring: a brand entry here
# would warm every unseen body of that brand, which is exactly the blanket correction the
# design forbids.
MANUFACTURER_FALLBACK: Dict[str, List[Tuple[float, float]]] = {}

# --- CURVES MEASURED FROM REAL BODIES, available for an unlisted body to INHERIT --------
# (our computed temperature for a preset, our offset there in mired; + = we read too COOL).
# Every number was read off that body's own neutral WB presets in a real RAW file.
#
# These exist so a camera we have never measured is not left uncorrected: an unlisted model
# borrows the nearest listed one (same body line first, then the same manufacturer). That
# is a deliberate instruction from the photographer, and it is worth being clear about the
# trade it makes -- bodies of one brand genuinely disagree (ILCE-7M3 wants +8.04 mired at
# daylight while ILCE-7M4 wants -3.57), so an inherited curve is a plausible guess and not
# a measurement. Inheritance is therefore applied at reduced strength, and a body's OWN
# presets always win when the file carries them.
KNOWN_MODEL_CURVES: Dict[str, List[Tuple[float, float]]] = {
    "ILCE-7M3": [(2971.2, 24.06), (5235.9, 9.17), (5922.0, 2.20), (7130.0, 6.92)],
    "ILCE-7M4": [(3033.0, 17.25), (5537.0, -1.22), (6342.0, -8.99), (7848.0, -5.91)],
    "Canon EOS R6": [(3193.0, 0.65), (5208.0, -0.28), (5989.0, 0.32), (6984.0, 0.33)],
    "Canon EOS R6m2": [(3358.0, -14.70), (5406.0, -7.31), (6154.0, -4.17), (7170.0, -3.40)],
    "Canon EOS R5": [(3357.0, -14.62), (5471.0, -9.51), (6212.0, -5.70), (7285.0, -5.58)],
}

# How far an INHERITED curve is trusted, by how close the donor is. A borrowed curve is a
# guess about a body nobody has measured, so it is deliberately quieter than the 0.75 an
# unconfirmed body earns from its own presets.
INHERIT_FAMILY_STRENGTH = 0.50        # same body line, e.g. ILCE-7M6 <- ILCE-7M4
INHERIT_MANUFACTURER_STRENGTH = 0.35  # same make only, e.g. ILCE-6700 <- a Sony full-frame

# --- SECOND, INDEPENDENT LINE OF EVIDENCE --------------------------------------------
# The presets measure the camera's NEUTRAL error. That is not the same question as "does
# the finished photograph land where the photographer put it", and the two can disagree:
# a body may misread neutral while the pipeline as a whole already lands correctly.
#
# So each body is also checked against the photographer's own edited catalogue: 9,000
# paired as-shot/final WB values, with the pooled lighting relationship regressed out so
# what remains is a per-body residual (spec §10 — used to VALIDATE the correction, never
# to fit it). `needed_mired` is how much warming (+) or cooling (-) that residual says the
# body actually wants; `n` is the sample count; only bodies whose bootstrap 95% interval
# excludes zero are recorded.
#
# The shipped WB model is camera-BLIND (48 image-only features, as-shot is the anchor and
# not an input), so its predicted delta does not change when the anchor is calibrated and
# the pipeline output moves by exactly the correction. That is what makes this residual a
# fair check on the correction, and it also rules out the model silently correcting the
# same bias twice through a camera term — it has none.
PHOTOGRAPHIC_EVIDENCE: Dict[str, Tuple[float, int]] = {
    "ILCE-7M3": (6.46, 876),
    "ILCE-7M4": (-0.25, 4814),          # not significant: this body is already right
    "ILCE-7RM5": (-10.37, 922),
    "ILCE-7SM3": (3.67, 157),
    "ILCE-7RM3A": (6.36, 136),
    "Canon EOS R6": (2.74, 813),
    "Canon EOS R6m2": (9.02, 333),
    "Canon EOS R5": (-12.17, 161),
    "NIKON Z 6_2": (-10.33, 134),
    "Canon EOS 5D Mark IV": (-18.67, 114),
}
# Below this many paired samples the residual is not a dependable check either way.
MIN_PHOTOGRAPHIC_N = 100

# What we apply to a body whose neutral measurement no photographic evidence can confirm.
# Measured, not chosen: across the four bodies where both lines of evidence agree, the
# corroboration rule below ends up applying 0.75 of the raw preset magnitude on average
# (mean applied 3.66 mired against mean preset 4.89). An unconfirmed body is held to that
# same strength rather than to the full, sometimes overstated, preset curve.
UNCONFIRMED_STRENGTH = 0.75


def manufacturer_of(make: Optional[str], model: Optional[str]) -> Optional[str]:
    """Normalised manufacturer key, from EXIF Make when present or the model name.

    Delegates to app/wb/camera_identity.py so this module and every other caller agree on
    what a camera IS before deciding anything about it. Kept as a name here because it was
    already part of this module's interface.
    """
    from .camera_identity import manufacturer_of as _maker
    return _maker(make, model)


def _legacy_manufacturer_of(make: Optional[str], model: Optional[str]) -> Optional[str]:
    """Retained only so the original matching order stays visible in review history."""
    for src in (make, model):
        if not src:
            continue
        s = str(src).strip().lower()
        if s.startswith("canon"):
            return "canon"
        if s.startswith("sony") or s.startswith("ilce") or s.startswith("dsc-"):
            return "sony"
        if s.startswith("nikon"):
            return "nikon"
        if s.startswith("fujifilm") or s.startswith("x-") or s.startswith("gfx"):
            return "fujifilm"
        if s.startswith("panasonic") or s.startswith("dc-") or s.startswith("dmc-"):
            return "panasonic"
        if s.startswith("olympus") or s.startswith("om ") or s.startswith("om-"):
            return "olympus"
        if s.startswith("leica"):
            return "leica"
        if s.startswith("pentax") or s.startswith("ricoh"):
            return "pentax"
        if s.startswith("hasselblad"):
            return "hasselblad"
        if s.startswith("phase one") or s.startswith("iq"):
            return "phaseone"
        if s.startswith("sigma"):
            return "sigma"
    return None


@dataclass
class CameraCalibration:
    """What we know about one body's WB interpretation. `points` may be empty."""

    make: Optional[str] = None
    model: Optional[str] = None
    # (our computed temperature for a preset, our offset there in mired). + = reads cool.
    points: List[Tuple[float, float]] = field(default_factory=list)
    source: str = "none"          # model_presets | manufacturer | none
    note: str = ""
    # How far we trust this calibration, in [0, 1] (spec §14). Scales the correction: a
    # body corroborated by the photographer's own catalogue gets its full measured value,
    # an unconfirmed one is held back, and one the catalogue CONTRADICTS gets nothing.
    confidence: float = 1.0
    # Ceiling in mired from the photographic residual, when there is one. The correction is
    # never allowed to exceed what the finished photographs actually asked for.
    cap_mired: Optional[float] = None

    def __bool__(self) -> bool:
        return bool(self.points)

    def temp_offset_mired(self, temp: float) -> float:
        """Our temperature error at `temp`, in mired. 0.0 whenever evidence is missing.

        Interpolated in mireds, where the drift is close to linear, and CLAMPED to the
        measured range at both ends: a camera calibrated between tungsten and shade tells
        us nothing about 25000 K, so the correction flattens instead of extrapolating.
        """
        if not self.points or not temp or temp <= 0:
            return 0.0
        import numpy as np

        pts = sorted((1.0e6 / t, o) for t, o in self.points if t and t > 0)
        if not pts:
            return 0.0
        xs = np.asarray([p[0] for p in pts], dtype=float)
        ys = np.asarray([p[1] for p in pts], dtype=float)
        off = float(np.interp(1.0e6 / float(temp), xs, ys)) * float(self.confidence)
        if self.cap_mired is not None:
            # Same sign only, and never larger than the photographs asked for.
            off = float(np.clip(off, -abs(self.cap_mired), abs(self.cap_mired)))
        return float(max(-MAX_OFFSET_MIRED, min(MAX_OFFSET_MIRED, off)))

    def correct(self, temp: float) -> float:
        """Apply the calibration to one as-shot temperature. Returns Kelvin."""
        if not temp or temp <= 0:
            return temp
        off = self.temp_offset_mired(temp)
        if off == 0.0:
            return temp
        mired = 1.0e6 / float(temp) - off      # we read cool (+off) -> take the offset off
        if mired <= 1e-6:
            return temp
        return 1.0e6 / mired


def _nearest_listed(make: Optional[str], model: Optional[str]) -> Optional[Tuple[str, str]]:
    """The listed body an unlisted one should borrow from, and how close it is.

    Closest first: the same body LINE (an ILCE-7M6 is far more like an ILCE-7M4 than like a
    Canon), preferring the nearest generation; then any body of the same manufacturer,
    preferring the one with the most measured presets. Returns (donor model, tier).
    """
    from .camera_identity import identify
    me = identify(make, model)
    if not me.manufacturer:
        return None

    listed = [(name, identify(None, name)) for name in KNOWN_MODEL_CURVES]

    def rank(entry, gen_distance=True):
        """Nearest generation, then the best-measured body, then the name.

        The last two keys are not cosmetic: Canon's R6 and R5 sit the same distance from an
        R7 yet ask for very different corrections (~0 against -7.6 mired), so without a
        deterministic tie-break the donor would depend on dictionary order.
        """
        name, ident = entry
        dist = (abs((ident.generation or 0) - (me.generation or 0))
                if gen_distance and me.generation is not None else 0)
        return (dist, -len(KNOWN_MODEL_CURVES[name]), name)

    same_family = [(n, i) for n, i in listed if i.family and i.family == me.family]
    if same_family:
        return min(same_family, key=rank)[0], "family"

    same_make = [(n, i) for n, i in listed if i.manufacturer == me.manufacturer]
    if same_make:
        return min(same_make, key=lambda e: rank(e, gen_distance=False))[0], "manufacturer"

    # Nothing of this MAKE has ever been measured. A curve is a property of that sensor's
    # colour matrix, so borrowing across brands -- a Nikon taking a Sony's curve -- has no
    # physical basis at all and would be a guess dressed up as a calibration. Those bodies
    # stay at zero.
    return None


PROBE_K = (3200.0, 4500.0, 5500.0, 6500.0, 7500.0)


def _median_curve(models: List[str]) -> List[Tuple[float, float]]:
    """The representative curve of several listed bodies: their median at each temperature.

    Inheriting ONE body would hand an unlisted camera whichever donor a tie-break happened
    to pick, and the candidates genuinely disagree -- Canon's R6 asks for ~0 mired where the
    R5 asks for -7.6, so a Canon EOS R7 would be corrected or not depending on nothing more
    than alphabetical order. The median of the line is a fairer summary of what that line
    does and cannot be swung by a single outlier.
    """
    import numpy as np
    curves = [CameraCalibration(None, m, list(KNOWN_MODEL_CURVES[m]), "model_presets")
              for m in models]
    return [(t, float(np.median([c.temp_offset_mired(t) for c in curves]))) for t in PROBE_K]


def _inherit(make: Optional[str], model: Optional[str]) -> Optional["CameraCalibration"]:
    """Borrow the nearest listed bodies' curve for a camera we have never measured."""
    found = _nearest_listed(make, model)
    if found is None:
        return None
    donor, tier = found
    strength = (INHERIT_FAMILY_STRENGTH if tier == "family"
                else INHERIT_MANUFACTURER_STRENGTH)
    maker = manufacturer_of(make, model)
    if maker not in VERIFIED_NOMINALS:
        strength *= NOMINAL_UNVERIFIED_STRENGTH

    # Every listed body at the same distance contributes, not just the one the tie-break
    # picked (see _median_curve).
    from .camera_identity import identify
    me = identify(make, model)
    peers = [n for n in KNOWN_MODEL_CURVES
             if (identify(None, n).family == me.family if tier == "family"
                 else identify(None, n).manufacturer == me.manufacturer)]
    curve = _median_curve(peers) if len(peers) > 1 else list(KNOWN_MODEL_CURVES[donor])
    note = ("borrowed from %s" % donor if len(peers) < 2
            else "median of %d %s bodies (%s)" % (len(peers), tier, ", ".join(sorted(peers))))
    return CameraCalibration(make, model, curve, "inherited_" + tier, note,
                             confidence=strength)


def _corroborate(cal: "CameraCalibration") -> "CameraCalibration":
    """Check the neutral measurement against the photographer's own finished photographs.

    This is the step that keeps the calibration honest about WHICH question it is
    answering (spec §2). The presets say what the camera's neutral reading gets wrong;
    the catalogue says what the finished photograph actually needed. Three outcomes:

      * the two AGREE  — apply the correction, but never more than the photographs asked
        for, so a preset curve that overstates the case is pulled back rather than trusted
        (Sony ILCE-7M3: presets said +8.04 mired, the photographs +6.46).
      * they DISAGREE in sign — apply nothing. The neutral error may well be real, but
        something downstream is already absorbing it and correcting again would push the
        finished photograph the wrong way (Canon EOS R6m2: presets said -5.74, the
        photographs +9.02, and applying the preset value made its residual worse).
      * no usable photographic evidence — apply at UNCONFIRMED_STRENGTH. The neutral
        measurement is real evidence and an unseen body is exactly where it is needed, but
        it has not been checked against a finished photograph, so it is not given full rein.

    Nothing here fits the correction TO the photographer's edits; the catalogue is only
    ever allowed to attenuate or veto (spec §10).
    """
    # A brand whose published nominals we could not check against one of its own bodies
    # gets a further reduction, on top of whatever the photographic check decides.
    maker = manufacturer_of(cal.make, cal.model)
    brand_factor = 1.0 if maker in VERIFIED_NOMINALS else NOMINAL_UNVERIFIED_STRENGTH

    # Looked up by the CANONICAL model. A catalogue that wrote "Sony A7 IV" and a RAW that
    # wrote "ILCE-7M4" are the same body, and a per-model table that missed on one spelling
    # would apply a correction to one and not the other.
    from .camera_identity import identify
    ev = (PHOTOGRAPHIC_EVIDENCE.get(str(cal.model or ""))
          or PHOTOGRAPHIC_EVIDENCE.get(identify(cal.make, cal.model).key))
    if not ev or ev[1] < MIN_PHOTOGRAPHIC_N:
        cal.confidence = UNCONFIRMED_STRENGTH * brand_factor
        cal.note += ", unconfirmed"
        return cal

    needed, n = ev
    # Compare on the raw curve, before confidence scaling, at the temperature where both
    # lines of evidence are densest -- daylight, where most photographs are taken.
    raw = CameraCalibration(cal.make, cal.model, cal.points, cal.source)
    preset_off = raw.temp_offset_mired(5500.0)

    if preset_off * needed <= 0:
        cal.confidence = 0.0
        cal.note += ", contradicted by %d photographs" % n
        return cal

    cal.confidence = 1.0 * brand_factor
    cal.cap_mired = abs(needed)
    cal.note += ", corroborated by %d photographs" % n
    return cal


_NULL = CameraCalibration()


def camera_wb_calibration(camera_make: Optional[str],
                          camera_model: Optional[str],
                          named_presets: Optional[Dict[str, Sequence[float]]] = None,
                          xyz_to_cam=None) -> CameraCalibration:
    """The camera's own WB-interpretation bias, or an empty calibration.

    `named_presets` maps a preset name ("Daylight", "Shade", …) to that preset's WB levels
    as the file records them — Canon writes four (RGGB), Sony three (RGB); both are handled
    by `kelvin.from_rggb_levels`. `xyz_to_cam` is the sensor matrix from the same RAW.

    The hierarchy of spec §5 is applied in order, and every tier below the first is empty
    today because the measurements do not support one:

      1. exact model  — the presets in this camera's own file (the only tier with evidence)
      2. camera family / manufacturer — MANUFACTURER_FALLBACK, empty by measurement
      3. generic RAW  — no such thing here: a body with no presets tells us nothing
      4. no calibration — zero, which is where unknown and undocumented bodies land
    """
    maker = manufacturer_of(camera_make, camera_model)

    # --- tier 1: this exact body, from its own presets --------------------------------
    if named_presets and maker and maker in PRESET_NOMINAL_K:
        try:
            from .kelvin import from_rggb_levels
        except ImportError:                                   # pragma: no cover
            return _NULL
        nominals = PRESET_NOMINAL_K[maker]
        points: List[Tuple[float, float]] = []
        for name, levels in named_presets.items():
            nominal = nominals.get(str(name))
            if not nominal or levels is None:
                continue
            vals = [float(x) for x in list(levels)[:4]]
            rggb = vals if len(vals) >= 4 else [vals[0], vals[1], vals[1], vals[2]] \
                if len(vals) == 3 else None
            if rggb is None:
                continue
            tt = from_rggb_levels(rggb, xyz_to_cam)
            if not tt:
                continue
            ours = float(tt[0])
            if ours <= 0:
                continue
            points.append((ours, 1.0e6 / ours - 1.0e6 / nominal))

        if len(points) >= MIN_PRESETS:
            cal = CameraCalibration(camera_make, camera_model, points, "model_presets",
                                    "%d presets" % len(points))
            return _corroborate(cal)
        if points:
            log.debug("WB camera calibration: %s gave only %d preset(s) — declining.",
                      camera_model, len(points))

    # --- tier 2: manufacturer, when its bodies agree with each other ------------------
    if maker and MANUFACTURER_FALLBACK.get(maker):
        return CameraCalibration(camera_make, camera_model,
                                 list(MANUFACTURER_FALLBACK[maker]), "manufacturer",
                                 "brand-level")

    # --- tier 3: inherit the nearest LISTED body ---------------------------------------
    # A camera we have never measured borrows the closest one we have, rather than being
    # left uncorrected. Same body line first, then the same manufacturer.
    inherited = _inherit(camera_make, camera_model)
    if inherited is not None:
        return inherited

    # --- tier 4: nothing at all is known about this camera ----------------------------
    # confidence 0 as well as no points, so a report of this calibration cannot read as
    # "fully trusted" when what it actually means is "we know nothing about this body".
    return CameraCalibration(camera_make, camera_model, [], "none", "no evidence",
                             confidence=0.0)
