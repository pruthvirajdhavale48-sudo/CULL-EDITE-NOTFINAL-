"""Learn the photographer's CROP and STRAIGHTENING habits from their catalogs.

WHY THIS SHAPE, and not a regression head next to Temperature/Exposure. MEASURED on the
Tanisha & Rishabh catalog (2,986 photos with both a crop rect and an angle): a ridge on the
48 image features cannot predict crop geometry at all —

    target        model MAE   predicting the mean
    crop_angle       0.8972              0.9217      (2.7% better = nothing)
    crop_top         0.1816              0.1668      WORSE
    crop_left        0.0667              0.0515      WORSE
    crop_bottom      0.0231              0.0233      no difference
    crop_right       0.0315              0.0310      no difference

Which makes sense: those features are channel means, histograms and colour ratios. Crop and
rotation are GEOMETRY — where the horizon is, where the subject sits — and global colour
statistics contain none of it. A slider-style target would have been a control that trains
nothing, which is exactly what `admin_train.ASPECTS` warns about.

So what IS learnable is the photographer's PREFERENCES, and those are what the existing
geometric engines (`app/straighten/`, `app/crop/`) are parameterised by. The engines already
find the horizon and score compositions; what they cannot know is how far THIS photographer
is willing to rotate, how tight they are willing to crop, and how often they bother at all.
That is read straight off the catalog:

    straighten: how often, the smallest angle they bother with, the largest they ever use
    crop:       how often, and the tightest crop they ever accept

Defaults are only replaced where the catalog actually has evidence — a habit measured from
20 photos is not a habit, so `MIN_SAMPLES` gates the whole thing.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..config import DATA_DIR

log = logging.getLogger("cullandedit.crop_style")

STYLE_PATH = Path(DATA_DIR) / "crop_style.json"

# Below this many photos WITH crop data, a "habit" is noise. The engines keep their
# defaults rather than adopt a preference measured from a handful of frames.
MIN_SAMPLES = 100

_RE_ANGLE = re.compile(r"CropAngle\s*=\s*(-?\d+(?:\.\d+)?)")
_RE_SIDE = {k: re.compile(rf"Crop{k}\s*=\s*(-?\d+(?:\.\d+)?)")
            for k in ("Top", "Left", "Bottom", "Right")}


@dataclass
class CropStyle:
    """What the catalogs say about how this photographer crops and straightens."""
    n_photos: int = 0
    n_with_crop: int = 0

    # --- straightening ---
    straighten_rate: float = 0.0      # share of photos given a non-zero angle
    min_rotation: Optional[float] = None   # smallest angle they bother with (p05 of |angle|)
    max_rotation: Optional[float] = None   # largest they ever use (p99, not the max: one
                                           # 45-degree outlier must not widen the limit)
    median_abs_angle: Optional[float] = None

    # --- cropping ---
    crop_rate: float = 0.0            # share of photos actually cropped
    median_keep: Optional[float] = None    # median fraction of frame AREA kept
    zoom_min: Optional[float] = None       # tightest crop as a LINEAR fraction

    catalogs: List[str] = field(default_factory=list)
    # WHICH halves have actually been learned. Cropping and straightening are trained
    # separately, so a style can legitimately carry one and not the other — and training
    # one must never blank the other (same contract as the slider aspects: "unticked
    # aspects keep what they have").
    has_straighten: bool = False
    has_crop: bool = False

    @property
    def usable(self) -> bool:
        return (self.has_straighten or self.has_crop) and self.n_with_crop >= MIN_SAMPLES

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d) -> "CropStyle":
        d = dict(d or {})
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def _read_catalog_crops(lrcat_path: str):
    """(angles, keep_areas) from a catalog's develop text.

    Lightroom's develop blob is SPARSE: a crop side is written only when it departs
    from the full frame. So a photo cropped on one axis names only the sides that
    moved — measured, a real Collective frame reads `CropBottom = 0.921875,
    CropTop = 0.078125` and names neither Left nor Right.

    Two consequences, both of which this function used to get wrong:

      * an absent side means IDENTITY (0 for top/left, 1 for bottom/right), not
        "no data". Requiring all four sides discarded every single-axis crop —
        measured, 1,187 of 4,328 real crops, 27%, and non-randomly: exactly the
        pure aspect-ratio changes.
      * a photo naming NO crop side at all is genuinely uncropped and still
        contributes nothing, so the denominator stays "photos with crop data".

    (The docstring here used to claim "0 of 400 develop texts in the kishor catalogs
    contain any Crop key". That is false for the training catalogs: 4,328 of 8,253
    blobs carry a crop rect. The claim is what motivated the all-four-sides test.)
    """
    angles: List[float] = []
    keeps: List[float] = []
    total = 0
    try:
        con = sqlite3.connect(f"file:{Path(lrcat_path).as_posix()}?mode=ro&immutable=1",
                              uri=True)
    except sqlite3.Error as e:
        log.warning("cannot open catalog %s (%s)", lrcat_path, e)
        return angles, keeps, total
    try:
        for (text,) in con.execute(
                "SELECT text FROM Adobe_imageDevelopSettings WHERE text IS NOT NULL"):
            total += 1
            if not text:
                continue
            m = _RE_ANGLE.search(text)
            if m:
                angles.append(float(m.group(1)))
            sides = {k: r.search(text) for k, r in _RE_SIDE.items()}
            # `is not None`, never truthiness. These happen to be match objects today,
            # but the moment someone stores the parsed float here instead, `all()` would
            # read an explicit `CropTop = 0` as absent and silently drop the frame.
            if any(m is not None for m in sides.values()):
                t, l, b, r = (float(sides[k].group(1)) if sides[k] is not None else ident
                              for k, ident in (("Top", 0.0), ("Left", 0.0),
                                               ("Bottom", 1.0), ("Right", 1.0)))
                area = max(0.0, (b - t)) * max(0.0, (r - l))
                if 0.0 < area <= 1.0:
                    keeps.append(area)
    except sqlite3.Error as e:
        log.warning("crop read failed for %s (%s)", lrcat_path, e)
    finally:
        con.close()
    return angles, keeps, total


def learn_from_catalogs(catalog_paths: List[str],
                        parts: Optional[set] = None,
                        previous: Optional["CropStyle"] = None) -> CropStyle:
    """Measure the habit for the requested `parts` ("straighten" and/or "crop").

    `previous` carries forward whatever was learned before for the parts NOT being
    trained now, so training Straightening alone cannot silently blank a Cropping habit
    the photographer taught the model last week.

    Returns an unusable (defaults-preserving) style when the catalogs carry too little
    crop data to conclude anything."""
    parts = parts or {"straighten", "crop"}
    all_ang: List[float] = []
    all_keep: List[float] = []
    total = 0
    for p in catalog_paths:
        a, k, n = _read_catalog_crops(p)
        all_ang.extend(a)
        all_keep.extend(k)
        total += n

    style = CropStyle(n_photos=total, catalogs=[Path(p).name for p in catalog_paths])
    style.n_with_crop = max(len(all_ang), len(all_keep))
    # Gate on the SAMPLE COUNT, not on `usable` — `usable` also requires has_straighten /
    # has_crop, and those are only set further down, so checking it here would always
    # short-circuit and nothing would ever be learned.
    if style.n_with_crop < MIN_SAMPLES:
        log.info("crop style: only %d photos with crop data (need %d) — keeping defaults",
                 style.n_with_crop, MIN_SAMPLES)
        return style

    if all_ang and "straighten" in parts:
        ang = np.abs(np.asarray(all_ang, dtype=float))
        real = ang[ang > 0.01]
        style.straighten_rate = float(real.size / max(1, ang.size))
        if real.size >= MIN_SAMPLES:
            style.median_abs_angle = float(np.median(real))
            # p05 = the smallest rotation they still bother to make. Anything below that
            # they leave alone, so the engine should too.
            style.min_rotation = float(np.percentile(real, 5))
            # p99 rather than max: one wild outlier must not licence a 45-degree rotation.
            style.max_rotation = float(np.percentile(real, 99))
            style.has_straighten = True

    if all_keep and "crop" in parts:
        keep = np.asarray(all_keep, dtype=float)
        cropped = keep[keep < 0.99]
        style.crop_rate = float(cropped.size / max(1, keep.size))
        if cropped.size >= MIN_SAMPLES:
            style.median_keep = float(np.median(cropped))
            # AREA -> LINEAR, because the crop engine's zoom is a linear fraction of the
            # frame's limiting dimension. p02 is the tightest crop they genuinely accept.
            style.zoom_min = float(np.sqrt(max(1e-6, np.percentile(cropped, 2))))
            style.has_crop = True

    # Carry forward the half we did not train.
    prev = previous if previous is not None else load()
    if prev is not None:
        if not style.has_straighten and prev.has_straighten:
            style.min_rotation, style.max_rotation = prev.min_rotation, prev.max_rotation
            style.median_abs_angle, style.straighten_rate = prev.median_abs_angle, prev.straighten_rate
            style.has_straighten = True
        if not style.has_crop and prev.has_crop:
            style.zoom_min, style.median_keep = prev.zoom_min, prev.median_keep
            style.crop_rate, style.has_crop = prev.crop_rate, True
        style.n_with_crop = max(style.n_with_crop, prev.n_with_crop)
    return style


def save(style: CropStyle, path=STYLE_PATH) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(style.to_dict(), indent=2))


def load(path=STYLE_PATH) -> Optional[CropStyle]:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        s = CropStyle.from_dict(json.loads(p.read_text()))
    except (OSError, ValueError, TypeError) as e:
        log.warning("crop style unreadable (%s); using defaults", e)
        return None
    return s if s.usable else None


def apply_to_settings(straighten_settings=None, crop_settings=None,
                      style: Optional[CropStyle] = None,
                      skip: Optional[set] = None) -> Dict[str, object]:
    """Push a learned style onto the engines' settings objects, in place.

    Only fields the catalog gave evidence for are touched, and each is clamped to a sane
    band — a learned value is a preference, not a licence to set a nonsense limit. Returns
    what was actually changed, so training can report it instead of claiming silently.

    `skip` names fields the CALLER set explicitly (e.g. from the Edit panel). Those always
    win: a learned habit is a better DEFAULT than the built-in one, never an override of a
    choice the photographer just made in the UI.
    """
    style = style or load()
    applied: Dict[str, object] = {}
    skip = skip or set()
    if style is None or not style.usable:
        return applied

    if straighten_settings is not None and style.has_straighten:
        if style.min_rotation is not None and "min_rotation" not in skip:
            v = float(np.clip(style.min_rotation, 0.1, 2.0))
            straighten_settings.min_rotation = v
            applied["min_rotation"] = v
        if style.max_rotation is not None and "max_rotation" not in skip:
            # Never BELOW the measured p99 (they'd be under-corrected) and never above the
            # engine's own hard limit.
            v = float(np.clip(style.max_rotation, 1.0, 15.0))
            straighten_settings.max_rotation = v
            applied["max_rotation"] = v

    if (crop_settings is not None and style.has_crop
            and style.zoom_min is not None and "zoom_min" not in skip):
        # Do not let a learned value crop TIGHTER than the engine's default floor; a
        # photographer who once cropped hard should not licence it everywhere.
        v = float(np.clip(style.zoom_min, 0.50, 0.98))
        crop_settings.zoom_min = v
        applied["zoom_min"] = v
    return applied
