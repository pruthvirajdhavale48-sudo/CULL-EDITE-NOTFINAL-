# app/training/corpus.py
"""Judging whether a catalog can actually TEACH anything, before it is trained on.

THE FAILURE THIS PREVENTS, measured on this machine. Every style model shipped so far was
trained on catalogs whose develop settings came from an Aftershoot profile and were then
synchronised across the shoot. In `kishor test 1/2/3` — 62,000 photos, the bulk of the
145,333-sample model — `whites` takes exactly ONE value (-38.0, std 0.00) and `blacks`
exactly one (70.0). A ridge shown a constant learns a constant, so the model came out with
zero weights for highlights, shadows, whites and saturation, and the app quietly fell back
to histogram auto-tone for all of them.

Nothing in the admin UI showed that. The catalogs looked like 145k photos of training
data; they were 145k photos of one preset.

TWO INDEPENDENT SIGNALS, because either alone can be fooled:

  per-slider spread   a slider the photographer never moved cannot teach that slider,
                      whatever the history says. This is the decisive test, and it is why
                      no hand-maintained exclusion list is needed — preset catalogs
                      disqualify themselves.
  history composition Aftershoot / Synchronize / Paste steps say the values were APPLIED
                      in bulk rather than chosen per photo. Advisory: a photographer who
                      starts from a profile and then hand-corrects is still teaching, so a
                      high share here is a warning, not a rejection.

Both are reported per slider, so an admin can see that a catalog is good for white balance
and useless for whites — which is the common case.
"""
from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger("cullandedit.corpus")

# The sliders an admin actually trains, in UI order.
WB_TARGETS = ["temp_delta", "tint_delta"]
BASIC_TARGETS = ["exposure", "contrast", "highlights", "shadows", "whites", "blacks"]
ALL_TARGETS = WB_TARGETS + BASIC_TARGETS

# A slider needs this much per-photo movement to be worth learning. Calibrated against
# the two extremes on this machine: Aftershoot catalogs sit at std 0.0-2.0 on whites and
# blacks, genuinely hand-edited weddings at 5-22.
MIN_STD = {t: 5.0 for t in BASIC_TARGETS}
MIN_STD["exposure"] = 0.35        # exposure is in EV; 0.35 EV of spread is real work
MIN_STD["contrast"] = 3.0         # contrast is near-constant even for hand editors
MIN_STD["temp_delta"] = 150.0     # Kelvin
MIN_STD["tint_delta"] = 3.0

# Below this many edited photos a catalog cannot support leave-one-wedding-out.
MIN_EDITED = 300


@dataclass
class SliderQuality:
    target: str
    n: int = 0
    std: float = 0.0
    distinct: int = 0
    mean: float = 0.0
    median: float = 0.0
    usable: bool = False
    reason: str = ""

    def to_dict(self) -> dict:
        return {"target": self.target, "n": self.n, "std": round(self.std, 3),
                "distinct": self.distinct, "mean": round(self.mean, 3),
                "median": round(self.median, 3), "usable": self.usable,
                "reason": self.reason}


@dataclass
class CatalogQuality:
    path: str
    name: str = ""
    edited: int = 0
    has_smart_previews: bool = False
    history_steps: int = 0
    bulk_pct: float = 0.0          # Aftershoot / Synchronize / Paste share
    aftershoot_pct: float = 0.0
    sliders: Dict[str, SliderQuality] = field(default_factory=dict)
    usable_targets: List[str] = field(default_factory=list)
    verdict: str = "unusable"      # good | partial | unusable
    notes: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {"path": self.path, "name": self.name, "edited": self.edited,
                "has_smart_previews": self.has_smart_previews,
                "history_steps": self.history_steps,
                "bulk_pct": round(self.bulk_pct, 1),
                "aftershoot_pct": round(self.aftershoot_pct, 1),
                "sliders": {k: v.to_dict() for k, v in self.sliders.items()},
                "usable_targets": list(self.usable_targets),
                "verdict": self.verdict, "notes": list(self.notes),
                "error": self.error}


def _history_mix(path: str) -> tuple:
    """(total steps, bulk %, aftershoot %). Cheap: one grouped count."""
    try:
        con = sqlite3.connect(f"file:{Path(path).as_posix()}?immutable=1&mode=ro", uri=True)
        total = con.execute(
            "SELECT COUNT(*) FROM Adobe_libraryImageDevelopHistoryStep").fetchone()[0] or 0
        af = con.execute("SELECT COUNT(*) FROM Adobe_libraryImageDevelopHistoryStep "
                         "WHERE name LIKE '%Aftershoot%'").fetchone()[0] or 0
        bulk = con.execute(
            "SELECT COUNT(*) FROM Adobe_libraryImageDevelopHistoryStep "
            "WHERE name LIKE '%Aftershoot%' OR name LIKE '%Synchronize%' "
            "OR name LIKE '%Paste%'").fetchone()[0] or 0
        con.close()
        if not total:
            return 0, 0.0, 0.0
        return total, 100.0 * bulk / total, 100.0 * af / total
    except Exception as e:                                   # noqa: BLE001
        log.debug("history read failed for %s (%s)", path, e)
        return 0, 0.0, 0.0


def inspect_catalog(path: str, targets: Optional[List[str]] = None) -> CatalogQuality:
    """Everything an admin needs to decide whether to train on this catalog."""
    from .lrcat import read_catalog

    targets = targets or ALL_TARGETS
    p = Path(path)
    q = CatalogQuality(path=str(path), name=p.stem)
    q.has_smart_previews = (p.parent / f"{p.stem} Smart Previews.lrdata").is_dir()

    try:
        recs = read_catalog(str(path), edited_only=True)
    except Exception as e:                                   # noqa: BLE001
        q.error = str(e)[:200]
        q.notes.append("Could not read this catalog.")
        return q
    q.edited = len(recs)
    q.history_steps, q.bulk_pct, q.aftershoot_pct = _history_mix(str(path))

    for t in targets:
        vals = [float((r.develop or {}).get(t))
                for r in recs
                if (r.develop or {}).get(t) is not None
                and t not in (r.develop_missing or set())
                and t not in (r.develop_parse_failed or set())]
        sq = SliderQuality(target=t, n=len(vals))
        if len(vals) < 30:
            sq.reason = "too few labelled photos"
        else:
            a = np.asarray(vals, dtype=np.float64)
            sq.std = float(a.std()); sq.distinct = len(set(vals))
            sq.mean = float(a.mean()); sq.median = float(np.median(a))
            need = MIN_STD.get(t, 5.0)
            if sq.distinct <= 2:
                sq.reason = f"only {sq.distinct} distinct value(s) — a preset, not a decision"
            elif sq.std < need:
                sq.reason = f"std {sq.std:.2f} below {need:g} — barely moved per photo"
            else:
                sq.usable = True
                sq.reason = f"std {sq.std:.2f}, {sq.distinct} distinct"
        q.sliders[t] = sq

    q.usable_targets = [t for t, sq in q.sliders.items() if sq.usable]

    if q.error is None:
        if not q.has_smart_previews:
            q.notes.append("No Smart Previews — photos cannot be decoded for training.")
        if q.edited < MIN_EDITED:
            q.notes.append(f"Only {q.edited} edited photos (need {MIN_EDITED}).")
        if q.bulk_pct >= 50:
            q.notes.append(f"{q.bulk_pct:.0f}% of edit history is bulk apply/sync — "
                           "the settings were likely applied, not chosen per photo.")
        dead = [t for t, sq in q.sliders.items() if not sq.usable and sq.n >= 30]
        if dead:
            q.notes.append("Teaches nothing for: " + ", ".join(dead))

    ready = q.has_smart_previews and q.edited >= MIN_EDITED
    if not ready or not q.usable_targets:
        q.verdict = "unusable"
    elif len(q.usable_targets) >= max(1, len(targets) - 2):
        q.verdict = "good"
    else:
        q.verdict = "partial"
    return q


def inspect_many(paths: List[str], targets: Optional[List[str]] = None) -> dict:
    """Inspect a list of catalogs and summarise what the SET can teach.

    The set-level view is the one that matters: a slider is only trainable if several
    weddings can teach it, because a single wedding's centre does not transfer — measured,
    a highlights model trained on one wedding scored R2 0.005 on three others.
    """
    targets = targets or ALL_TARGETS
    reports = [inspect_catalog(p, targets) for p in paths]
    trainable = {}
    for t in targets:
        good = [r for r in reports
                if r.verdict != "unusable" and t in r.usable_targets]
        n_photos = sum(r.sliders[t].n for r in good)
        trainable[t] = {
            "catalogs": len(good), "photos": n_photos,
            "catalog_names": [r.name for r in good],
            # Leave-one-wedding-out needs at least three, or a "fold" is one wedding
            # against one and the score is noise.
            "trainable": len(good) >= 3 and n_photos >= 1000,
            "why": ("ok" if len(good) >= 3 and n_photos >= 1000
                    else f"only {len(good)} catalog(s) / {n_photos} photos can teach it "
                         "(need 3 catalogs and 1,000 photos)"),
        }
    return {"catalogs": [r.to_dict() for r in reports],
            "trainable": trainable,
            "targets": targets,
            "usable_catalogs": sum(1 for r in reports if r.verdict != "unusable"),
            "total_photos": sum(r.edited for r in reports
                                if r.verdict != "unusable")}
