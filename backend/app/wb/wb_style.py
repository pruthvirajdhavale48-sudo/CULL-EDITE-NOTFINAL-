"""Learn the photographer's WHITE-BALANCE style from their OWN catalog, and apply it as
a per-catalog correction — with NO model retrain.

WHY THIS, AND WHY PER-CATALOG. The shipped temperature model learned a DIFFERENT
photographer (the kishor catalogs). This photographer grades warm-decor scenes much
cooler than the measured neutral — MEASURED on the eternal-wedding catalog: the RAW
neutral of the Aman Mehendi scene reads ~4900 K and it was graded to ~3300 K, a ~1600 K
stylistic cool. A GLOBAL "cool it down" is provably wrong: measured on kishor, cooling the
warm scenes made them ~466 K WORSE, because at the same 4600 K neutral kishor wants only
~180 K of cooling. Same input, opposite answer — so the cool can only be learned per
catalog, from that catalog's own edits.

WHAT IT LEARNS. A robust linear map from the RAW neutral to the photographer's chosen WB,
separately for temperature and tint:

    chosen_temp = a_t * neutral_temp + b_t
    chosen_tint = a_i * neutral_tint + b_i

a<1 is a COMPRESSION toward the photographer's comfortable midpoint (cool the warm, warm
the very cool); a≈1,b≈0 is "they keep the neutral" and the correction becomes a no-op. On
the eternal-wedding sample this cut the held-out temperature error 585 K -> 307 K.

SELF-GATING, exactly like `crop_style`. The map is only marked usable when it BEATS the
identity (neutral as-is) on a held-out split of the catalog's own photos by a real margin.
If the catalog is too small, too contaminated, or the photographer simply keeps the neutral,
`usable` is False and the resolver falls back to its current behaviour. A learned style is a
better default, never a forced override.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ..config import DATA_DIR

log = logging.getLogger("cullandedit.wb_style")

STYLE_PATH = Path(DATA_DIR) / "wb_style.json"

# Below this many clean (neutral, chosen) pairs the fit is noise — keep the neutral.
MIN_SAMPLES = 30
# The learned map must beat "neutral as-is" by at least this much (median |err|, Kelvin)
# on the held-out split, or it does not ship for this catalog.
MIN_TEMP_GAIN_K = 60.0
# Plausible WB bounds — anything outside is a reset/garbage develop row, not a real grade.
TEMP_LO, TEMP_HI = 2000.0, 12000.0
TINT_LO, TINT_HI = -100.0, 100.0
# Keep each photo's OWN measured tint (re-centred on the photographer's typical tint) instead of the
# near-flat learned map that collapses it to a constant. Default ON; =0 restores the old flat map.
_PER_PHOTO_TINT = os.environ.get("CULLEDIT_WB_PER_PHOTO_TINT", "1") != "0"
# Clamp the learned slope so one odd catalog cannot invert or wildly amplify WB.
SLOPE_LO, SLOPE_HI = 0.2, 1.4

_RE_TEMP = re.compile(r'Temperature\s*=\s*(-?\d+(?:\.\d+)?)')
_RE_TINT = re.compile(r'Tint\s*=\s*(-?\d+(?:\.\d+)?)')

# Below this many warm-informed pairs, or this Kelvin gain on the held-out residual, the
# warmth add-on is noise — keep the neutral-only style.
MIN_WARMTH_SAMPLES = 30
MIN_WARMTH_GAIN_K = 30.0


def image_warmth(raw_path: str) -> Optional[float]:
    """The scene's warmth = mean(R)/mean(B) of the RAW's own embedded (camera-WB) preview.

    >1 = warmer-looking scene. Read from the SAME source at train and inference so the
    scale matches. Cheap (embedded JPEG, no demosaic) and None on any failure so the caller
    falls back to the neutral-only style rather than guessing.
    """
    try:
        import io
        import rawpy
        from PIL import Image
        with rawpy.imread(raw_path) as rp:
            thumb = rp.extract_thumb()
        img = Image.open(io.BytesIO(thumb.data)).convert("RGB").resize((48, 48))
        a = np.asarray(img, dtype=float) + 1e-6
        return float(a[..., 0].mean() / a[..., 2].mean())
    except Exception:
        return None


@dataclass
class WBStyle:
    """The catalog's learned neutral->chosen WB map, with an optional SCENE-WARMTH add-on."""
    n_pairs: int = 0
    temp_a: float = 1.0
    temp_b: float = 0.0
    tint_a: float = 1.0
    tint_b: float = 0.0
    # Held-out medians, so the admin can see the win the fit actually earned.
    temp_err_identity: Optional[float] = None
    temp_err_learned: Optional[float] = None
    catalog: str = ""
    has_temp: bool = False
    has_tint: bool = False
    # --- scene-warmth add-on (fixes warm/mixed light) ---
    # The neutral cannot tell a warm-decor mehendi from a daylight shot at the same Kelvin.
    # The scene's own warmth (red/blue ratio of its appearance) can. MEASURED, eternal
    # wedding, held-out: neutral-only 342 K -> neutral+warmth 213 K, and on WARM scenes
    # specifically 383 K -> 205 K. `warmth_coef` is Kelvin PER (R/B - warmth_ref); a warm
    # scene (high R/B) gets extra cooling. Applied only when the frame's warmth is known;
    # absent it, the style degrades cleanly to the neutral-only fit (no bias).
    warmth_coef: float = 0.0
    warmth_ref: float = 1.30
    has_warmth: bool = False
    warmth_err_learned: Optional[float] = None
    # The photographer's TYPICAL tint (median of their chosen tints). Used to centre the
    # per-photo tint on their taste while letting each photo's own measured tint vary — their
    # per-photo tint choices don't correlate with anything measurable (corr 0.28), so the
    # honest answer is: keep the centre they actually use, restore the measured variation.
    chosen_tint_median: Optional[float] = None

    @property
    def usable(self) -> bool:
        return self.has_temp and self.n_pairs >= MIN_SAMPLES

    def apply(self, temp: Optional[float], tint: Optional[float],
              warmth: Optional[float] = None) -> Tuple[Optional[float], Optional[float]]:
        """Map a resolved neutral WB toward this photographer's style. `warmth` is the
        scene's red/blue ratio; when given AND a warmth add-on was learned, warm-looking
        scenes get the extra cooling the neutral alone can't predict. Only the halves
        actually learned are touched; the rest passes through unchanged."""
        out_t, out_i = temp, tint
        if self.has_temp and temp is not None:
            v = self.temp_a * temp + self.temp_b
            if self.has_warmth and warmth is not None:
                v += self.warmth_coef * (float(warmth) - self.warmth_ref)
            out_t = float(np.clip(v, TEMP_LO, TEMP_HI))
        if self.has_tint and tint is not None:
            if _PER_PHOTO_TINT and self.tint_a and self.chosen_tint_median is not None:
                # Tint doesn't correlate with anything measurable (corr ~0.28), so the least-squares
                # slope is near-flat and COMPRESSES every photo's real tint toward a constant (the
                # "tint stuck at ~15" bug). Keep each photo's OWN measured tint (fluorescent needs
                # strong magenta, daylight ~0 — a constant is physically wrong) and only RE-CENTRE
                # it on the photographer's typical tint. Derived from the stored map so no retrain
                # is needed. Reversible: CULLEDIT_WB_PER_PHOTO_TINT=0 restores the flat map.
                ref = (self.chosen_tint_median - self.tint_b) / self.tint_a   # neutral tint at their median
                out_i = float(np.clip(tint - ref + self.chosen_tint_median, TINT_LO, TINT_HI))
            else:
                out_i = float(np.clip(self.tint_a * tint + self.tint_b, TINT_LO, TINT_HI))
        return out_t, out_i

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d) -> "WBStyle":
        d = dict(d or {})
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def _line(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """y ~= a*x + b by closed-form least squares (no LAPACK, so no ill-conditioning on
    ~5000 K values). If x has no spread — e.g. every neutral is identical — the slope is
    undefined, so fall back to the identity (a=1), which the caller's gate then rejects."""
    n = len(x)
    if n < 2:
        return 1.0, 0.0
    xm, ym = float(np.mean(x)), float(np.mean(y))
    dx = x - xm
    denom = float(np.dot(dx, dx))
    if denom < 1e-6:
        return 1.0, 0.0
    a = float(np.dot(dx, y - ym) / denom)
    return a, ym - a * xm


def _robust_fit(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Least-squares line with one round of residual trimming, so a handful of mis-read
    develop rows cannot drag the slope. Returns (a, b) for y ~= a*x + b."""
    a, b = _line(x, y)
    resid = np.abs((a * x + b) - y)
    keep = resid <= (np.median(resid) + 2.5 * (np.median(np.abs(resid - np.median(resid))) + 1e-6))
    if keep.sum() >= max(MIN_SAMPLES // 2, 8):
        a, b = _line(x[keep], y[keep])
    return float(a), float(b)


def _gather_pairs(lrcat: Path, sample_limit: int = 180, raw_wb_fn=None, warmth_fn=None):
    """(neutral_temp, chosen_temp, neutral_tint, chosen_tint, warmth) for master photos whose
    RAW is on disk. `chosen` is the photographer's grade read from the catalog; `neutral` is
    the RAW's measured white balance; `warmth` is the scene's R/B (None if undecodable).
    Sampled across folders for a spread of scene warmths."""
    if raw_wb_fn is None:
        from ..ingest.exif import raw_white_balance
        raw_wb_fn = lambda p: raw_white_balance(Path(p))  # noqa: E731
    if warmth_fn is None:
        warmth_fn = image_warmth
    try:
        con = sqlite3.connect(f"file:{lrcat.as_posix()}?immutable=1&mode=ro", uri=True)
    except sqlite3.Error as e:
        log.warning("wb_style: cannot open %s (%s)", lrcat, e)
        return []
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            """
            SELECT f.baseName base, f.extension ext, ds.text AS text,
                   COALESCE(rf.absolutePath,'')||COALESCE(fol.pathFromRoot,'') AS folder
            FROM AgLibraryFile f
            JOIN AgLibraryFolder fol ON fol.id_local = f.folder
            LEFT JOIN AgLibraryRootFolder rf ON rf.id_local = fol.rootFolder
            JOIN Adobe_images im ON im.rootFile = f.id_local AND im.masterImage IS NULL
            JOIN Adobe_imageDevelopSettings ds ON ds.image = im.id_local
            WHERE ds.text LIKE '%Temperature%'
            """
        ).fetchall()
    except sqlite3.Error as e:
        log.warning("wb_style: query failed (%s)", e)
        con.close()
        return []
    con.close()

    # Per photo, collect every graded temp/tint. The photographer's stylistic choice on a
    # warm scene is the COOLEST in-range value they set; presets and our own writes sit
    # warmer, so the min is the intent and also dodges warm contamination.
    from collections import defaultdict
    per = defaultdict(lambda: {"t": [], "i": []})
    for r in rows:
        txt = r["text"] or ""
        mt, mi = _RE_TEMP.search(txt), _RE_TINT.search(txt)
        key = (r["folder"], r["base"], r["ext"])
        if mt:
            v = float(mt.group(1))
            if TEMP_LO <= v <= TEMP_HI:
                per[key]["t"].append(v)
        if mi:
            v = float(mi.group(1))
            if TINT_LO <= v <= TINT_HI:
                per[key]["i"].append(v)

    items = list(per.items())
    random.Random(0).shuffle(items)
    pairs = []
    seen_folder = defaultdict(int)
    for (folder, base, ext), vals in items:
        if len(pairs) >= sample_limit:
            break
        if not vals["t"]:
            continue
        raw = f"{folder}{base}.{ext}"
        if not os.path.isfile(raw):
            continue
        if seen_folder[folder] >= 12:      # spread the sample across shoots
            continue
        try:
            wb = raw_wb_fn(raw)
            nt = wb.get("temp_from_raw")
            ni = wb.get("tint_from_raw")
        except Exception:
            nt = ni = None
        if not nt:
            continue
        chosen_t = min(vals["t"])
        chosen_i = min(vals["i"]) if vals["i"] else (ni if ni is not None else 0.0)
        warmth = warmth_fn(raw)          # scene R/B, or None if undecodable
        pairs.append((float(nt), float(chosen_t),
                      float(ni) if ni is not None else 0.0, float(chosen_i),
                      float(warmth) if warmth is not None else None))
        seen_folder[folder] += 1
    return pairs


def learn_from_catalog(lrcat, sample_limit: int = 180, raw_wb_fn=None, warmth_fn=None) -> WBStyle:
    """Fit and SELF-VALIDATE the neutral->chosen WB map (+ scene-warmth add-on) for one
    catalog. Returns an unusable (pass-through) style when the catalog can't teach it."""
    lrcat = Path(lrcat)
    pairs = _gather_pairs(lrcat, sample_limit=sample_limit, raw_wb_fn=raw_wb_fn, warmth_fn=warmth_fn)
    style = WBStyle(n_pairs=len(pairs), catalog=lrcat.name)
    if len(pairs) < MIN_SAMPLES:
        log.info("wb_style: only %d pairs (need %d) — keeping neutral", len(pairs), MIN_SAMPLES)
        return style

    # Columns kept separately because warmth may be None (undecodable RAW) -> nan.
    nt = np.array([p[0] for p in pairs], float)
    ct = np.array([p[1] for p in pairs], float)
    ni = np.array([p[2] for p in pairs], float)
    ci = np.array([p[3] for p in pairs], float)
    wm = np.array([p[4] if p[4] is not None else np.nan for p in pairs], float)

    # Held-out validation: fit on half, judge on the other half. The map only ships if it
    # beats the neutral by a real margin on data it did not see.
    perm = np.random.default_rng(1).permutation(len(pairs))
    half = len(pairs) // 2
    fit_i, val_i = perm[:half], perm[half:]

    a, b = _robust_fit(nt[fit_i], ct[fit_i])
    a = float(np.clip(a, SLOPE_LO, SLOPE_HI))
    err_id = float(np.median(np.abs(nt[val_i] - ct[val_i])))
    err_ln = float(np.median(np.abs((a * nt[val_i] + b) - ct[val_i])))
    style.temp_err_identity = round(err_id, 1)
    style.temp_err_learned = round(err_ln, 1)

    # The photographer's typical tint centre, learned whenever we have their edits — used to
    # centre per-photo tint in the resolver (independent of the temperature gate below).
    if ci.size:
        style.chosen_tint_median = float(np.median(ci))

    if err_id - err_ln >= MIN_TEMP_GAIN_K:
        # Refit on ALL pairs now that the held-out check has earned it.
        a_all, b_all = _robust_fit(nt, ct)
        style.temp_a = float(np.clip(a_all, SLOPE_LO, SLOPE_HI))
        style.temp_b = float(b_all)
        style.has_temp = True

        # SCENE-WARMTH ADD-ON. The neutral fit leaves a residual on warm/mixed scenes; the
        # scene's own warmth (R/B) explains it. Fit warmth_coef on the TRAIN residual and
        # ship it only if it cuts the held-out residual — same discipline as the base fit.
        ok = np.isfinite(wm)
        if ok.sum() >= MIN_WARMTH_SAMPLES:
            ref = float(np.median(wm[ok]))
            resid = ct - (style.temp_a * nt + style.temp_b)
            idx = np.where(ok)[0]
            # The add-on exists to fix WARM/mixed scenes; on daylight (warmth ~ ref) it is a
            # near no-op by construction. So the honest gate is: does it cut the held-out
            # error on WARM frames, WITHOUT worsening the rest? Measuring the overall median
            # would bury the warm-scene win under the daylight majority (seen: 19 K overall
            # vs 160 K on the warm subset). Averaged over splits for stability.
            warm_gains, rest_deltas = [], []
            for seed in range(5):
                p = np.random.default_rng(100 + seed).permutation(len(idx))
                cut = len(idx) // 2
                ft, vl = idx[p[:cut]], idx[p[cut:]]
                if len(ft) < MIN_WARMTH_SAMPLES // 2 or len(vl) < 8:
                    continue
                wc, _ = _line(wm[ft] - ref, resid[ft])
                thr = np.percentile(wm[ft], 66)          # "warm" = top third of the TRAIN set
                warm_v = vl[wm[vl] >= thr]
                rest_v = vl[wm[vl] < thr]
                if len(warm_v) >= 5:
                    e0 = float(np.median(np.abs(resid[warm_v])))
                    e1 = float(np.median(np.abs(resid[warm_v] - wc * (wm[warm_v] - ref))))
                    warm_gains.append(e0 - e1)
                if len(rest_v) >= 5:
                    d0 = float(np.median(np.abs(resid[rest_v])))
                    d1 = float(np.median(np.abs(resid[rest_v] - wc * (wm[rest_v] - ref))))
                    rest_deltas.append(d1 - d0)          # +ve = made the rest worse
            if warm_gains:
                warm_gain = float(np.median(warm_gains))
                rest_hurt = float(np.median(rest_deltas)) if rest_deltas else 0.0
                if warm_gain >= MIN_WARMTH_GAIN_K and rest_hurt <= MIN_WARMTH_GAIN_K:
                    wc_all, _ = _line(wm[ok] - ref, resid[ok])
                    style.warmth_coef = float(wc_all)
                    style.warmth_ref = ref
                    style.has_warmth = True
                    style.warmth_err_learned = round(warm_gain, 1)
                    log.info("wb_style: warmth add-on coef=%.0f K/(R/B) ref=%.2f  warm-scene "
                             "gain %.0f K, rest %+.0f K (median of 5 splits)",
                             wc_all, ref, warm_gain, rest_hurt)

        # Tint only if it too improves on the neutral; tint is usually near-constant so this
        # is often left alone (the neutral tint is already right — see wb-anchor notes).
        ai, bi = _robust_fit(ni, ci)
        ai = float(np.clip(ai, SLOPE_LO, SLOPE_HI))
        tint_id = float(np.median(np.abs(ni - ci)))
        tint_ln = float(np.median(np.abs((ai * ni + bi) - ci)))
        if tint_id - tint_ln >= 2.0:
            style.tint_a, style.tint_b, style.has_tint = ai, float(bi), True
        log.info("wb_style: learned temp a=%.3f b=%.0f  err %.0f->%.0f K (n=%d)",
                 style.temp_a, style.temp_b, err_id, err_ln, len(pairs))
    else:
        log.info("wb_style: learned map did not beat neutral (%.0f vs %.0f K) — keeping neutral",
                 err_ln, err_id)
    return style


def save(style: WBStyle, path=STYLE_PATH) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(style.to_dict(), indent=2))


def load(path=STYLE_PATH) -> Optional[WBStyle]:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        s = WBStyle.from_dict(json.loads(p.read_text()))
    except (OSError, ValueError, TypeError) as e:
        log.warning("wb_style unreadable (%s); ignoring", e)
        return None
    return s if s.usable else None
