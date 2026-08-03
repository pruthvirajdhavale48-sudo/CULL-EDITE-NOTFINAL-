"""Indoor/Outdoor WB scene scoping, and consistent per-photo auto-exposure."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from PIL import Image

from app.ingest.job_model import Frame, Job, WBAsShot
from app.wb.resolver import _auto_exposure, resolve_job


def _job(temps, **opts):
    j = Job(id="t", source_folder="x")
    j.options = opts
    for i, t in enumerate(temps):
        f = Frame(raw_path=f"{i}.CR3", basename=str(i))
        f.wb = WBAsShot(temp_from_raw=t, tint_from_raw=0.0)
        f.cluster_id = i
        j.frames.append(f)
    resolve_job(j)
    return j.frames


# --- Independent indoor / outdoor warmth ----------------------------------------
def test_indoor_warmth_only_touches_indoor_photos():
    """A warm reception (3200 K) and a daylight ceremony (5800 K). Indoor warmth lifts the
    reception; the daylight photo keeps its true neutral."""
    base = _job([3200.0, 5800.0])
    warm = _job([3200.0, 5800.0], wb_warmth_indoor=100, wb_warmth_outdoor=0)
    assert warm[0].resolved_temp > base[0].resolved_temp + 100
    assert abs(warm[1].resolved_temp - base[1].resolved_temp) < 5, "leaked onto daylight"


def test_outdoor_warmth_only_touches_outdoor_photos():
    base = _job([3200.0, 5800.0])
    warm = _job([3200.0, 5800.0], wb_warmth_indoor=0, wb_warmth_outdoor=100)
    assert abs(warm[0].resolved_temp - base[0].resolved_temp) < 5, "leaked onto indoor"
    assert warm[1].resolved_temp > base[1].resolved_temp + 100


def test_indoor_and_outdoor_warmth_are_independent_in_one_pass():
    """The photographer's ask: warm the reception AND cool the daylight, at once."""
    base = _job([3200.0, 5800.0])
    both = _job([3200.0, 5800.0], wb_warmth_indoor=80, wb_warmth_outdoor=-40)
    assert both[0].resolved_temp > base[0].resolved_temp + 100      # indoor warmed
    assert both[1].resolved_temp < base[1].resolved_temp - 100      # outdoor cooled


def test_legacy_single_slider_still_maps_onto_scenes():
    """Old callers (wb_warmth + wb_scene) keep working."""
    base = _job([3200.0, 5800.0])
    ind = _job([3200.0, 5800.0], wb_warmth=100, wb_scene="indoor")
    assert ind[0].resolved_temp > base[0].resolved_temp + 100
    assert abs(ind[1].resolved_temp - base[1].resolved_temp) < 5


# --- Global tint taste dial -----------------------------------------------------
def test_tint_dial_pushes_every_photo_toward_magenta():
    """A positive Tint adds magenta to every photo's measured-neutral tint, indoor OR out."""
    base = _job([3200.0, 5800.0])
    mag = _job([3200.0, 5800.0], wb_tint=100)
    assert mag[0].resolved_tint > base[0].resolved_tint + 5
    assert mag[1].resolved_tint > base[1].resolved_tint + 5


def test_negative_tint_dial_pushes_toward_green():
    base = _job([3200.0, 5800.0])
    grn = _job([3200.0, 5800.0], wb_tint=-100)
    assert grn[0].resolved_tint < base[0].resolved_tint - 5


def test_tint_dial_does_not_move_temperature():
    base = _job([3200.0, 5800.0])
    mag = _job([3200.0, 5800.0], wb_tint=100)
    assert abs(mag[0].resolved_temp - base[0].resolved_temp) < 1, "tint must not touch temp"


# --- Consistent exposure --------------------------------------------------------
def _gray(v):
    td = Path(tempfile.mkdtemp())
    p = td / "g.jpg"
    Image.fromarray((np.full((128, 128, 3), v) * 255).astype("uint8")).save(p)
    return str(p)


def test_dark_photo_is_meaningfully_brightened():
    assert _auto_exposure(_gray(0.06)) > 0.8, "a near-black frame was barely lifted"


def test_bright_photo_is_pulled_down():
    assert _auto_exposure(_gray(0.85)) < -0.1


def test_well_exposed_photo_is_left_alone():
    assert abs(_auto_exposure(_gray(0.45))) < 0.05


def test_exposure_has_no_cliff():
    """The bug: a hard dead-zone edge made two near-identical frames get very different
    exposure — 'sometimes it exposes, sometimes not'. Neighbouring brightnesses must now
    get neighbouring corrections."""
    prev = None
    for v in [0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.55]:
        ev = _auto_exposure(_gray(v))
        if prev is not None:
            assert abs(ev - prev) < 0.35, f"exposure jumped at median {v}: {prev}->{ev}"
        prev = ev


def test_darker_always_gets_at_least_as_much_lift():
    """Monotonic: a darker frame is never brightened LESS than a lighter one."""
    evs = [_auto_exposure(_gray(v)) for v in [0.10, 0.20, 0.30, 0.40, 0.50]]
    assert evs == sorted(evs, reverse=True), f"not monotonic: {evs}"


# --- model weights: temperature and tint are NOT the same decision ----------------
def test_temperature_and_tint_are_separately_weighted_from_measurement():
    """Both weights are held-out MEASUREMENTS, not constants, and temperature and tint are
    separate decisions (one shared knob is why tint used to sit at 0).

    Camera-BLIND 62,225 model (600 held-out): temp w=1.0 (+25.7%) WON, tint w=0 (model LOSES).
    Camera-AWARE rebuild (LOSO, kishor 3, n=2500, tools/measure_wb_loso.py): tint now WINS —
        TEMPERATURE  as-shot 842 K -> 385 K  (optimal w≈0.96, keep 1.0)
        TINT         as-shot 6.57  -> 3.80   (optimal w≈0.82)
    So temperature stays high and tint moved OFF 0. The rule this pins: both are > 0.5
    because the current model genuinely beats the camera on both — re-measure after any
    retrain (they are properties of the trained model)."""
    from app.wb.resolver import MODEL_TEMP_WEIGHT, MODEL_TINT_WEIGHT
    assert MODEL_TEMP_WEIGHT > 0.5, \
        "the model beats the camera on temperature — using it at ~0 throws that away"
    assert MODEL_TINT_WEIGHT > 0.5, \
        "the camera-aware model beats the camera on tint too (6.57->3.65); do not zero it"


def test_the_legacy_single_knob_still_overrides_both(monkeypatch):
    """Older deployments set CULLEDIT_WB_MODEL_WEIGHT; it must still work."""
    import importlib
    monkeypatch.setenv("CULLEDIT_WB_MODEL_WEIGHT", "0")
    import app.wb.resolver as r
    importlib.reload(r)
    assert r.MODEL_TEMP_WEIGHT == 0 and r.MODEL_TINT_WEIGHT == 0
    monkeypatch.delenv("CULLEDIT_WB_MODEL_WEIGHT")
    importlib.reload(r)
