"""Bounded skin-neutralization for white balance.

Opt-in, and off by default on purpose: tested three ways against the photographer's own
edits it makes WB LESS accurate (their delivered grade runs cooler than "neutral skin").
It exists only to pull a clearly blue or orange FACE back toward natural, and it must be
incapable of creating a cast of its own — hence the hard caps and the deadzone.
"""
from __future__ import annotations

import numpy as np

from app.wb.layer3 import (SKIN_MAX_TEMP, SKIN_MAX_TINT, skin_neutralize)


def _patch(rgb):
    a = np.zeros((10, 10, 3), np.float32)
    a[:] = rgb
    return a, np.ones((10, 10), bool)


def test_blue_cast_skin_is_warmed():
    rgb, m = _patch([0.35, 0.33, 0.34])          # B ≈ R -> cool/blue skin
    t, i = skin_neutralize(rgb, m)
    assert t > 0, "a blue face was not warmed"


def test_orange_cast_skin_is_cooled():
    rgb, m = _patch([0.55, 0.30, 0.15])          # very red -> orange skin
    t, i = skin_neutralize(rgb, m)
    assert t < 0, "an orange face was not cooled"


def test_correction_is_hard_capped():
    """It refines, it never rescues — an extreme cast can't produce an extreme swing."""
    for rgb in ([0.30, 0.33, 0.40], [0.60, 0.28, 0.10], [0.33, 0.45, 0.22]):
        p, m = _patch(rgb)
        t, i = skin_neutralize(p, m)
        assert abs(t) <= SKIN_MAX_TEMP + 1e-6
        assert abs(i) <= SKIN_MAX_TINT + 1e-6


def test_green_skin_gets_magenta_not_temperature():
    rgb, m = _patch([0.32, 0.45, 0.23])          # green-heavy
    t, i = skin_neutralize(rgb, m)
    assert i > 0, "a green face was not pulled toward magenta"


def test_too_few_skin_pixels_does_nothing():
    rgb = np.zeros((10, 10, 3), np.float32)
    tiny = np.zeros((10, 10), bool)
    tiny[0, 0] = True                            # 1 pixel
    assert skin_neutralize(rgb, tiny) == (0.0, 0.0)


def test_off_by_default_in_the_resolver():
    """The whole point of the honesty here: it must not fire unless asked."""
    from app.ingest.job_model import Frame, Job, WBAsShot
    from app.wb.resolver import resolve_job

    job = Job(id="t", source_folder="x")          # no options -> wb_skin absent
    f = Frame(raw_path="x.CR3", basename="x")
    f.wb = WBAsShot(temp_from_raw=5200.0, tint_from_raw=2.0)
    f.cluster_id = 0
    f.preview_path = "/no/such.jpg"               # would be read only if skin_wb were on
    job.frames.append(f)
    resolve_job(job)
    # Anchor untouched: exactly the measured neutral, no skin nudge.
    assert abs(f.resolved_temp - 5200.0) < 1e-6
