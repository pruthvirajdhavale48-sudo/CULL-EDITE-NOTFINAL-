"""The white-balance contract: each photo's own As-Shot is the anchor, the SCENE decides the correction.

Measured on the photographer's RISHI & KHUSHI wedding (404 frames, Sony ILCE-7M4 + ILCE-7RM5 +
Canon EOS R5 in the same rooms), re-running the real resolver:

    within one lighting scene   median 0 K   (was hundreds of K of frame-to-frame drift)
    between bodies in a scene   median 108 K (was ~1,800 K)

What must stay true:
  * the anchor is the photo's own As-Shot white balance — never a camera's per-frame MEASURED
    reading, which moved neighbouring frames apart for no visible reason;
  * one correction per lighting scene, so a burst cannot flicker;
  * when the light really changes, that is a different scene with its own correction;
  * different bodies under one light converge on one answer.
"""
from __future__ import annotations

import statistics

import pytest

from app.ingest.job_model import Frame, Job, WBAsShot
from app.wb import resolver as R


def _frame(name, temp, cluster, tint=-3.0, measured=None, measured_tint=None):
    f = Frame(raw_path=f"/x/{name}.ARW", basename=name)
    f.wb = WBAsShot(temp_from_raw=temp, tint_from_raw=tint,
                    temp_measured_raw=measured, tint_measured_raw=measured_tint)
    f.cluster_id = cluster
    return f


def _resolve(frames):
    job = Job(id="scene-contract", source_folder="x")
    job.frames = list(frames)
    R.resolve_job(job)
    return job.frames


def test_the_anchor_is_the_photos_own_as_shot_white_balance():
    """Not the camera's measured reading, and not a flat default."""
    f = _frame("a", 4200.0, 0, measured=6500.0)
    assert R._wb_anchor(f) == 4200.0
    assert R._learned_temperature_anchor(f) == 4200.0
    # The measured reading is evidence for the scene, never the anchor itself.
    assert R._wb_anchor(f) != 6500.0


def test_a_locked_white_balance_sequence_does_not_flicker():
    """The camera is on a fixed Kelvin; its MEASURED reading wobbles frame to frame.

    That wobble used to be added to each frame's anchor (base + (measured_i - median)), which
    is per-frame by construction. The sequence must come out flat.
    """
    measured = [6100.0, 6373.0, 6600.0, 6373.0, 6250.0]
    frames = _resolve([_frame(str(i), 5002.0, 0, measured=m) for i, m in enumerate(measured)])
    temps = [f.resolved_temp for f in frames if f.resolved_temp]
    assert temps, "the sequence resolved to nothing"
    assert max(temps) - min(temps) <= 1.0, f"locked-WB sequence flickered: {temps}"


def test_same_scene_burst_stays_consistent_even_when_anchors_differ_slightly():
    """A burst of one moment: small as-shot wobble must not become visible WB drift."""
    frames = _resolve([_frame(f"b{i}", t, 7) for i, t in enumerate([4480.0, 4500.0, 4520.0, 4495.0])])
    temps = [f.resolved_temp for f in frames if f.resolved_temp]
    assert max(temps) - min(temps) <= 60.0, f"burst drifted: {temps}"


def test_different_bodies_under_one_light_converge():
    """Sony reads the light 900 K colder than Canon; the delivered galleries must still match."""
    sony = [_frame(f"sony{i}", 3900.0, 3) for i in range(3)]
    canon = [_frame(f"canon{i}", 4800.0, 3) for i in range(3)]
    frames = _resolve(sony + canon)
    got = {f.basename[:4]: [] for f in frames}
    for f in frames:
        if f.resolved_temp:
            got[f.basename[:4]].append(f.resolved_temp)
    sony_med = statistics.median(got["sony"])
    canon_med = statistics.median(got["cano"])
    assert abs(sony_med - canon_med) <= 250.0, \
        f"bodies diverged in one light: Sony {sony_med:.0f} K vs Canon {canon_med:.0f} K"


def test_a_real_lighting_change_is_a_separate_scene_with_its_own_correction():
    """Two rooms (two clusters): each keeps its own white balance rather than being averaged."""
    warm = [_frame(f"w{i}", 3200.0, 1) for i in range(4)]
    cool = [_frame(f"c{i}", 5600.0, 2) for i in range(4)]
    frames = _resolve(warm + cool)
    warm_t = [f.resolved_temp for f in frames if f.basename.startswith("w") and f.resolved_temp]
    cool_t = [f.resolved_temp for f in frames if f.basename.startswith("c") and f.resolved_temp]
    assert warm_t and cool_t
    # Each scene is internally consistent...
    assert max(warm_t) - min(warm_t) <= 60.0 and max(cool_t) - min(cool_t) <= 60.0
    # ...and the two scenes stay apart: the light really did change.
    assert statistics.median(cool_t) - statistics.median(warm_t) > 800.0


def test_one_lighting_scene_gets_one_scene_prior():
    """The per-frame classifier disagreeing inside a cluster must not split its white balance.

    Measured on the wedding: three frames read `mixed_window_tungsten` and a fourth
    `cool_led_venue`, and the prior then pulled that fourth frame 1,300 K from its neighbours.
    """
    import inspect
    src = inspect.getsource(R.resolve_job)
    assert "_scene_of_cluster(cid, f)" in src
    assert "classify_scene(_frame_exif(f))" not in src.split("_scene_of_cluster(cid, f)")[1][:2000]


def test_a_frame_may_deviate_only_a_little_and_only_on_its_own_evidence():
    """The escape hatch is bounded: a nudge on skin evidence, never a jump."""
    assert R.PER_PHOTO_MAX_K <= 200.0          # the cap on any per-photo deviation
    assert R.PER_PHOTO_MIN_K >= 100.0          # and it must disagree by at least this much
    assert R.PER_PHOTO_EVIDENCE_MAD >= 2.0     # ...and beyond the scene's own spread
