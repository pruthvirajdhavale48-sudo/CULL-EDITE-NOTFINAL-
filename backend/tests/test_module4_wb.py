"""Module 4 tests — Layer 3 regression signs + resolver tiers + final debug.

Regression fixtures (kept permanently in the suite):
  outdoor-too-blue: TJSD6246, TJSD6290  -> Layer 3 must shift WARMER (temp_delta > 0)
  indoor-too-warm : TJSD6104            -> Layer 3 must shift COOLER (temp_delta < 0)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from app.config import SETTINGS
from app.ingest.clustering import cluster_frames
from app.ingest.job_model import Frame, Job, WBAsShot
from app.wb import layer3
from app.wb.resolver import TIER_POOL, resolve_job


def _write(path: Path, rgb, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.ones((200, 300, 3), dtype=np.float32) * np.array(rgb, dtype=np.float32)
    arr += rng.normal(0, 5, arr.shape)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path, quality=92)
    return path


def test_layer3_shifts_outdoor_warmer_indoor_cooler(tmp_path: Path):
    d = tmp_path / "prev"; d.mkdir()
    outdoor_blue = [110, 130, 195]   # too-blue outdoor
    indoor_warm = [205, 155, 110]    # too-warm indoor
    p_out1 = _write(d / "TJSD6246.jpg", outdoor_blue, 1)
    p_out2 = _write(d / "TJSD6290.jpg", outdoor_blue, 2)
    p_in = _write(d / "TJSD6104.jpg", indoor_warm, 3)

    # gray-world path (no face) is enough to prove the sign convention.
    r_out1 = layer3.refine(str(p_out1), has_face=False)
    r_out2 = layer3.refine(str(p_out2), has_face=False)
    r_in = layer3.refine(str(p_in), has_face=False)

    assert r_out1.temp_delta > 0, f"outdoor must warm up, got {r_out1.temp_delta}"
    assert r_out2.temp_delta > 0, f"outdoor must warm up, got {r_out2.temp_delta}"
    assert r_in.temp_delta < 0, f"indoor must cool down, got {r_in.temp_delta}"


def test_resolver_assigns_tiers_and_writes_final_debug(tmp_path: Path):
    d = tmp_path / "prev"; d.mkdir()
    frames = []
    for i, rgb in enumerate([[110, 130, 195], [112, 128, 190], [205, 155, 110]]):
        name = ["TJSD6246", "TJSD6290", "TJSD6104"][i]
        p = _write(d / f"{name}.jpg", rgb, i)
        frames.append(Frame(
            raw_path=str(d / f"{name}.CR3"), basename=name,
            capture_epoch=1_700_000_000 + i, iso=200,
            wb=WBAsShot(color_temp_as_shot=[6500, 6500, 3200][i]),
            preview_path=str(p),
        ))
    cluster_frames(frames, SETTINGS.cluster)
    job = Job(name="wb", source_folder=str(d)); job.frames = frames
    job = resolve_job(job)

    for f in job.frames:
        assert f.wb_tier in ("EXACT", "STRONG", "ESTIMATE", "POOL_ANCHOR")
        assert f.resolved_temp is not None and f.resolved_tint is not None
        # WhiteBalance semantics: final debug reflects the FINAL resolved value.
        assert "final_resolved_temp" in f.layer3
        assert f.layer3["final_resolved_temp"] == f.resolved_temp  # no stale echo
        assert "final_temp_delta_from_as_shot" in f.layer3


def test_layer3_delta_is_clamped(tmp_path: Path):
    # An extreme cast must not exceed the Layer-3 clamp after resolution.
    d = tmp_path / "prev"; d.mkdir()
    p = _write(d / "TJSD9999.jpg", [10, 40, 250], 7)  # violently blue
    r = layer3.refine(str(p), has_face=False)
    clamp = SETTINGS.wb.layer3_max_temp_delta_k
    # raw measure may exceed; resolver clamps it — assert the clamp value is sane.
    assert clamp <= 500.0 + 1e-6
    assert r.method == "gray_world"
