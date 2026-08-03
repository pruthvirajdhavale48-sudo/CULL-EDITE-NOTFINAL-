"""Module 6 tests — the XMP delivery invariants."""
from __future__ import annotations

import os
import stat
from pathlib import Path

from app.delivery.report import build_report
from app.delivery.service import deliver_job
from app.delivery.xmp import build_xmp, format_exposure, orient_crop, write_sidecar
from app.ingest.job_model import Frame, Job, WBAsShot


def _frame(tmp: Path, name="TJSD6246", ev=0.5, bucket="Selected", crop=None, orient=1):
    (tmp / f"{name}.CR3").write_bytes(b"raw")
    f = Frame(raw_path=str(tmp / f"{name}.CR3"), basename=name,
              orientation=orient, wb=WBAsShot(color_temp_as_shot=6500))
    f.bucket = bucket
    f.resolved_temp = 5800.0
    f.resolved_tint = 4.3
    f.resolved_exposure = ev
    if crop:
        f.layer3 = {"crop": crop}
    return f


def test_exposure_format_is_signed_two_decimals():
    assert format_exposure(0.5) == "+0.50"
    assert format_exposure(-1.2) == "-1.20"
    assert format_exposure(0) == "+0.00"


def test_whitebalance_always_custom(tmp_path):
    xmp = build_xmp(_frame(tmp_path))
    assert 'crs:WhiteBalance="Custom"' in xmp
    assert 'As Shot' not in xmp


def test_exposure_in_xmp_uses_invariant_format(tmp_path):
    xmp = build_xmp(_frame(tmp_path, ev=-0.75))
    assert 'crs:Exposure2012="-0.75"' in xmp


def test_sidecar_written_444_same_basename(tmp_path):
    f = _frame(tmp_path, name="TJSD6104")
    path = write_sidecar(f)
    assert path.name == "TJSD6104.xmp"          # same basename as RAW
    assert path.parent == Path(f.raw_path).parent
    mode = stat.S_IMODE(os.stat(path).st_mode)
    assert mode == 0o444, f"expected 444, got {oct(mode)}"


def test_one_sidecar_per_raw(tmp_path):
    frames = [_frame(tmp_path, name=f"IMG_{i}") for i in range(5)]
    job = Job(name="deliv", source_folder=str(tmp_path)); job.frames = frames
    job.clusters = {"count": 1, "cull_counts": {"Selected": 5}}
    deliver_job(job)
    sidecars = sorted(tmp_path.glob("*.xmp"))
    assert len(sidecars) == 5
    assert all(stat.S_IMODE(os.stat(s).st_mode) == 0o444 for s in sidecars)


def test_crop_written_and_orientation_handled(tmp_path):
    crop = {"top": 0.1, "left": 0.2, "bottom": 0.9, "right": 0.8, "angle": 0.0}
    xmp = build_xmp(_frame(tmp_path, crop=crop, orient=1))
    assert 'crs:HasCrop="True"' in xmp
    # 180 orientation must flip the rectangle.
    o = orient_crop(crop, 3)
    assert abs(o["top"] - (1 - 0.9)) < 1e-9
    assert abs(o["left"] - (1 - 0.8)) < 1e-9
    assert abs(o["bottom"] - (1 - 0.1)) < 1e-9


def test_rejected_frame_still_gets_sidecar(tmp_path):
    f = _frame(tmp_path, name="REJ_1", bucket="Rejected")
    path = write_sidecar(f)
    assert path.exists()
    xmp = path.read_text()
    assert 'xmp:Label="Red"' in xmp        # rejected mapping


def test_debug_report_has_required_fields(tmp_path):
    f = _frame(tmp_path)
    f.wb_tier = "STRONG"; f.cluster_id = 2; f.confidence = 0.7
    f.layer3 = {"layer3_method": "gray_world", "layer3_temp_delta": -120.0}
    job = Job(name="rep", source_folder=str(tmp_path)); job.frames = [f]
    rep = build_report(job)
    fr = rep["frames"][0]
    for key in ("wb_tier", "cull_bucket", "resolved_temp", "resolved_tint",
                "resolved_exposure", "layer3", "confidence", "temp_delta_from_as_shot"):
        assert key in fr
