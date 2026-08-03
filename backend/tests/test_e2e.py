"""End-to-end verification (the checklist's top-level test).

catalog(>=240) -> train (beats baseline) -> synthetic shoot -> ingest+cluster ->
cull (3 buckets) -> resolve WB (+Layer 3) -> deliver XMP sidecars -> validate all
sidecars -> debug report -> read-only LLM narration.

Runs entirely offline on CPU with the numpy fallbacks (no torch/onnx/exiftool
required), which also exercises the ONNX provider fallback (CPU terminal).
"""
from __future__ import annotations

import os
import stat
from pathlib import Path
from xml.dom import minidom

from app.config import SETTINGS
from app.culling.service import cull_job
from app.delivery.service import deliver_job
from app.ingest.clustering import cluster_frames
from app.ingest.job_model import Job, JobState
from app.llm import assert_readonly, narrate
from app.delivery.report import build_report
from app.providers import available_providers
from app.training.train import train
from app.wb.resolver import resolve_job
from tests.synth import synth_frames, synth_style_samples


def test_provider_fallback_cpu_terminal():
    assert available_providers()[-1] == "CPUExecutionProvider"


def test_full_pipeline_catalog_to_sidecars(tmp_path: Path):
    # 1) train on a >=240-photo synthetic catalog
    samples = synth_style_samples(n_clusters=12, per_cluster=22)  # 264
    stats = train(samples, val_frac=0.25)
    assert stats["beats_baseline"] is True

    # 2) synthetic shoot -> ingest + cluster
    prev = tmp_path / "shoot"
    frames = synth_frames(prev, n=30, clusters=3)
    n_clusters = cluster_frames(frames, SETTINGS.cluster)
    job = Job(name="e2e", source_folder=str(prev))
    job.frames = frames
    job.clusters = {"count": n_clusters}
    job.state = JobState.INGESTED.value

    # 3) cull -> 4) resolve WB (+Layer 3)
    job = cull_job(job)
    assert set(job.clusters["cull_counts"]) == {"Selected", "Extra", "Rejected"}
    job = resolve_job(job)
    assert all(f.resolved_temp is not None for f in job.frames)

    # 5) deliver sidecars to a dedicated out dir
    out = tmp_path / "sidecars"
    job = deliver_job(job, out_dir=str(out))
    sidecars = sorted(out.glob("*.xmp"))
    assert len(sidecars) == len(job.frames), "one sidecar per RAW"

    # 6) validate EVERY sidecar
    for sc in sidecars:
        assert stat.S_IMODE(os.stat(sc).st_mode) == 0o444        # invariant 3
        xml = sc.read_text()
        minidom.parseString(xml)                                 # well-formed
        assert 'crs:WhiteBalance="Custom"' in xml                # invariant 1
        # invariant 2: exposure signed, two decimals
        import re
        m = re.search(r'crs:Exposure2012="([^"]+)"', xml)
        assert m and re.fullmatch(r'[+-]\d+\.\d{2}', m.group(1)), m and m.group(1)

    # debug report present & complete
    report_path = Path(job.clusters["report"])
    assert report_path.exists()
    report = build_report(job)
    assert len(report["frames"]) == len(job.frames)

    # read-only LLM narration
    assert assert_readonly() is True
    summary = narrate(report)
    assert "Culling:" in summary and "White balance tiers" in summary


def test_llm_layer_is_readonly():
    assert assert_readonly() is True
