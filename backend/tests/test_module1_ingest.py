"""Module 1 tests — job model persistence, clustering, provider chain."""
from __future__ import annotations

from pathlib import Path

from app.config import SETTINGS
from app.ingest.clustering import cluster_frames, lighting_fingerprint
from app.ingest.job_model import Job, JobState
from app.providers import PROVIDER_PRIORITY, available_providers
from tests.synth import synth_frames


def test_provider_chain_order_and_cpu_terminal():
    # Priority order is exactly TensorRT -> CUDA -> DirectML -> CoreML -> CPU.
    assert PROVIDER_PRIORITY == [
        "TensorrtExecutionProvider", "CUDAExecutionProvider",
        "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider",
    ]
    chain = available_providers()
    assert chain[-1] == "CPUExecutionProvider"  # CPU always terminal


def test_clustering_separates_lighting_sessions(tmp_path: Path):
    frames = synth_frames(tmp_path / "prev", n=24, clusters=3)
    n = cluster_frames(frames, SETTINGS.cluster)
    assert n >= 3, f"expected >=3 lighting clusters, got {n}"
    # Fingerprints must be computable from previews.
    assert lighting_fingerprint(frames[0].preview_path) is not None


def test_job_roundtrip_persistence(tmp_path: Path):
    frames = synth_frames(tmp_path / "prev", n=6, clusters=2)
    cluster_frames(frames, SETTINGS.cluster)
    job = Job(name="wedding-smith", source_folder=str(tmp_path))
    job.frames = frames
    job.state = JobState.INGESTED.value
    job.save()

    loaded = Job.load(job.id)
    assert loaded.name == "wedding-smith"
    assert len(loaded.frames) == 6
    assert loaded.frames[0].wb.color_temp_as_shot is not None
    assert loaded.frames[0].cluster_id is not None
