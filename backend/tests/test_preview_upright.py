"""Smart Previews must be stood UPRIGHT before the pipeline sees them.

Measured on real catalogs: 18 of 20 Smart Previews decode with EXIF orientation 6 — lying
on their side. The ingest used to assert `orientation=1` ("already upright"), so a
vertically-shot photo was analysed rotated 90 degrees. That is not just cosmetic: sideways
frames cost 3 of every 4 faces on vertical photos, so blink/expression/composition were all
being read off a rotated image.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from app.ingest import exif


def _sideways_jpeg(p: Path) -> None:
    """A landscape JPEG tagged orientation=6 — i.e. a portrait photo lying on its side."""
    im = Image.new("RGB", (400, 200), "gray")
    ex = im.getexif()
    ex[274] = 6
    im.save(p, "JPEG", exif=ex, quality=90)


def test_stand_upright_rotates_a_sideways_preview(tmp_path):
    p = tmp_path / "sideways.jpg"
    _sideways_jpeg(p)
    with Image.open(p) as im:
        assert im.size == (400, 200) and im.getexif().get(274) == 6

    exif._stand_upright(p)

    with Image.open(p) as im:
        assert im.size == (200, 400), "a portrait photo must end up portrait"
        assert ImageOps.exif_transpose(im).size == im.size, "no rotation should remain"


def test_an_already_upright_preview_is_untouched(tmp_path):
    p = tmp_path / "upright.jpg"
    Image.new("RGB", (400, 200), "gray").save(p, "JPEG", quality=90)
    before = p.read_bytes()
    exif._stand_upright(p)
    assert p.read_bytes() == before, "an upright preview must not be re-encoded"


def test_cull_jobs_skip_the_extra_wb_subprocess():
    """WB costs a second exiftool call per photo (~94 ms) and culling never reads it —
    a cull job's sidecar can't write WB anyway (resolved_temp is None)."""
    import inspect
    from app.ingest import service
    src = inspect.getsource(service._ingest_smart_previews)
    assert 'job.kind != "cull"' in src, "cull jobs must not pay for WB extraction"


def test_fast_thumbnails_are_uprighted_too():
    """The fast grid pass rips the DNG's embedded JPEG, which comes out in SENSOR
    orientation with its EXIF tag STRIPPED — so exif_transpose cannot save it and the grid
    showed vertical shots on their side. Orientation must be read from the SOURCE DNG."""
    import inspect
    from app.ingest import smart_preview_source as sps
    src = inspect.getsource(sps.extract_thumbs_batch)
    assert "_upright_thumbs" in src, "extracted thumbs must be stood upright"
    up = inspect.getsource(sps._upright_thumbs)
    assert "-Orientation#" in up, "orientation must come from the source DNG, not the thumb"
    assert sps._ORIENT_OPS[6] == "ROTATE_270" and sps._ORIENT_OPS[8] == "ROTATE_90"


def test_clustering_fingerprints_run_in_parallel():
    """37 ms/photo x 7,629 = ~4.7 min parked on 'Clustering lighting sessions' at 100%.

    Fixed further: fingerprints now stream through as_completed() so progress_cb can
    report incrementally (not just once, before the scan starts); alignment is by
    frame identity (`id(f)`), not completion order, so it survives that reordering.
    """
    import inspect
    from app.ingest import clustering
    src = inspect.getsource(clustering.cluster_frames)
    assert "ThreadPoolExecutor" in src
    assert "fps[id(f)]" in src, "results must stay aligned to frame identity"
    assert "progress_cb" in src, "must be able to report progress during the scan"


def test_clustering_reuses_the_tuned_ingest_worker_count():
    """clustering.py used to duplicate service.py's worker-count formula with a stale,
    smaller fallback (capped at 8) — so when ingest's WORKERS was tuned up (20), the
    clustering fingerprint scan silently kept using the old cap. Must import the same
    WORKERS constant, not recompute its own copy."""
    import inspect
    from app.ingest import clustering
    src = inspect.getsource(clustering.cluster_frames)
    assert "from .service import WORKERS" in src
    assert "min(8, max(2," not in src, "must not keep its own stale worker-count formula"


def test_cluster_frames_reports_progress_during_the_scan(monkeypatch, tmp_path):
    """A progress_cb must fire more than once across a scan, not just once up front —
    that single up-front call is what left the bar parked at 100% for a full minute."""
    from app.config import ClusterConfig
    from app.ingest import clustering
    from app.ingest.job_model import Frame

    def fake_fingerprint(path):
        return [1.0] * 24

    monkeypatch.setattr(clustering, "lighting_fingerprint", fake_fingerprint)

    frames = [
        Frame(raw_path=f"/x/{i}.dng", basename=f"{i}.dng", preview_path=f"/x/{i}.jpg",
              capture_epoch=float(i))
        for i in range(120)
    ]
    calls = []
    clustering.cluster_frames(frames, ClusterConfig(), progress_cb=lambda d, n: calls.append((d, n)))
    assert len(calls) >= 2, "progress must update more than once across the scan"
    assert calls[-1][0] == calls[-1][1] == 120, "must finish at done == total"
