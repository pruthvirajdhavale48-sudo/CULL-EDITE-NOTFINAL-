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
    """37 ms/photo x 7,629 = ~4.7 min parked on 'Clustering lighting sessions' at 100%."""
    import inspect
    from app.ingest import clustering
    src = inspect.getsource(clustering.cluster_frames)
    assert "ThreadPoolExecutor" in src
    assert "zip(ordered, vals)" in src, "results must stay aligned to frame order"
