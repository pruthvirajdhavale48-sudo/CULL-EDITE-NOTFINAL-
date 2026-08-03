"""The grid must fill fast, and never at the cost of what culling analyses.

A full Smart Preview decode is ~156 ms/photo, so a 7,600-photo shoot left the photographer
staring at an empty grid for ~10 minutes. The DNGs also carry a small embedded JPEG that
exiftool rips in BULK at ~20 ms/photo (the 477 ms a single call costs is process spawn, not
extraction). So ingest runs two passes: fast 256px thumbs to fill the grid, then the real
decode which REPLACES them before any culling reads a preview.
"""
from __future__ import annotations

import inspect

from app.ingest import service
from app.ingest.smart_preview_source import THUMB_BATCH, extract_thumbs_batch


def test_thumbs_are_extracted_in_bulk_not_one_call_per_photo():
    """Batching is the whole point — per-file calls are SLOWER than a full decode."""
    assert THUMB_BATCH >= 50
    src = inspect.getsource(extract_thumbs_batch)
    assert "THUMB_BATCH" in src and "-w" in src, "must batch and write per-file outputs"


def test_a_thumbnail_failure_never_fails_the_import(tmp_path):
    """Unreadable files must simply be absent from the result, not raise."""
    bad = tmp_path / "not-a-dng.dng"
    bad.write_bytes(b"garbage")
    out = extract_thumbs_batch([bad], tmp_path / "thumbs")
    assert isinstance(out, dict)          # no exception; likely empty


def test_ingest_runs_the_fast_pass_then_replaces_it():
    src = inspect.getsource(service._ingest_smart_previews)
    assert "extract_thumbs_batch" in src, "fast pass must run"
    # The grid is saved as soon as thumbs exist...
    assert "quick_by_idx" in src
    # ...and the slow decode must take precedence over the thumbnail for each frame.
    assert "results[k] or quick_by_idx.get(k)" in src, \
        "the full decode must REPLACE the thumbnail, never the other way round"


def test_only_full_previews_survive_for_culling():
    """A 256px thumb is good enough to SEE and never good enough to judge — the final
    frame list keeps only frames whose full decode produced a preview."""
    src = inspect.getsource(service._ingest_smart_previews)
    assert "if r and r.preview_path" in src


def test_the_fast_pass_is_chunked_so_photos_appear_early():
    """Regression: ripping ALL thumbs before the first save left the photographer on an
    empty 0% screen for ~2.5 min on a 7,600-photo shoot — worse than the slow decode it
    replaced. The pass must save and report progress per chunk."""
    src = inspect.getsource(service._ingest_smart_previews)
    fast = src.split("FAST PASS")[1].split("results:")[0]
    # Chunk boundaries are THUMB_BATCH-sized; the chunks themselves now run in parallel
    # (ThreadPoolExecutor + as_completed), so this asserts the boundaries, not a for-loop.
    assert "range(0, total, THUMB_BATCH)" in fast, "must iterate in chunks"
    assert "as_completed" in fast, "chunks must run in parallel, not one at a time"
    assert fast.count("job.save()") >= 1 and "Preparing thumbnails" in fast
    # the save must happen INSIDE the chunk loop, not once after it
    assert fast.index("job.save()") < fast.rindex("Preparing thumbnails"), \
        "frames must be saved per chunk so the grid fills as it goes"
