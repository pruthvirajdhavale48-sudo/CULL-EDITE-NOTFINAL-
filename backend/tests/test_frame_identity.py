"""A frame's identity is its uid, never its basename.

A camera's file counter wraps, so basenames repeat across cards. The real catalog here
has 3,029 duplicate basename groups and one 5,715-frame job had 1,122 — enough that the
preview index collapsed duplicates (last wins) while the bucket endpoint took the FIRST
match, so the photographer could be looking at one photo and mark a different one.
"""
import inspect
import re
from pathlib import Path

from app.ingest import router
from app.ingest.job_model import Frame

REVIEW = (Path(__file__).resolve().parents[2]
          / "frontend" / "src" / "pages" / "CullingReview.jsx")


def test_same_basename_different_path_gets_a_different_uid():
    a = Frame(raw_path="/shoot/Day 3/7F6A2250.CR3", basename="7F6A2250", orientation=1)
    b = Frame(raw_path="/shoot/Day 6/7F6A2250.CR3", basename="7F6A2250", orientation=1)
    assert a.uid != b.uid
    assert a.uid == Frame(raw_path=a.raw_path, basename="anything", orientation=1).uid


def test_uid_survives_a_save_load_roundtrip():
    f = Frame(raw_path="/shoot/x/7F6A0001.CR3", basename="7F6A0001", orientation=1)
    assert Frame.from_dict(f.to_dict()).uid == f.uid


def test_the_preview_index_is_keyed_by_uid():
    src = inspect.getsource(router._preview_meta)
    assert "idx[f.uid]" in src
    # basename may only ever be a FALLBACK, never overwrite a uid entry
    assert "setdefault(f.basename" in src


def test_the_bucket_endpoint_resolves_uid_first():
    src = inspect.getsource(router.api_set_bucket)
    assert src.index("f.uid == basename") < src.index("f.basename == basename")


def test_the_review_screen_never_uses_basename_as_identity():
    """THE regression: `cur` is compared with fid(f) but three setCur calls still passed
    `.basename`, so findIndex was permanently -1 — the cursor stuck on the first photo and
    the arrow keys stopped moving. Identity flows through fid(); basename is display only.
    """
    src = REVIEW.read_text()
    # Line-scoped on purpose: a regex spanning newlines picks up an unrelated
    # `alt={f.basename}` further down and reports a false positive.
    bad = [ln.strip() for ln in src.splitlines()
           if "setCur(" in ln and ".basename" in ln]
    assert not bad, f"setCur must use fid(), not basename: {bad}"

    for pattern in (r"\.basename\s*===\s*cur", r"cur\s*===\s*[\w.]*\.basename",
                    r"framePreviewUrl\([^)]*\.basename"):
        assert not re.search(pattern, src), f"basename used as identity: {pattern}"
