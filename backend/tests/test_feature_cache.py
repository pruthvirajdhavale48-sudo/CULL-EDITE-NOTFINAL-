"""The decode cache turns an 80-minute WB experiment into seconds, so it has to be
exactly right: a cache that serves a stale or wrong vector is worse than no cache, because
every downstream measurement silently inherits the error.
"""
import numpy as np
import pytest

from app.training import feature_cache as FC


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(FC, "CACHE_DIR", tmp_path / "fc")
    return FC.FeatureCache("t")


def _touch(p, body=b"x"):
    p.write_bytes(body)
    return str(p)


def test_round_trips_through_disk(tmp_path, cache, monkeypatch):
    """THE regression: `np.savez` APPENDS '.npz' when the filename lacks it, so writing to
    a '.npz.tmp' target produced '.npz.tmp.npz' and the rename failed on a file that never
    existed — the cache reported itself enabled and stored nothing (measured: 0 hits, and
    a 'warm' run was exactly as slow as cold)."""
    f = _touch(tmp_path / "a.dng")
    feats = np.arange(48, dtype=np.float32)
    cache.put(f, feats, {"anchor": [4762.0, 7.5]})
    cache.flush()
    assert cache.path.is_file(), "nothing was written to disk"

    monkeypatch.setattr(FC, "CACHE_DIR", cache.path.parent)
    fresh = FC.FeatureCache("t")
    got = fresh.get(f)
    assert got is not None, "a flushed entry did not survive a reload"
    arr, meta = got
    assert np.array_equal(arr, feats)
    assert meta["anchor"] == [4762.0, 7.5]


def test_a_changed_preview_invalidates_its_entry(tmp_path, cache):
    """Keyed on path+mtime+size, so re-exporting a Smart Preview can't serve old pixels."""
    p = tmp_path / "b.dng"
    f = _touch(p, b"one")
    cache.put(f, np.zeros(48, np.float32), {})
    assert cache.get(f) is not None
    _touch(p, b"a longer body, different size")
    assert cache.get(f) is None


def test_bumping_the_extractor_version_invalidates_everything(tmp_path, cache, monkeypatch):
    """If `extract_features` changes what it computes, mixing old and new vectors in one
    fit would corrupt the model silently. The version is part of the key."""
    f = _touch(tmp_path / "c.dng")
    cache.put(f, np.zeros(48, np.float32), {})
    assert cache.get(f) is not None
    monkeypatch.setattr(FC, "EXTRACTOR_VERSION", FC.EXTRACTOR_VERSION + 1)
    assert cache.get(f) is None


def test_a_half_written_entry_is_a_miss_not_a_guess(tmp_path, cache):
    """Features without metadata must not be reconstructed from a default anchor — that
    is how a 5500 K fallback would sneak back in."""
    f = _touch(tmp_path / "d.dng")
    k = FC._key(f)
    cache._feats[k] = np.zeros(48, np.float32)      # metadata deliberately absent
    assert cache.get(f) is None


def test_a_missing_file_is_never_cached(tmp_path, cache):
    assert cache.get("/definitely/not/here.dng") is None
    cache.put("/definitely/not/here.dng", np.zeros(48, np.float32), {})
    assert len(cache) == 0


def test_a_corrupt_cache_starts_empty_instead_of_raising(tmp_path, monkeypatch):
    """A bad cache must never take training down with it."""
    d = tmp_path / "fc"
    d.mkdir()
    (d / "t.npz").write_bytes(b"not an npz at all")
    monkeypatch.setattr(FC, "CACHE_DIR", d)
    c = FC.FeatureCache("t")
    assert len(c) == 0


def test_flush_is_a_no_op_when_nothing_changed(tmp_path, cache):
    """Writing per sample would dominate the cost this cache exists to remove."""
    cache.flush()
    assert not cache.path.exists()


def test_the_cache_can_be_disabled(monkeypatch):
    """An escape hatch for when extract_features changes without a version bump."""
    from app.training.admin_train import _open_feature_cache
    monkeypatch.setenv("CULLEDIT_FEATURE_CACHE", "0")
    assert _open_feature_cache() is None
