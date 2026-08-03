"""Decoded Smart Previews are cached ACROSS jobs.

Decoding costs ~280 ms/photo and is CPU-bound (measured: more workers don't help), so
re-culling the same folders used to pay the entire bill again. The decoded JPEG depends
only on the source file, so it is cached by path+mtime+size — and a source that CHANGES
must miss, or a stale preview would be served forever.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from app.ingest import service


def _src(tmp_path, name="sp.dng", data=b"x" * 1000):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _decoded(tmp_path, name="out.jpg"):
    p = tmp_path / name
    p.write_bytes(b"JPEGDATA")
    return p


def test_miss_then_hit(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "PREVIEW_CACHE_DIR", tmp_path / "cache")
    src, dec = _src(tmp_path), _decoded(tmp_path)
    assert service._preview_cache_get(str(src)) is None      # cold
    service._preview_cache_put(str(src), dec)
    hit = service._preview_cache_get(str(src))
    assert hit is not None and hit.read_bytes() == b"JPEGDATA"


def test_a_changed_source_misses(tmp_path, monkeypatch):
    """Different mtime/size => different key => never serve a stale preview."""
    monkeypatch.setattr(service, "PREVIEW_CACHE_DIR", tmp_path / "cache")
    src, dec = _src(tmp_path), _decoded(tmp_path)
    service._preview_cache_put(str(src), dec)
    assert service._preview_cache_get(str(src)) is not None

    time.sleep(1.1)                       # mtime has 1s resolution in the key
    src.write_bytes(b"y" * 2000)          # source edited
    assert service._preview_cache_get(str(src)) is None


def test_missing_source_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "PREVIEW_CACHE_DIR", tmp_path / "cache")
    assert service._preview_cache_get(str(tmp_path / "nope.dng")) is None


def test_prune_evicts_when_over_cap(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(service, "PREVIEW_CACHE_DIR", cache)
    monkeypatch.setattr(service, "PREVIEW_CACHE_MAX_BYTES", 3000)
    for i in range(6):                    # 6 x 1000 bytes = 6000, over the 3000 cap
        f = cache / f"{i}.jpg"
        f.write_bytes(b"z" * 1000)
        os.utime(f, (1000 + i, 1000 + i))  # ascending atime => 0 is oldest
    service._preview_cache_prune()
    left = sorted(p.name for p in cache.glob("*.jpg"))
    assert sum(p.stat().st_size for p in cache.glob("*.jpg")) <= 3000
    assert "0.jpg" not in left, "least-recently-used must be evicted first"


def test_a_cache_failure_never_breaks_an_import(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "PREVIEW_CACHE_DIR", Path("/proc/definitely/not/writable"))
    service._preview_cache_put(str(_src(tmp_path)), _decoded(tmp_path))   # must not raise
    service._preview_cache_prune()                                        # must not raise
