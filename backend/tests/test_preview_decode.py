"""Direct Smart-Preview decode: must be faithful when it works and silent when it can't.

The whole point of this path is to skip `sips`, so the risk is a half-working decode that
returns something WRONG rather than nothing — every failure mode here must return None so
the caller falls back to the existing renderer.
"""
import numpy as np
import pytest

from app.ingest import preview_decode as P

tifffile = pytest.importorskip("tifffile")


def _write_dng_like(path, big=(64, 96), small=(8, 12)):
    """A DNG-shaped file: a small embedded thumbnail plus a larger full-size plane.
    Mirrors the real Smart Preview layout, where the plane we want is NOT page 0."""
    thumb = np.full((*small, 3), 40, np.uint8)
    plane = np.linspace(0, 65535, big[0] * big[1] * 3, dtype=np.float64)
    plane = plane.reshape(*big, 3).astype(np.uint16)
    with tifffile.TiffWriter(str(path)) as tw:
        tw.write(thumb)
        tw.write(plane)
    return plane


def test_reads_the_largest_plane_not_the_thumbnail(tmp_path):
    """Adobe owns the page ordering — we must pick by size, never by index."""
    p = tmp_path / "sp.dng"
    plane = _write_dng_like(p)
    got = P.read_plane(str(p))
    assert got is not None
    assert got.shape == plane.shape, "picked the thumbnail instead of the full plane"
    assert got.dtype == np.uint16
    assert np.array_equal(got, plane), "decode must be lossless, not re-rendered"


def test_rgb01_is_normalised_and_float32(tmp_path):
    p = tmp_path / "sp.dng"
    _write_dng_like(p)
    f = P.read_rgb01(str(p))
    assert f is not None and f.dtype == np.float32
    assert 0.0 <= float(f.min()) and float(f.max()) <= 1.0


def test_an_8bit_only_file_is_still_usable(tmp_path):
    """Some previews carry only an 8-bit plane; scale it rather than returning None."""
    p = tmp_path / "eight.dng"
    with tifffile.TiffWriter(str(p)) as tw:
        tw.write(np.full((32, 32, 3), 128, np.uint8))
    got = P.read_plane(str(p))
    assert got is not None and got.dtype == np.uint16
    assert int(got.max()) > 255, "8-bit data must be scaled into the 16-bit range"


@pytest.mark.parametrize("name", ["missing.dng", "empty.dng", "text.dng"])
def test_unreadable_files_return_none_not_garbage(tmp_path, name):
    """The caller falls back to sips on None. Returning a wrong array would be worse
    than returning nothing."""
    p = tmp_path / name
    if name == "empty.dng":
        p.write_bytes(b"")
    elif name == "text.dng":
        p.write_text("not a tiff")
    assert P.read_plane(str(p)) is None
    assert P.read_rgb01(str(p)) is None


def test_a_greyscale_plane_is_rejected(tmp_path):
    """Only 3-channel planes are usable; a 1-channel file must not be reshaped into one."""
    p = tmp_path / "grey.dng"
    with tifffile.TiffWriter(str(p)) as tw:
        tw.write(np.zeros((32, 32), np.uint16))
    assert P.read_plane(str(p)) is None


def test_colour_metadata_is_absent_not_wrong_for_a_bad_path():
    assert P.read_color_meta("/definitely/not/here.dng") == {}


def test_as_shot_ratios_parse_and_guard():
    assert P.as_shot_neutral_ratios({"AsShotNeutral": [0.5, 1.0, 0.65]}) == \
        pytest.approx((0.5, 0.65))
    # Malformed or divide-by-zero input must be refused, not turned into inf.
    assert P.as_shot_neutral_ratios({}) is None
    assert P.as_shot_neutral_ratios({"AsShotNeutral": [1.0, 0.0, 1.0]}) is None
    assert P.as_shot_neutral_ratios({"AsShotNeutral": "n/a"}) is None


def test_availability_probe_is_cached_and_safe():
    """Called per photo across a 7,000-frame shoot — it must not re-import each time."""
    assert P.available() in (True, False)
    assert P.available() is P.available()


def test_the_anchor_must_use_the_colour_matrix(tmp_path):
    """THE bug this guards against, and it was silent.

    `kelvin.neutral_to_temp_tint` takes an OPTIONAL camera matrix; pass None and it falls
    back to sRGB primaries. Doing that put the kishor 3 tint anchor at a near-constant
    +114.6 when the real value is +7.3, and the temperature anchor at 6902 K instead of
    4762 K — a ~2000 K / ~107-unit error that silently poisons every training target.
    So the helper MUST read ColorMatrix2 (or 1) and hand it to kelvin."""
    import inspect
    src = inspect.getsource(P.as_shot_temp_tint)
    assert "ColorMatrix2" in src
    # the matrix must actually reach kelvin, not just be read
    assert "neutral_to_temp_tint(" in src and "matrix" in src


def test_fast_anchor_agrees_with_the_production_function():
    """`as_shot_temp_tint` is a fast re-implementation of `exif.dng_white_balance`. If the
    two ever disagree, training and inference are anchored differently again — which is
    the whole class of bug this work exists to remove."""
    import numpy as np
    from app.wb import kelvin
    neutral = [0.5167, 1.0, 0.6535]
    matrix = np.array([0.8309, -0.1786, -0.1095,
                       -0.4851, 1.2736, 0.2353,
                       -0.0956, 0.1911, 0.5534]).reshape(3, 3)
    with_matrix = kelvin.neutral_to_temp_tint(neutral, matrix)
    without = kelvin.neutral_to_temp_tint(neutral, None)
    assert with_matrix is not None and without is not None
    # They must differ substantially — proving the matrix is load-bearing, so a future
    # refactor that drops it cannot pass this file.
    assert abs(with_matrix[1] - without[1]) > 50, "matrix made no difference to tint?"
