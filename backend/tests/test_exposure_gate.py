"""The exposure gate rejects only frames with NO picture in them.

Regression from Kitty's 50th (5,715 frames): the gate counted clipped pixels
(blown >= 0.35 or black >= 0.45) and binned 374 good photos — group shots against
an overcast sky, snow, white boats, and a venue interior whose blown windows and
dark corners are the photograph. Their MEDIAN frame was 51% ordinary mid-tone
detail and their median contrast was HIGHER than the frames that were kept.
"""
import numpy as np
import pytest

from app.culling import genre as G
from app.culling.detectors import _exposure_ok

WEDDING = G.get("wedding")


def _photo(rng, mean=110, sd=30):
    return rng.normal(mean, sd, (256, 256)).clip(0, 255).astype(np.float32)


def test_a_moody_dark_interior_is_kept():
    """7F6A2250: a restaurant at night, 67% of the frame near-black. The darkness is
    the point, and the tables, windows and fairy lights are all still there."""
    rng = np.random.default_rng(0)
    f = _photo(rng, mean=1.5, sd=1.2)      # crushed background
    f[110:200, :] = _photo(rng, mean=95, sd=45)[110:200, :]   # the lit room
    assert float((f < 4).mean()) > 0.4, "fixture must really be mostly black"
    assert _exposure_ok(f, WEDDING) is True


def test_a_bright_backlit_frame_is_kept():
    """7F6A2273: a portrait against a bright window, 41% of pixels at maximum."""
    rng = np.random.default_rng(1)
    f = _photo(rng, mean=120, sd=40)
    f[:, :110] = 255.0                     # ~43% blown window
    assert float((f > 250).mean()) > 0.35, "fixture must really be mostly blown"
    assert _exposure_ok(f, WEDDING) is True


def test_snow_and_overcast_sky_are_kept():
    rng = np.random.default_rng(2)
    f = _photo(rng, mean=100, sd=35)
    f[:90, :] = 252.0                      # blown overcast sky
    f[190:, :] = 250.0                     # snow
    assert _exposure_ok(f, WEDDING) is True


@pytest.mark.parametrize("frame,label", [
    (np.zeros((256, 256), np.float32), "lens cap"),
    (np.full((256, 256), 255.0, np.float32), "total whiteout"),
])
def test_frames_with_no_picture_are_still_rejected(frame, label):
    assert _exposure_ok(frame, WEDDING) is False, label


def test_a_near_black_misfire_is_rejected():
    """The 5 frames the new gate rejected across the whole real shoot looked like this."""
    rng = np.random.default_rng(3)
    assert _exposure_ok(_photo(rng, mean=1.0, sd=0.8), WEDDING) is False


def test_clipping_alone_never_rejects():
    """The core contract. Any amount of pure white or pure black is fine so long as the
    rest of the frame is a photograph — that is what the old rule got wrong."""
    rng = np.random.default_rng(4)
    for blown in (0.4, 0.6, 0.8):
        f = _photo(rng)
        f[: int(256 * blown), :] = 255.0
        assert _exposure_ok(f, WEDDING) is True, f"blown={blown}"
    for black in (0.5, 0.7, 0.9):
        f = _photo(rng)
        f[: int(256 * black), :] = 0.0
        assert _exposure_ok(f, WEDDING) is True, f"black={black}"
