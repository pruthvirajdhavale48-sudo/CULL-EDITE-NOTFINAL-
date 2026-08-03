"""The develop-settings regexes must not match the LOCAL-adjustment sliders.

THE BUG THIS PINS — the single worst defect found in the WB stack. Lightroom's develop
settings carry both the global sliders and their local-adjustment twins:

    LocalTemperature = 0,        <- local adjustments; 0 unless a mask was used
    LocalTint = 0,
    Temperature = 5901,          <- what the photographer actually chose
    Tint = 7,

`Local*` sorts BEFORE the real key, so a regex without a word boundary finds the LOCAL one
first. `_KEYS["temperature"]` had no \\b, so over 8,000 of the photographer's own
hand-edited photos it returned **0 on 99.7% of them** (20 distinct values, median 0).
With \\b: 3,011 distinct values, median 4610 K, range 2000-50000.

**The white-balance model was trained on Temperature = 0 for every example.** That is why
its predictions were useless and why `MODEL_WEIGHT` had to be forced to 0 to stop it making
WB worse than simply reading the camera. `tint` already had \\b — which is exactly why tint
learned something and temperature never could.
"""
from __future__ import annotations

import pytest

from app.training.lrcat import _KEYS

# A faithful slice of a real Adobe_imageDevelopSettings blob, in Lightroom's own ordering.
REAL = """s = {
    LocalExposure2012 = 0,
    LocalSaturation = 0,
    LocalShadows2012 = 0,
    LocalTemperature = 0,
    LocalTint = 0,
    LocalWhites2012 = 0,
    Exposure2012 = 0.35,
    Temperature = 5901,
    Tint = 7,
    WhiteBalance = "Custom",
}"""


def _read(key):
    m = _KEYS[key].search(REAL)
    return float(m.group(1)) if m else None


def test_temperature_is_the_global_slider_not_the_local_one():
    """The shipped bug: this returned 0 (LocalTemperature) on 99.7% of real photos."""
    assert _read("temperature") == 5901, (
        "the regex matched LocalTemperature — every training example's temperature "
        "collapses to 0 and the WB model learns nothing")


def test_tint_is_the_global_slider():
    assert _read("tint") == 7


def test_exposure_is_the_global_slider():
    assert _read("exposure") == 0.35


@pytest.mark.parametrize("key,local_name", [
    ("temperature", "LocalTemperature"),
    ("tint", "LocalTint"),
    ("exposure", "LocalExposure2012"),
])
def test_no_key_can_match_its_local_twin_even_when_alone(key, local_name):
    """The decisive property: given ONLY the local key, the regex must find NOTHING —
    not zero. A zero is indistinguishable from a real choice downstream."""
    only_local = f"s = {{\n    {local_name} = 0,\n}}"
    assert _KEYS[key].search(only_local) is None, (
        f"{key} matched {local_name}; it will silently read 0 as the photographer's value")


def test_every_local_key_in_a_real_catalog_is_immune():
    """All the Local* keys that actually occur in the photographer's catalogs."""
    for local_name in ("LocalTemperature", "LocalTint", "LocalExposure2012",
                       "LocalSaturation", "LocalShadows2012", "LocalWhites2012",
                       "LocalTexture", "LocalSharpness", "LocalMoire",
                       "LocalToningHue", "LocalToningSaturation"):
        blob = f"s = {{ {local_name} = 42, }}"
        for key in _KEYS:
            m = _KEYS[key].search(blob)
            assert m is None or float(m.group(1)) != 42, \
                f"{key} matched {local_name}"
