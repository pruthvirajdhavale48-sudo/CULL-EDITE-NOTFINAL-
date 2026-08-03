"""Unit tests for the portrait-retouch engine. Run: python -m pytest retouch/tests -q
or standalone: python retouch/tests/test_retouch.py

The tests avoid depending on the heavy models where possible (they exercise the CV algorithms,
I/O, config and quality logic directly) so they pass on any machine, offline.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from retouch import RetouchConfig, load_image, save_image                    # noqa: E402
from retouch.config import PRESETS                                           # noqa: E402
from retouch import blemish_detector, dodge_burn, quality, skin_smoothing     # noqa: E402
from retouch.face_parser import Parsing                                       # noqa: E402


def _skin_patch(h=256, w=256):
    """A synthetic skin-tone patch with pore-like texture + a small dark blemish + a big mole."""
    rng = np.random.RandomState(0)
    base = np.zeros((h, w, 3), np.float32)
    base[..., 0], base[..., 1], base[..., 2] = 205, 150, 120                 # skin tone
    base += rng.randn(h, w, 3) * 5                                            # pore texture
    img = np.clip(base, 0, 255).astype(np.uint8)
    import cv2
    cv2.circle(img, (80, 80), 4, (185, 70, 70), -1)                          # small RED blemish (acne)
    cv2.circle(img, (180, 180), 6, (70, 58, 52), -1)                         # neutral dark MOLE
    skin = np.ones((h, w), bool)
    return img, skin


def test_presets_exist():
    for k in ("low", "medium", "high", "natural", "professional"):
        assert k in PRESETS
        assert 0 <= PRESETS[k].texture_preserve <= 1


def test_config_from_preset():
    cfg = RetouchConfig(strength="professional")
    assert cfg.params.dodge_burn == PRESETS["professional"].dodge_burn


def test_skin_only_excludes_features():
    h = w = 64
    masks = {k: np.zeros((h, w), bool) for k in
             ("skin", "eyes", "eyebrows", "mouth", "hair", "ears", "nose", "neck")}
    masks["skin"][:] = True
    masks["eyes"][10:20, 10:20] = True
    masks["hair"][:5, :] = True
    p = Parsing(masks=masks, label_map=np.ones((h, w), np.int32))
    skin = p.skin_only()
    assert not skin[15, 15]            # eye excluded
    assert not skin[2, 2]             # hair excluded
    assert skin[40, 40]              # plain skin kept


def test_smoothing_preserves_texture():
    img, skin = _skin_patch()
    out = skin_smoothing.apply(img, skin, PRESETS["high"].__class__(**vars(PRESETS["high"])))
    rep = quality.measure(img, out, skin)
    assert rep.texture_ratio >= 0.5, f"texture collapsed: {rep.texture_ratio}"
    assert out.shape == img.shape and out.dtype == np.uint8


def test_blemish_protects_mole_removes_spot():
    img, skin = _skin_patch()
    remove, protected = blemish_detector.detect(img, skin, PRESETS["medium"])
    # the RED blemish is removed; the NEUTRAL mole is not (redness is what separates them)
    assert remove[78:83, 78:83].any(), "small red blemish should be detected for removal"
    assert not remove[177:184, 177:184].any(), "neutral mole must NOT be removed"


def test_dodge_burn_confined_and_stable():
    img, skin = _skin_patch()
    out = dodge_burn.apply(img, skin, PRESETS["high"])
    assert out.shape == img.shape
    assert np.abs(out.astype(int) - img.astype(int)).mean() < 40   # gentle, not destructive


def test_quality_autoreduce_rescues_plastic():
    img, skin = _skin_patch()
    import cv2
    plastic = cv2.GaussianBlur(img, (0, 0), 6)                     # deliberately over-smoothed
    fixed, factor, rep = quality.auto_reduce(img, plastic, skin)
    assert factor < 1.0                                            # it backed off
    assert quality.measure(img, fixed, skin).texture_ratio > quality.measure(img, plastic, skin).texture_ratio


def test_16bit_roundtrip_preserves_resolution():
    img16 = (np.random.rand(120, 200, 3) * 65535).astype(np.uint16)
    with tempfile.TemporaryDirectory() as d:
        import tifffile
        src = Path(d) / "in.tiff"
        tifffile.imwrite(str(src), img16, photometric="rgb")
        rgb01, meta = load_image(str(src))
        assert meta["bits"] == 16 and rgb01.shape == (120, 200, 3)
        out = Path(d) / "out.tiff"
        save_image(rgb01, str(out), "tiff", 16, meta)
        back = tifffile.imread(str(out))
        assert back.dtype == np.uint16 and back.shape == (120, 200, 3)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS {fn.__name__}")
            passed += 1
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} tests passed")
    sys.exit(0 if passed == len(fns) else 1)
