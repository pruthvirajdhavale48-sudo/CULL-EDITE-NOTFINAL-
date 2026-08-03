"""Tests for full-recipe editing, richer culling signals, and encoder registry."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from app import model_zoo
from app.culling.detectors import FrameSignals, _quality_score
from app.delivery.xmp import build_xmp
from app.ingest.job_model import Frame, WBAsShot
from app.training.develop_params import ABSOLUTE_PARAMS, TARGET_NAMES, format_param, BY_NAME
from app.training.encoders import active_encoder, encode_array
from app.training.lrcat import read_catalog
from app.training.predict import StylePredictor
from app.training.train import train
from tests.synth import make_fake_lrcat, synth_style_samples


def test_catalog_parses_all_sliders(tmp_path: Path):
    rec = read_catalog(str(make_fake_lrcat(tmp_path / "c.lrcat")))[0]
    for name in ("contrast", "highlights", "shadows", "whites", "blacks",
                 "texture", "clarity", "dehaze", "vibrance", "saturation"):
        assert name in rec.develop, f"missing slider {name}"
    assert rec.develop["contrast"] == 15.0
    assert rec.develop["highlights"] == -30.0


def test_train_learns_multiple_sliders_beats_baseline():
    stats = train(synth_style_samples(12, 22), val_frac=0.25)
    assert stats["beats_baseline"] is True
    imp = dict(zip(stats["targets"], stats["improvement_pct"]))
    # WB + several creative sliders should improve over the zero baseline.
    assert imp["temp_delta"] > 5 and imp["exposure"] > 5
    assert imp["contrast"] > 5 and imp["vibrance"] > 5


def test_xmp_writes_every_predicted_slider(tmp_path: Path):
    (tmp_path / "IMG.CR3").write_bytes(b"x")
    p = StylePredictor()
    pred = p.predict_from_features(synth_style_samples(1, 1)[0].features)
    f = Frame(raw_path=str(tmp_path / "IMG.CR3"), basename="IMG",
              wb=WBAsShot(color_temp_as_shot=5500))
    f.bucket = "Selected"; f.resolved_temp = 5600; f.resolved_tint = 4; f.resolved_exposure = 0.3
    f.develop = {n: round(v, 1) for n, v in pred.absolute_sliders().items()}
    xmp = build_xmp(f)
    # WB invariant preserved
    assert 'crs:WhiteBalance="Custom"' in xmp
    # every learned absolute slider present with a well-formed value
    keys = set(re.findall(r'crs:(\w+)=', xmp))
    for param in ABSOLUTE_PARAMS:
        if param.name in f.develop:
            assert param.crs in keys, f"{param.crs} not written"


def test_slider_formatting_signed_integers():
    assert format_param(BY_NAME["contrast"], 12.4) == "+12"
    assert format_param(BY_NAME["blacks"], -8.6) == "-9"
    assert format_param(BY_NAME["exposure"], 0.5) == "+0.50"


def test_composition_and_expression_fold_into_quality():
    # Same sharpness/exposure: better composition => higher quality score.
    lo = _quality_score(80.0, True, False, True, composition=0.1, expression=0.5)
    hi = _quality_score(80.0, True, False, True, composition=0.95, expression=0.5)
    assert hi > lo
    # blink still fails hard regardless of great composition
    blinked = _quality_score(80.0, True, True, True, composition=0.95, expression=0.9)
    assert blinked < 0.5


def test_encoder_registry_and_fallback(monkeypatch):
    # New encoders/models are registered in the single model_zoo.
    for name in ("dinov2", "siglip2", "yolo", "sam2", "horizon", "composition",
                 "eye_state", "face_quality", "diffusion_inpaint"):
        assert name in model_zoo.REGISTRY
    # With no encoder weight present, it falls back to the classical descriptor. Force the
    # encoders unavailable rather than trust the ambient models dir — an admin machine that
    # has actually fetched DINOv2 (tools/fetch_models) would otherwise make this flaky.
    monkeypatch.setattr(model_zoo, "is_available",
                        lambda n: False if n in ("dinov2", "siglip2") else True)
    assert active_encoder() == "classical"
    feats = encode_array(np.ones((32, 32, 3), dtype=np.float32) * 0.5)
    assert feats.shape[0] == 48


def test_masking_writes_valid_subject_correction(tmp_path):
    from xml.dom import minidom
    from app.masking import mask_correction_element
    region = {"top": 0.2, "left": 0.25, "bottom": 0.9, "right": 0.75}
    (tmp_path / "IMG.CR3").write_bytes(b"x")
    f = Frame(raw_path=str(tmp_path / "IMG.CR3"), basename="IMG", wb=WBAsShot(color_temp_as_shot=5500))
    f.bucket = "Selected"; f.resolved_temp = 5600; f.resolved_tint = 4; f.resolved_exposure = 0.2
    f.layer3 = {"mask_region": region}
    xmp = build_xmp(f, apply_groups=["wb", "exposure"], masking=True)
    minidom.parseString(xmp)  # well-formed or raises
    assert "CircularGradientBasedCorrections" in xmp
    assert 'crs:What="Mask/CircularGradient"' in xmp
    # no region -> no mask block, still valid
    f.layer3 = {}
    xmp2 = build_xmp(f, apply_groups=["wb"], masking=True)
    minidom.parseString(xmp2)
    assert "CircularGradientBasedCorrections" not in xmp2


def test_target_vector_covers_all_groups():
    groups = {BY_NAME[n].group for n in TARGET_NAMES}
    assert {"wb", "tone", "presence", "curve", "calibration"} <= groups
