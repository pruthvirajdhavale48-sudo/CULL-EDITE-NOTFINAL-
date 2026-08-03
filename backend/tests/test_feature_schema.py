"""Feature schema versioning — old models must never break, schemas must never mix.

v1 = the 48 image statistics (every model trained before 2026-07-17, including the
     installed 62,225-photo one). Camera-BLIND.
v2 = v1 + camera one-hot + lens one-hot + shooting scalars. Camera-AWARE.

The danger this guards is SILENCE. `extract_features` pads to FEATURE_DIM, so a
wrong-width vector can sail through and predict confident garbage rather than fail. Every
test here is about making a mismatch loud.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.training.camera import (CAMERA_SLOTS, LENS_SLOTS, SCALAR_DIM, CameraMetadata,
                                 CameraRegistry, LensRegistry)
from app.training.features import (FEATURE_DIM, SCHEMA_V1, SCHEMA_V2, FeatureSchema,
                                   extract_features)
from app.training.regressor_numpy import HeteroscedasticRidge


def _v2():
    return FeatureSchema(version=SCHEMA_V2,
                         camera_slots={"canon eos r5": 0, "ilce-7m4": 1},
                         lens_slots={"rf50mm f1.2": 0})


def _img(tmp_path, name="p.jpg"):
    from PIL import Image
    rng = np.random.default_rng(0)
    p = tmp_path / name
    Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(p)
    return str(p)


def _model(dim, targets=48):
    m = HeteroscedasticRidge(l2=1.0)
    m.mu, m.sd = np.zeros(dim), np.ones(dim)
    m.W = np.zeros((dim + 1, targets))
    m.Wv = np.zeros((dim + 1, targets))
    return m


# --- 1. model versioning --------------------------------------------------------
def test_v1_dim_is_unchanged():
    """The installed model expects exactly 48 — this number is load-bearing."""
    assert FeatureSchema(version=SCHEMA_V1).dim == FEATURE_DIM == 48


def test_v2_dim_is_v1_plus_the_camera_half():
    assert _v2().dim == FEATURE_DIM + CAMERA_SLOTS + LENS_SLOTS + SCALAR_DIM


def test_a_model_with_no_schema_is_treated_as_v1():
    """Every model trained before schemas existed carries none."""
    from app.training.predict import StylePredictor
    m = _model(48)
    m.schema = None
    assert StylePredictor._schema_for(m).version == SCHEMA_V1


def test_a_schema_that_disagrees_with_the_weights_is_rejected():
    """A v2 schema on 48-feature weights is corruption, not a hint. Trusting it would
    build a 92-dim vector for a model that wants 48."""
    from app.training.predict import StylePredictor
    m = _model(48)
    m.schema = _v2().to_dict()          # claims 92 features; weights say 48
    assert StylePredictor._schema_for(m).version == SCHEMA_V1


# --- 2/3. extraction ------------------------------------------------------------
def test_v1_extraction_ignores_camera_metadata_entirely(tmp_path):
    """An old model must be fed EXACTLY what it trained on — bit-identical."""
    img = _img(tmp_path)
    s = FeatureSchema(version=SCHEMA_V1)
    a = s.extract(img, None)
    b = s.extract(img, CameraMetadata(model="Canon EOS R5", iso=6400))
    assert np.array_equal(a, b) and len(a) == 48


def test_v2_extraction_changes_with_the_camera(tmp_path):
    """The whole point: the same pixels on two bodies must give different vectors."""
    img = _img(tmp_path)
    s = _v2()
    a = s.extract(img, CameraMetadata(model="Canon EOS R5"))
    b = s.extract(img, CameraMetadata(model="ILCE-7M4"))
    assert len(a) == s.dim
    assert not np.array_equal(a, b)
    assert np.array_equal(a[:FEATURE_DIM], b[:FEATURE_DIM]), "the IMAGE half must be identical"


def test_extraction_is_deterministic(tmp_path):
    img = _img(tmp_path)
    s = _v2()
    m = CameraMetadata(model="Canon EOS R5", lens="RF50mm F1.2", iso=800, aperture=2.8, focal=50)
    assert np.array_equal(s.extract(img, m), s.extract(img, m))


# --- 4/9. missing / unknown -----------------------------------------------------
def test_an_unknown_camera_gives_zeros_not_a_wrong_slot(tmp_path):
    """Zeros = 'no camera opinion' -> shared behaviour. A wrong slot would be a wrong
    guess, which is worse than no guess."""
    s = _v2()
    v = s.extract(_img(tmp_path), CameraMetadata(model="Nikon Z9"))
    cam = v[FEATURE_DIM:FEATURE_DIM + CAMERA_SLOTS]
    assert cam.sum() == 0.0


def test_missing_exif_still_produces_a_full_width_vector(tmp_path):
    """No metadata at all must not break inference — it must just be uninformed."""
    s = _v2()
    v = s.extract(_img(tmp_path), None)
    assert len(v) == s.dim
    assert v[FEATURE_DIM:].sum() == 0.0      # the whole camera half is neutral


def test_an_unreadable_image_returns_none(tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"not an image")
    assert _v2().extract(str(bad), None) is None


# --- 5. registry ----------------------------------------------------------------
def test_the_registry_round_trips_through_the_npz(tmp_path):
    """The registry MUST survive publish -> install. Weights whose registry went missing
    are weights whose camera slots decode to the wrong cameras."""
    s = _v2()
    m = _model(s.dim)
    path = tmp_path / "m.npz"
    m.save(path, schema=s.to_dict())
    back = HeteroscedasticRidge.load(path)
    assert FeatureSchema.from_dict(back.schema).camera_slots == s.camera_slots


def test_a_legacy_npz_without_a_schema_still_loads(tmp_path):
    """Back-compat with every model already published."""
    path = tmp_path / "old.npz"
    _model(48).save(path)                      # no schema argument
    back = HeteroscedasticRidge.load(path)
    assert back.schema is None and back.n_features == 48


# --- 7. training validation -----------------------------------------------------
def test_training_refuses_mixed_feature_dims():
    from app.training.dataset import Sample
    from app.training.train import train
    mk = lambda d: Sample(basename="a", cluster_key="k", features=np.zeros(d),
                          as_shot_temp=5500.0, as_shot_tint=0.0,
                          values={"temp_delta": 0.0}, crop=None)
    with pytest.raises(ValueError, match="mixed feature dims"):
        train([mk(48), mk(92), mk(48), mk(48)])


def test_training_refuses_a_schema_that_disagrees_with_the_samples():
    from app.training.dataset import Sample
    from app.training.train import train
    s = [Sample(basename=str(i), cluster_key="k", features=np.zeros(48),
                as_shot_temp=5500.0, as_shot_tint=0.0, values={"temp_delta": 0.0}, crop=None)
         for i in range(6)]
    with pytest.raises(ValueError, match="refusing to train"):
        train(s, schema=_v2().to_dict())       # schema says 92, samples carry 48


# --- 8. prediction --------------------------------------------------------------
def test_prediction_refuses_a_wrong_width_vector():
    """The silent-garbage guard: a 48-dim vector into a 92-dim model must yield no
    prediction, not a padded fantasy."""
    from app.training.predict import StylePredictor
    p = StylePredictor.__new__(StylePredictor)
    p._ridge = _model(92)
    p._onnx = None
    p.schema = _v2()
    p._learned = None
    out = p.predict_from_features(np.zeros(48, dtype=np.float32))
    assert out.source == "none" and out.temp_delta == 0.0


# --- catalog tolerance ----------------------------------------------------------
def test_a_catalog_without_the_exif_tables_still_reads(tmp_path):
    """Lightroom's schema varies by version. Camera metadata is a BONUS (schema v2), never
    a precondition for reading develop settings — a hard join made read_catalog return
    NOTHING on a minimal catalog, silently breaking training on exactly the catalogs that
    need the most tolerance."""
    from tests.synth import make_fake_lrcat
    from app.training.lrcat import read_catalog
    cat = make_fake_lrcat(tmp_path / "minimal.lrcat")     # no AgHarvestedExifMetadata
    recs = read_catalog(str(cat))
    assert len(recs) == 1, "a catalog without EXIF tables must still yield develop records"
    assert recs[0].camera is None and recs[0].temperature is not None
