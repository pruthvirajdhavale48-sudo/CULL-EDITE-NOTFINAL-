"""Camera identity as a model input.

WHY IT EXISTS — measured on 62,225 of the photographer's own hand-edited photos across
14 bodies. For two cameras in the SAME 10-minute window (same light, same scene), the
temperature they chose by hand:

    BETWEEN two bodies : median |Δtemp| 501 K  (n=1627)
    NULL, one body randomly half-split : 82 K  (n=6066)
    ratio 6.13x, Mann-Whitney p ≈ 0

The null is the identical statistic with no camera difference by construction, so 501 K
is a real per-body decision — six times the photographer's own frame-to-frame noise. The
shipped model sees 48 pixel statistics and nothing else, so it must average the bodies
together; that averaging IS the 1279 K R5-vs-R6 split on the couple set.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.training.camera import (CAMERA_SLOTS, UNKNOWN_SLOT, CameraMetadata,
                                 CameraRegistry, camera_features, metadata_from_exif)


def _reg():
    return CameraRegistry.from_models(["Canon EOS R5", "Canon EOS R6", "ILCE-7M4"])


# --- identity -------------------------------------------------------------------
def test_the_registry_keys_on_the_MODEL_not_the_make():
    """An R5 and an R6 are different sensors the photographer measurably edits
    differently; 'Canon' cannot tell them apart."""
    r = _reg()
    assert r.index("canon eos r5") != r.index("canon eos r6")


def test_slots_are_deterministic_across_runs():
    """A registry that shuffles between runs silently invalidates every weight — slot 3
    means whatever camera was slot 3 at train time."""
    a = CameraRegistry.from_models(["Canon EOS R6", "ILCE-7M4", "Canon EOS R5"])
    b = CameraRegistry.from_models(["ILCE-7M4", "Canon EOS R5", "Canon EOS R6"])
    assert a.slots == b.slots


def test_case_and_whitespace_do_not_create_a_second_slot():
    r = CameraRegistry.from_models(["Canon EOS R5", " canon eos r5 ", "CANON EOS R5"])
    assert len(r.slots) == 1


def test_an_unknown_camera_gets_the_unknown_slot():
    assert _reg().index("Nikon Z9") == UNKNOWN_SLOT
    assert _reg().index(None) == UNKNOWN_SLOT


# --- the feature vector ---------------------------------------------------------
def test_a_known_camera_is_one_hot():
    r = _reg()
    v = camera_features(CameraMetadata(model="Canon EOS R5"), r)
    # The width is the REGISTRY's, not a fixed constant — registries size themselves to
    # the catalog so no body is dropped. (It used to be a hard-coded 24.)
    assert v.shape == (r.width,)
    assert v.sum() == 1.0 and v[r.slots["canon eos r5"]] == 1.0


def test_different_cameras_produce_different_vectors():
    """The whole point: the model must be able to tell them apart."""
    r = _reg()
    a = camera_features(CameraMetadata(model="Canon EOS R5"), r)
    b = camera_features(CameraMetadata(model="Canon EOS R6"), r)
    assert not np.array_equal(a, b)


def test_an_unknown_camera_is_all_zeros_not_the_unknown_slot():
    """Zeros mean 'no camera opinion' -> the prediction falls back to the shared
    behaviour that ships today. Firing the unknown slot would make a new body borrow
    whatever that slot happened to learn, which is a wrong guess rather than no guess."""
    v = camera_features(CameraMetadata(model="Nikon Z9"), _reg())
    assert v.sum() == 0.0


def test_no_registry_or_no_metadata_degrades_to_zeros():
    """Must never raise: a frame with no EXIF must still predict."""
    assert camera_features(None, _reg()).sum() == 0.0
    assert camera_features(CameraMetadata(model="Canon EOS R5"), None).sum() == 0.0
    assert camera_features(None, None).sum() == 0.0


# --- metadata -------------------------------------------------------------------
def test_metadata_reads_an_exiftool_record():
    m = metadata_from_exif({"Model": "Canon EOS R5", "Make": "Canon",
                            "LensModel": "RF50mm F1.2", "ISO": "800",
                            "FocalLength": 50.0, "Aperture": "1.2"})
    assert m.model == "Canon EOS R5" and m.iso == 800.0 and m.aperture == 1.2
    assert m.key == "canon eos r5"


def test_metadata_survives_junk_exif():
    m = metadata_from_exif({"Model": None, "ISO": "not-a-number"})
    assert m.model is None and m.iso is None and m.key == ""
    assert metadata_from_exif({}).key == ""
    assert metadata_from_exif(None).key == ""


def test_the_registry_round_trips_through_the_manifest():
    """The mapping MUST be saved with the model — weights without it are meaningless."""
    r = _reg()
    back = CameraRegistry.from_dict(r.to_dict())
    assert back.slots == r.slots
    assert back.index("canon eos r5") == r.index("canon eos r5")


def test_more_cameras_than_the_legacy_width_are_all_kept():
    """This assertion is INVERTED from what it used to be, on purpose.

    It previously required the tail to be discarded (`len(slots) <= UNKNOWN_SLOT`) — which
    is precisely the bug: a 31-body catalog kept 23 and dropped 8 ALPHABETICALLY, so those
    frames encoded as all-zeros and never received a per-body correction. The registry now
    grows to fit, so every body keeps its own column."""
    many = [f"Body {i}" for i in range(CAMERA_SLOTS + 10)]
    r = CameraRegistry.from_models(many)
    assert len(r.slots) == len(many)
    v = camera_features(CameraMetadata(model=many[-1]), r)
    assert v.shape == (r.width,)
    assert v.sum() == 1.0, "the alphabetical tail must still encode"


# --- the mechanism --------------------------------------------------------------
def test_a_one_hot_lets_a_LINEAR_model_learn_a_per_camera_offset():
    """Why a one-hot and not a 128-d embedding: the shipped model is a linear ridge, and
    a dense embedding has no hidden layer to interact with — it collapses to a per-camera
    constant anyway. The one-hot IS the embedding; its weight IS the offset.

    Synthetic, with the MEASURED effect size (500 K offset, 82 K noise) — this proves the
    MECHANISM works, not that real photos gain this much.
    """
    from app.training.regressor_numpy import HeteroscedasticRidge
    rng = np.random.default_rng(0)
    N, F, NC = 2000, 48, 5
    cam = rng.integers(0, NC, N)
    offs = rng.normal(0, 500, NC)
    X = rng.normal(0, 1, (N, F))
    y = X @ rng.normal(0, 40, F) + offs[cam] + rng.normal(0, 82, N)
    oh = np.zeros((N, CAMERA_SLOTS), np.float32)
    oh[np.arange(N), cam] = 1.0

    def err(Xin):
        m = HeteroscedasticRidge(l2=1.0)
        m.fit(Xin[:1500], y[:1500, None])
        p, _ = m.predict(Xin[1500:])
        return float(np.abs(p[:, 0] - y[1500:]).mean())

    assert err(np.hstack([X, oh])) < err(X) * 0.5, \
        "the camera one-hot must let the model learn the per-body offset it cannot see"
