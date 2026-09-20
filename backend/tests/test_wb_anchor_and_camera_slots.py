"""Two measured production bugs, pinned so they cannot come back.

1. TRAINING/INFERENCE ANCHOR MISMATCH. Catalog rows carry no as-shot WB, so training fell
   back to a flat 5,500 K and learned `photographer_temp - 5500`. The resolver applies
   that as a delta on top of the REAL per-photo anchor, so production computed
   `real_anchor + photographer_temp - 5500`. Measured on kishor 3: real anchor median
   4,762 K, so even a perfect model shot ~738 K too COOL on every frame. (An earlier pass
   put the anchor at 6,902 K / +1,402 K — that figure was computed WITHOUT the camera's
   colour matrix and was wrong; see test_preview_decode's matrix guard.)

2. CAMERAS SILENTLY DROPPED. The registry truncated a SORTED list to a fixed width, so a
   31-body catalog kept 23 and discarded 8 ALPHABETICALLY — those frames encoded as
   all-zeros and got no per-body correction at all.
"""
import numpy as np
import pytest

from app.training.camera import (CameraMetadata, CameraRegistry, LensRegistry,
                                 camera_features, lens_features)
from app.training.features import SCHEMA_V2, FeatureSchema


# --- 1. camera / lens registries ------------------------------------------------
def test_no_camera_is_ever_dropped():
    """31 bodies must yield 31 slots. The old code kept 23 and binned the rest."""
    cams = [f"body-{i:02d}" for i in range(31)]
    reg = CameraRegistry.from_models(cams)
    assert len(reg.slots) == 31
    for c in cams:
        assert c in reg.slots, f"{c} was dropped"
    # one trailing slot for a body first seen at inference time
    assert reg.width == 32


def test_every_registered_camera_encodes_to_its_own_column():
    cams = [f"body-{i:02d}" for i in range(31)]
    reg = CameraRegistry.from_models(cams)
    seen = set()
    for c in cams:
        v = camera_features(CameraMetadata(model=c), reg)
        assert v.shape == (reg.width,)
        assert v.sum() == 1.0, f"{c} encoded as all-zeros"
        seen.add(int(v.argmax()))
    assert len(seen) == 31, "two cameras share a column"


def test_an_unseen_camera_is_all_zeros_not_a_wrong_body():
    """Zeros mean 'no camera opinion'. Borrowing another body's column would apply that
    body's correction to a camera it was never measured on."""
    reg = CameraRegistry.from_models(["canon eos r5", "canon eos r6"])
    v = camera_features(CameraMetadata(model="Nikon Z9"), reg)
    assert v.sum() == 0.0


def test_lenses_are_not_truncated_either():
    lenses = [f"lens-{i:02d}" for i in range(28)]
    reg = LensRegistry.from_models(lenses)
    assert len(reg.slots) == 28
    v = lens_features(CameraMetadata(lens="lens-27"), reg)
    assert v.sum() == 1.0, "the alphabetical tail was dropped"


def test_registries_are_deterministic():
    """A registry that shuffles between runs would silently invalidate every weight."""
    a = CameraRegistry.from_models(["b", "a", "c"])
    b = CameraRegistry.from_models(["c", "b", "a"])
    assert a.slots == b.slots


# --- schema width + backward compatibility --------------------------------------
def test_schema_width_follows_the_registry():
    cr = CameraRegistry.from_models([f"c{i}" for i in range(31)])
    lr = LensRegistry.from_models([f"l{i}" for i in range(28)])
    s = FeatureSchema(version=SCHEMA_V2, camera_slots=cr.slots, lens_slots=lr.slots,
                      n_camera_slots=cr.width, n_lens_slots=lr.width)
    assert s.dim == 48 + cr.width + lr.width + 4
    assert len(s.names()) == s.dim
    # a vector actually built through the schema matches the advertised width
    got = s.extend(np.zeros(48, np.float32), CameraMetadata(model="c7", lens="l3"))
    assert got.shape == (s.dim,)


def test_a_schema_saved_before_this_change_keeps_its_dimensions():
    """THE back-compat guarantee: the shipped model was trained at 92 dims. If loading its
    schema now returned a different width, its weights would be silently misaligned."""
    legacy = FeatureSchema.from_dict({
        "version": 2,
        "camera_slots": {"canon eos r5": 0, "canon eos r6": 1},
        "lens_slots": {"rf 28-70": 0},
    })
    assert legacy.dim == 92


def test_schema_round_trips_its_widths():
    cr = CameraRegistry.from_models([f"c{i}" for i in range(31)])
    s = FeatureSchema(version=SCHEMA_V2, camera_slots=cr.slots, lens_slots={},
                      n_camera_slots=cr.width, n_lens_slots=16)
    assert FeatureSchema.from_dict(s.to_dict()).dim == s.dim


# --- 2. the anchor ---------------------------------------------------------------
def test_training_derives_the_anchor_instead_of_assuming_5500():
    """`_decode_samples` must reach for the preview's own AsShotNeutral. Asserted on the
    source because the alternative needs a real Smart Preview on disk."""
    import inspect
    from app.training import admin_train
    src = inspect.getsource(admin_train._decode_samples)
    assert "_as_shot_anchor(sp)" in src
    # STRONGER than a last-resort fallback: there is no flat substitution left at all. A photo
    # whose file carries no as-shot white balance is SKIPPED, because the target is
    # `photographer_temp - anchor` and a substituted 5500 K teaches an offset nobody chose.
    assert "as_shot_temp = NEUTRAL_TEMP" not in src
    assert "skipped_no_anchor" in src


def test_anchor_helper_is_defensive():
    """An unreadable preview costs that sample its anchor, never the whole run."""
    from app.training.admin_train import _as_shot_anchor
    assert _as_shot_anchor("/definitely/not/a/preview.dng") is None


def test_the_anchor_bias_is_arithmetically_gone():
    """Production computes `anchor + delta`. With the delta trained against the SAME
    anchor, a perfect model reproduces the photographer exactly; against a flat 5500 it
    is off by (anchor - 5500) on every frame. Anchors here are the MEASURED kishor 3
    values (median 4762 K), so the bias is ~-738 K — the shoot came out too COOL."""
    anchors = np.array([4600.0, 4762.0, 4900.0])
    truth = np.array([4730.0, 4500.0, 5100.0])

    broken = anchors + (truth - 5500.0)
    assert float(np.median(broken - truth)) == pytest.approx(-738.0, abs=1.0)

    fixed = anchors + (truth - anchors)
    assert float(np.median(fixed - truth)) == pytest.approx(0.0, abs=1e-6)


# --- lens min-support ------------------------------------------------------------
def test_lens_junk_names_never_get_a_column():
    """The catalogs really contain these. A one-hot for '----' is a column of noise."""
    reg = LensRegistry.from_models(["----", "0.0 mm f/0.0", "unknown", "fe 85mm f1.4 gm"])
    assert set(reg.slots) == {"fe 85mm f1.4 gm"}


def test_lens_min_support_drops_by_RARITY_not_alphabet():
    """The original bug dropped the alphabetical tail regardless of use, discarding
    heavily-used optics. Dropping by frequency is the defensible version of the same
    trade — MEASURED on kishor 1: 29 of 176 lenses appear exactly once."""
    names = ["zzz common"] * 50 + ["aaa rare"] * 2
    keep_all = LensRegistry.from_models(names, min_support=1)
    assert set(keep_all.slots) == {"zzz common", "aaa rare"}

    filtered = LensRegistry.from_models(names, min_support=5)
    assert set(filtered.slots) == {"zzz common"}, \
        "the ALPHABETICALLY-first lens was kept over the heavily-used one"


def test_lens_min_support_defaults_to_keeping_everything():
    """Default must not silently change behaviour — the value is an empirical question,
    answered by tools/experiment_lens_support.py, not by a guess in the constructor."""
    names = ["a"] * 10 + ["b"]
    assert len(LensRegistry.from_models(names).slots) == 2


def test_a_filtered_out_lens_encodes_as_zeros():
    """Not as another lens's column — borrowing would apply that lens's correction."""
    reg = LensRegistry.from_models(["common"] * 10 + ["rare"], min_support=5)
    v = lens_features(CameraMetadata(lens="rare"), reg)
    assert v.sum() == 0.0


def test_lens_columns_are_off_by_measurement_not_by_accident():
    """Measured: lens one-hots cost +16 K held-out temperature error (419 -> 435 K, worse
    in 94% of 400 bootstrap resamples) for ~120 extra dims. Training must therefore build
    its schema with them OFF — while the encoder itself stays available."""
    import inspect
    from app.training import admin_train
    src = inspect.getsource(admin_train.train_from_catalogs)
    assert "use_lens=False" in src


def test_lens_encoder_still_works_when_asked_for():
    """Switched off is not deleted — a future dataset may have lens signal."""
    reg = LensRegistry.from_models(["fe 85mm f1.4 gm"])
    assert lens_features(CameraMetadata(lens="fe 85mm f1.4 gm"), reg).sum() == 1.0
    s = FeatureSchema(version=SCHEMA_V2, camera_slots={"a": 0}, lens_slots={"l": 0},
                      n_camera_slots=2, n_lens_slots=2, use_lens=True)
    assert s.dim == 48 + 2 + 2 + 4
