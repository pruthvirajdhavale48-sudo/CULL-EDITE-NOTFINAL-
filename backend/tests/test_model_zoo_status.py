"""The /models status feeds an admin panel that must not lie about what a model does.

The honesty rule: a model is only shown "active" when its weight is present AND a live
pipeline path reads it. A present-but-unread weight (declared scaffolding) must read as
"idle", never "active" — otherwise installing DINOv2/YOLO would imply an edit changed when
nothing consumes them.
"""
from __future__ import annotations

from app import model_zoo


def test_status_exposes_label_and_consumed():
    st = model_zoo.status()
    for name, m in st.items():
        assert m["label"], f"{name} has no display label"
        assert isinstance(m["consumed"], bool)
        assert "available" in m


def test_encoders_are_declared_but_not_consumed():
    """DINOv2/SigLIP2 are only read by encoders.encode(), which no live path calls; the
    style model runs on the classical descriptor. They must never claim to be consumed."""
    st = model_zoo.status()
    assert st["dinov2"]["consumed"] is False
    assert st["siglip2"]["consumed"] is False


def test_yolo_and_sam2_have_no_live_consumer():
    st = model_zoo.status()
    assert st["yolo"]["consumed"] is False
    assert st["sam2"]["consumed"] is False


def test_live_detectors_are_marked_consumed():
    """The models the pipeline actually reads today."""
    st = model_zoo.status()
    for name in ("yunet", "modnet", "bisenet_parse", "composition"):
        assert st[name]["consumed"] is True, f"{name} is read by the pipeline but marked idle"


def test_consumed_flag_defaults_true_but_is_explicit_for_scaffolding():
    """A ModelSpec defaults consumed=True (the common case), so every dormant model must
    opt OUT explicitly — this is what keeps the default from silently marking a new dormant
    model 'active'."""
    from app.model_zoo import ModelSpec
    assert ModelSpec("x", "onnx", "x.onnx", "p", "m").consumed is True
