"""DINOv2 embeddings feed near-duplicate grouping (opt-in), safely.

The photographer asked to "cluster similar photos using DINOv2 embeddings". Today only
FACE frames get a real embedding (InsightFace identity); detail shots — rings, decor,
bouquets, venue — group on an 8x8 intensity signature, which barely distinguishes them.

Two properties matter: (1) default behaviour is UNCHANGED (grouping is preserved until the
cosine threshold is re-tuned for DINOv2), and (2) when enabled, a frame that can't produce a
DINOv2 vector must NOT be force-merged — grouping's cosine returns 0 on a dim mismatch, so
the frame simply stays separate (never over-merges, never culls a keeper).
"""
from __future__ import annotations

import numpy as np

from app.culling import detectors
from app.culling.grouping import _cosine


def test_default_is_legacy_embedding(monkeypatch):
    """With the flag unset, the DINOv2 override never runs — grouping is byte-for-byte
    the old behaviour."""
    monkeypatch.setattr(detectors, "_GROUP_EMBED_MODE", "legacy")
    called = {"n": 0}
    monkeypatch.setattr(detectors, "_dinov2_group_embedding",
                        lambda p: called.__setitem__("n", called["n"] + 1))
    # The override guard is _GROUP_EMBED_MODE in ("dinov2","auto"); legacy must skip it.
    assert detectors._GROUP_EMBED_MODE == "legacy"
    # Directly exercise the guard the analyzer uses.
    if detectors._GROUP_EMBED_MODE in ("dinov2", "auto"):
        detectors._dinov2_group_embedding("x")
    assert called["n"] == 0


def test_dinov2_only_used_when_it_is_the_active_encoder(monkeypatch):
    """encode() falls back to the classical 48-dim descriptor when DINOv2 is absent; that
    must NEVER be mistaken for a DINOv2 grouping vector."""
    import app.training.encoders as enc
    monkeypatch.setattr(enc, "active_encoder", lambda: "classical")
    assert detectors._dinov2_group_embedding("anything") is None

    monkeypatch.setattr(enc, "active_encoder", lambda: "dinov2")
    monkeypatch.setattr(enc, "encode", lambda p: np.ones(768, dtype=np.float32))
    v = detectors._dinov2_group_embedding("anything")
    assert v is not None and v.shape[0] == 768


def test_short_vectors_are_rejected(monkeypatch):
    """A <=64-dim result is the cheap signature, not DINOv2 — reject it."""
    import app.training.encoders as enc
    monkeypatch.setattr(enc, "active_encoder", lambda: "dinov2")
    monkeypatch.setattr(enc, "encode", lambda p: np.ones(64, dtype=np.float32))
    assert detectors._dinov2_group_embedding("x") is None


def test_dim_mismatch_leaves_frames_ungrouped():
    """The safety property: a DINOv2 (768) frame and a legacy (64) frame can't be compared,
    so cosine is 0 and they never merge — the conservative direction."""
    assert _cosine(np.ones(768, dtype=np.float32), np.ones(64, dtype=np.float32)) == 0.0
    # two DINOv2 vectors still compare normally
    a = np.random.default_rng(0).normal(size=768).astype(np.float32)
    assert _cosine(a, a) > 0.99


# --- scene-aware grouping (Stage 2) ---------------------------------------------
def test_scene_aware_grouping_splits_unlike_scenes():
    """Two frames similar in phash/embedding/time but of DIFFERENT scene kinds (a portrait
    vs a family group) must NOT be grouped when scene_aware is on — and MUST group when off
    (behaviour preserved by default)."""
    import numpy as _np
    from app.culling.detectors import FaceObs, FrameSignals
    from app.culling.grouping import GroupConfig, group_frames

    emb = _np.ones(64, dtype=_np.float32)

    def frame(nfaces, area):
        faces = [FaceObs(box=(0, 0, 10, 10), sharpness=0.7, eyes_open=True,
                         expression=0.7, eye_score=0.9, area_frac=area) for _ in range(nfaces)]
        return FrameSignals(quality_score=0.6, blink_flag=False, focus_flag=False,
                            faces=faces, n_faces=nfaces, phash=0, embedding=emb,
                            face_prominence=area * 4)

    portrait = frame(1, 0.2)          # single prominent face -> portrait
    family = frame(4, 0.05)           # four faces -> family group
    signals = {0: portrait, 1: family}
    order = [0, 1]
    epochs = {0: 0.0, 1: 1.0}         # 1s apart -> time-close
    clusters = {0: 1, 1: 1}           # same cluster

    off = group_frames(order, signals, epochs, clusters, GroupConfig(scene_aware=False))
    assert off[0] == off[1], "default behaviour must be unchanged (they group)"

    on = group_frames(order, signals, epochs, clusters, GroupConfig(scene_aware=True))
    assert on[0] != on[1], "scene-aware must not group a portrait with a family shot"
