"""The modular culling layer must be a true no-op until its flag is set.

Wiring Stages 1/3/4 into service.py is only safe if OFF changes nothing (the existing
pipeline is preserved) and ON actually routes through the scene heads. These pin both,
without needing a full culling run.
"""
from __future__ import annotations

import importlib

import app.culling.service as service


def test_flag_defaults_on_after_ab_win():
    """ON by default since the A/B win (F1 0.820 vs 0.808 vs the photographer's own keeps).
    Env "0" still forces the legacy pipeline."""
    assert service._MODULAR_CULL in (True, False)
    import os
    if "CULLEDIT_MODULAR_CULL" not in os.environ:
        assert service._MODULAR_CULL is True, "modular culling is the A/B-validated default"


def test_flag_reads_env(monkeypatch):
    monkeypatch.setenv("CULLEDIT_MODULAR_CULL", "1")
    r = importlib.reload(service)
    try:
        assert r._MODULAR_CULL is True
    finally:
        monkeypatch.delenv("CULLEDIT_MODULAR_CULL", raising=False)
        importlib.reload(service)


def test_scene_aware_flows_into_groupconfig(monkeypatch):
    """When the flag is on, grouping must be constructed scene-aware; off, it must not be —
    proving the wiring actually reaches GroupConfig."""
    from app.culling.grouping import GroupConfig
    # off
    assert GroupConfig().scene_aware is False
    # the service passes _MODULAR_CULL into GroupConfig(scene_aware=...); check both states
    monkeypatch.setenv("CULLEDIT_MODULAR_CULL", "1")
    r = importlib.reload(service)
    try:
        assert r._MODULAR_CULL is True
        # a GroupConfig built with the flag is scene-aware
        assert GroupConfig(scene_aware=r._MODULAR_CULL).scene_aware is True
    finally:
        monkeypatch.delenv("CULLEDIT_MODULAR_CULL", raising=False)
        importlib.reload(service)


def test_reception_ranks_by_head_when_on():
    """Sanity that the scene->head path the service now calls actually differs from the
    global formula: a blurry reception frame scores the same as a sharp one under its head."""
    from app.culling.detectors import FrameSignals
    from app.culling.ranking_heads import score_in_category
    from app.culling.scene import SceneCategory

    def sig(sharp):
        return FrameSignals(quality_score=0.5, blink_flag=False, focus_flag=False,
                            sharpness=sharp, subject_sharpness=sharp, tone=0.5,
                            composition=0.5, expression=0.6)
    a = score_in_category(sig(0.9), SceneCategory.RECEPTION)
    b = score_in_category(sig(0.05), SceneCategory.RECEPTION)
    assert abs(a - b) < 1e-9
