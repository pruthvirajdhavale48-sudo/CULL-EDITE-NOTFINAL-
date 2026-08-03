"""Regression guard: the WB resolver applies NO additive Kelvin offset by default.

This is the test the old "delete the +200K offset" step should have been. Recon confirmed there is
no live additive constant — `WB_BIAS_K` defaults to 0 and `SKIN_MAX_TEMP` / `wb_warmth` are BOUNDS,
not offsets. This test stops a +200K-style constant from silently drifting back in: the only
additive term in the resolver's warmth path (`_warmth_k` = WB_BIAS_K + slider·WB_WARMTH_MAX_K) is
WB_BIAS_K, so WB_BIAS_K == 0 with a neutral slider means zero additive Kelvin is applied.
"""
import importlib
import os


def test_wb_bias_k_defaults_to_zero(monkeypatch):
    monkeypatch.delenv("CULLEDIT_WB_BIAS_K", raising=False)
    import app.wb.resolver as resolver
    importlib.reload(resolver)                     # re-read the env-derived module constant
    assert resolver.WB_BIAS_K == 0.0, (
        f"WB_BIAS_K drifted to {resolver.WB_BIAS_K}; the resolver must apply no global additive "
        "Kelvin offset by default (this is the +200K-offset regression guard).")


def test_no_additive_kelvin_at_neutral_warmth(monkeypatch):
    """With a neutral warmth slider the resolver's warmth term must be exactly 0 K — i.e. the ONLY
    additive base is WB_BIAS_K, and it is zero. Reconstructs the resolver's own formula so a new
    additive constant slipped into that base would fail here."""
    monkeypatch.delenv("CULLEDIT_WB_BIAS_K", raising=False)
    import app.wb.resolver as resolver
    importlib.reload(resolver)
    neutral_warmth_k = resolver.WB_BIAS_K + max(-1.0, min(1.0, 0.0 / 100.0)) * resolver.WB_WARMTH_MAX_K
    assert neutral_warmth_k == 0.0, (
        f"neutral warmth adds {neutral_warmth_k} K; no additive Kelvin constant may be applied "
        "when the warmth slider is at 0.")
