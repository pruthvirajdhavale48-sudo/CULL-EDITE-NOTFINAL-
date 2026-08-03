"""Per-catalog WB style learning must LEARN the photographer's grade and must NOT leak
across catalogs.

The whole reason WB style is learned per catalog: the same RAW neutral means different
things to different photographers (measured — kishor wants ~180 K of cooling at 4600 K,
this photographer wants ~1400 K). A style learned on one catalog applied to another is the
"global cool wrecks other scenes" regression. These tests pin both halves: the fit tracks a
cooling photographer, and the self-gate/pass-through refuses when there's nothing to learn.
"""
import numpy as np

from app.wb import wb_style as W


def _fake_raw_wb(pairs):
    """A raw_white_balance stand-in: map a synthetic path 'p<i>' -> its neutral."""
    def fn(path):
        i = int(str(path).rsplit("p", 1)[1].split(".")[0])
        return {"temp_from_raw": pairs[i][0], "tint_from_raw": pairs[i][2]}
    return fn


def test_learns_a_cooling_style(monkeypatch, tmp_path):
    # A photographer who compresses hard: chosen = 0.5*neutral + 1500 (+ small noise).
    rng = np.random.default_rng(0)
    n = 120
    neutrals = rng.uniform(3800, 6800, n)
    chosen = 0.5 * neutrals + 1500 + rng.normal(0, 60, n)
    pairs = [(float(neutrals[i]), float(chosen[i]), 10.0, 12.0, None) for i in range(n)]

    # Feed the fitter our synthetic pairs directly (no catalog / RAW decode needed).
    monkeypatch.setattr(W, "_gather_pairs", lambda *a, **k: pairs)
    style = W.learn_from_catalog(tmp_path / "shoot.lrcat")

    assert style.usable
    assert style.has_temp
    # Recovered the compression, not the identity.
    assert 0.4 < style.temp_a < 0.6
    # And it genuinely beat the neutral on the held-out half.
    assert style.temp_err_learned < style.temp_err_identity

    # At a warm 4900 K neutral it cools toward the photographer's grade.
    out_t, _ = style.apply(4900.0, 12.0)
    assert out_t < 4600.0                      # cooled
    assert abs(out_t - (0.5 * 4900 + 1500)) < 250  # near the true mapping


def test_pass_through_when_photographer_keeps_the_neutral(monkeypatch, tmp_path):
    # chosen == neutral: nothing to learn, the map must stay a no-op (not ship a=1 noise).
    rng = np.random.default_rng(1)
    neutrals = rng.uniform(4000, 6500, 120)
    pairs = [(float(t), float(t), 8.0, 8.0, None) for t in neutrals]
    monkeypatch.setattr(W, "_gather_pairs", lambda *a, **k: pairs)
    style = W.learn_from_catalog(tmp_path / "flat.lrcat")
    # Either not usable, or usable but a near-identity that barely moves a value.
    out_t, _ = style.apply(5000.0, 8.0)
    assert abs(out_t - 5000.0) < 120.0


def test_too_few_pairs_is_not_usable(monkeypatch, tmp_path):
    monkeypatch.setattr(W, "_gather_pairs",
                        lambda *a, **k: [(5000.0, 3800.0, 10.0, 12.0)] * 5)
    style = W.learn_from_catalog(tmp_path / "tiny.lrcat")
    assert not style.usable


def test_warmth_addon_learns_and_is_scene_aware(monkeypatch, tmp_path):
    # A photographer who cools by the neutral AND cools warm-LOOKING scenes extra. Build
    # pairs where the chosen temp depends on both the neutral and the scene warmth (R/B).
    rng = np.random.default_rng(5)
    n = 160
    neutral = rng.uniform(4000, 6500, n)
    warmth = rng.uniform(1.0, 2.0, n)               # scene R/B
    # truth: 0.6*neutral + 1200  MINUS 800*(warmth-1.4)  -> warm scenes pulled cooler
    chosen = 0.6 * neutral + 1200 - 800 * (warmth - 1.4) + rng.normal(0, 40, n)
    pairs = [(float(neutral[i]), float(chosen[i]), 8.0, 10.0, float(warmth[i])) for i in range(n)]
    monkeypatch.setattr(W, "_gather_pairs", lambda *a, **k: pairs)
    s = W.learn_from_catalog(tmp_path / "warm.lrcat")

    assert s.usable and s.has_temp and s.has_warmth
    assert s.warmth_coef < -300                       # recovered the cooling direction
    # A warm scene is cooled MORE than a neutral-looking one at the same Kelvin.
    cool_scene, _ = s.apply(5000.0, 8.0, warmth=1.2)
    warm_scene, _ = s.apply(5000.0, 8.0, warmth=1.9)
    assert warm_scene < cool_scene - 200
    # Absent warmth (RAW offline) it degrades to the neutral-only fit, never crashes.
    no_warmth, _ = s.apply(5000.0, 8.0, warmth=None)
    assert no_warmth is not None


def test_warmth_addon_not_learned_when_no_warmth_data(monkeypatch, tmp_path):
    # All warmth None (undecodable RAWs): the neutral fit still learns, warmth stays off.
    rng = np.random.default_rng(6)
    neutral = rng.uniform(4000, 6500, 120)
    chosen = 0.5 * neutral + 1500 + rng.normal(0, 50, 120)
    pairs = [(float(neutral[i]), float(chosen[i]), 8.0, 10.0, None) for i in range(120)]
    monkeypatch.setattr(W, "_gather_pairs", lambda *a, **k: pairs)
    s = W.learn_from_catalog(tmp_path / "nowarm.lrcat")
    assert s.has_temp and not s.has_warmth


def test_apply_is_identity_for_unlearned_halves():
    # A style with only temperature learned must leave tint untouched.
    s = W.WBStyle(n_pairs=100, temp_a=0.6, temp_b=1200, has_temp=True, has_tint=False)
    t, i = s.apply(5000.0, 15.0)
    assert t == 0.6 * 5000 + 1200
    assert i == 15.0            # tint passed through unchanged
