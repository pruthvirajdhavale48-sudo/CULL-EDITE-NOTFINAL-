"""Production regression: wb_x10 wild white-balance casts.

Investigation traced `checkpoint -> model output -> target-space decoding -> WB resolver
-> XMP` (spec: predict.py -> _maybe_wb_x10 -> resolver.py) and found TWO real, structural
bugs in the application/wiring layer — not model accuracy:

  BUG A (dominant): resolve_job()'s batch-optimized prediction path
  (predict_batch_from_features) never called _apply_routes/_maybe_v4/_maybe_wb_x10 — only
  the no-preview_path fallback (predict_from_preview) did. Since almost every real frame
  HAS a preview_path, V4 and wb_x10 were effectively inert for the whole catalog via the
  primary path; every existing WB resolver test in this suite happens to set
  `preview_path = None` on its frames, which is exactly why this gap went untested.

  BUG B: _maybe_wb_x10 stored wb_x10's BLENDED ABSOLUTE tint (confirmed by tracing
  wb_head.blend_with_camera) into `StylePrediction.tint_delta` with no marker — so
  whether the resolver treated it as absolute-verbatim or as a delta-to-add-to-as-shot
  was decided ENTIRELY by `learned_targets()`, a check with zero knowledge of wb_x10.
  Fixed via an explicit `tint_is_absolute` field, set only by wb_x10.

Also verifies: the checkpoint's target_space is read from its own saved config and an
unrecognised one refuses to activate (fail loudly, spec §3); a NaN/Inf/impossible
prediction is rejected rather than silently clamped-and-trusted (spec §10); the mired
conversion math (spec §5) at the extremes; and that WB_BIAS_K==0 (existing regression
test, untouched) still passes.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from app.ingest.job_model import Frame, Job
from app.training.predict import KNOWN_WB_X10_TARGET_SPACES, StylePrediction
from app.wb import resolver


# --------------------------------------------------------------------------------- #
# Bug B: the explicit tint_is_absolute contract
# --------------------------------------------------------------------------------- #

class _FakeBlendedResult:
    """Stands in for wb_x10.inference.predict.PredictionResult."""
    def __init__(self, temp, tint, confidence=0.9, temp_delta=None, blended=False):
        self.temp = temp
        self.tint = tint
        self.confidence = confidence
        self.temp_delta = temp_delta if temp_delta is not None else (temp - 5000.0)
        self.as_shot_temp = 5000.0
        self.blended = blended


class _FakeX10Predictor:
    """A minimal stand-in for X10Predictor — no torch, no ViTs, no real image I/O."""
    def __init__(self, result):
        self._result = result
        self.calls = []

        class _Cfg:
            target_space = "mired_residual"
        class _Model:
            cfg = _Cfg()
        self.model = _Model()

    def predict_rgb(self, rgb, as_shot_temp, camera=None, as_shot_tint=0.0):
        self.calls.append((as_shot_temp, as_shot_tint, camera))
        return self._result


def _predictor_with_fake_x10(monkeypatch, result, tmp_path):
    """A real StylePredictor with everything except _wb_x10 short-circuited off, and
    _wb_x10 replaced by a fake that needs no model weights or GPU."""
    from app.training import predict as predict_mod

    class _Bare(predict_mod.StylePredictor):
        def __init__(self):
            self._ridge = None
            self._onnx = None
            self.schema = predict_mod.FeatureSchema()
            self._learned = set()
            self._constants = {}
            self._routes = {}
            self._v4 = None
            self._wb_x10 = _FakeX10Predictor(result)

    p = _Bare()
    # A real, tiny, readable image — _maybe_wb_x10 does `cv2.imread` before anything else.
    import cv2
    img_path = tmp_path / "prev.jpg"
    cv2.imwrite(str(img_path), np.full((16, 16, 3), 128, dtype=np.uint8))
    return p, str(img_path)


def test_wb_x10_tint_is_marked_absolute_not_delta(monkeypatch, tmp_path):
    """The core of Bug B: wb_x10's tint must come back flagged as absolute so the
    resolver can never mistake it for a delta-to-add-to-as-shot."""
    result = _FakeBlendedResult(temp=4800.0, tint=45.0, confidence=0.9)
    p, preview = _predictor_with_fake_x10(monkeypatch, result, tmp_path)

    base = StylePrediction(0.0, 0.0, 0.0, 0.5, "ridge", {})
    out = p._maybe_wb_x10(base, preview, as_shot_temp=5000.0, as_shot_tint=10.0, meta=None)

    assert out.tint_is_absolute is True
    assert out.tint_delta == pytest.approx(45.0)          # stored verbatim, NOT re-derived
    assert out.temp_delta == pytest.approx(4800.0 - 5000.0)  # temp IS converted to a delta
    assert out.source == "ridge+x10"


def test_default_prediction_is_not_marked_absolute():
    """Every OTHER producer (ridge/ONNX/V4) must be completely unaffected — the default
    stays False so their existing delta semantics are untouched."""
    assert StylePrediction(0.0, 0.0, 0.0, 0.5, "ridge", {}).tint_is_absolute is False


# --------------------------------------------------------------------------------- #
# Safety validation (spec §10): reject, never silently clamp-and-trust
# --------------------------------------------------------------------------------- #

@pytest.mark.parametrize("bad_temp,bad_tint", [
    (float("nan"), 10.0),
    (5000.0, float("inf")),
    (999999.0, 10.0),           # impossible Kelvin
    (5000.0, -99999.0),         # impossible tint
])
def test_implausible_wb_x10_prediction_is_rejected_not_clamped(monkeypatch, tmp_path, bad_temp, bad_tint):
    result = _FakeBlendedResult(temp=bad_temp, tint=bad_tint, confidence=0.95)
    p, preview = _predictor_with_fake_x10(monkeypatch, result, tmp_path)

    base = StylePrediction(1.0, 2.0, 3.0, 0.5, "ridge", {})
    out = p._maybe_wb_x10(base, preview, as_shot_temp=5000.0, as_shot_tint=10.0, meta=None)

    # Rejected -> the PRIOR prediction is kept verbatim, not a clamped version of the bad one.
    assert out.temp_delta == 1.0
    assert out.tint_delta == 2.0
    assert out.tint_is_absolute is False
    assert out.source == "ridge"


def test_a_plausible_wb_x10_prediction_is_accepted():
    """Sanity check that the validation above isn't rejecting everything."""
    pass  # covered by test_wb_x10_tint_is_marked_absolute_not_delta


# --------------------------------------------------------------------------------- #
# Target-space assertion (spec §3): fail loudly, never silently reinterpret
# --------------------------------------------------------------------------------- #

def test_known_target_spaces_matches_what_the_decoder_actually_handles():
    """X10Model._decode_pred only branches on ("mired","mired_residual") vs. everything
    else (kelvin_delta) — these three names are the only things it was ever written to
    interpret correctly."""
    assert set(KNOWN_WB_X10_TARGET_SPACES) == {"kelvin_delta", "mired", "mired_residual"}


def test_load_wb_x10_refuses_an_unrecognised_target_space(monkeypatch, tmp_path):
    from app.training import predict as predict_mod

    monkeypatch.setenv("CULLEDIT_WB_X10", "1")
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"not a real checkpoint, just needs to exist")
    monkeypatch.setattr(predict_mod, "_wb_x10_path", lambda: ckpt)

    class _FakeLoadedModel:
        class cfg:
            target_space = "some_future_space_this_code_has_never_seen"

    class _FakeLoadedPredictor:
        model = _FakeLoadedModel()

    class _FakeX10PredictorModule:
        @classmethod
        def load(cls, path):
            return _FakeLoadedPredictor()

    import sys, types
    fake_mod = types.ModuleType("wb_x10.inference.predict")
    fake_mod.X10Predictor = _FakeX10PredictorModule
    monkeypatch.setitem(sys.modules, "wb_x10.inference.predict", fake_mod)

    result = predict_mod._load_wb_x10()
    assert result is None, "an unrecognised target_space must refuse to activate, not guess"


def test_load_wb_x10_accepts_a_known_target_space(monkeypatch, tmp_path):
    from app.training import predict as predict_mod

    monkeypatch.setenv("CULLEDIT_WB_X10", "1")
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"placeholder")
    monkeypatch.setattr(predict_mod, "_wb_x10_path", lambda: ckpt)

    class _FakeLoadedModel:
        class cfg:
            target_space = "mired_residual"

    class _FakeLoadedPredictor:
        model = _FakeLoadedModel()

    class _FakeX10PredictorModule:
        @classmethod
        def load(cls, path):
            return _FakeLoadedPredictor()

    import sys, types
    fake_mod = types.ModuleType("wb_x10.inference.predict")
    fake_mod.X10Predictor = _FakeX10PredictorModule
    monkeypatch.setitem(sys.modules, "wb_x10.inference.predict", fake_mod)

    result = predict_mod._load_wb_x10()
    assert result is not None


# --------------------------------------------------------------------------------- #
# Bug A: the batch path must reach wb_x10/V4, not only the no-preview fallback
# --------------------------------------------------------------------------------- #

class _RidgePred:
    source, temp_delta, tint_delta, confidence, exposure = "ridge", 0.0, 0.0, 0.5, 0.0
    exposure_delta = 0.0
    develop = {}
    tint_is_absolute = False
    def absolute_sliders(self):
        return {}


class _BatchAwarePredictor:
    """Mirrors StylePredictor's PUBLIC shape closely enough to exercise resolver.py's
    wiring, while recording whether _maybe_v4/_maybe_wb_x10 were actually reached for a
    frame that HAS a preview_path — the exact thing Bug A silently skipped."""
    def __init__(self):
        from app.training.features import FeatureSchema
        self.schema = FeatureSchema()
        self._onnx = None
        self.maybe_v4_calls = []
        self.maybe_wb_x10_calls = []

    def learned_targets(self):
        return set()

    def predict_batch_from_features(self, feats):
        return [_RidgePred() for _ in range(len(feats))]

    def predict_from_preview(self, *a, **k):
        return _RidgePred()

    def _apply_routes(self, pred, preview_path, meta):
        return pred

    def _maybe_v4(self, pred, preview_path, meta):
        self.maybe_v4_calls.append(preview_path)
        return pred

    def _maybe_wb_x10(self, pred, preview_path, as_shot_temp, as_shot_tint, meta):
        self.maybe_wb_x10_calls.append((preview_path, as_shot_temp, as_shot_tint))
        pred.temp_delta = 123.0     # a visible marker that this path was actually taken
        pred.tint_delta = 45.0
        pred.tint_is_absolute = True
        pred.source = "wb_x10"
        return pred


def test_resolve_job_calls_wb_x10_for_a_frame_that_has_a_preview(monkeypatch, tmp_path):
    """THE regression test for Bug A. Every existing WB resolver test in this suite sets
    preview_path=None, which is exactly why this gap was never caught: it only exercises
    the (correct) no-preview fallback. This one gives the frame a real preview path and
    asserts the batch path still reaches _maybe_wb_x10."""
    fake_predictor = _BatchAwarePredictor()
    monkeypatch.setattr(resolver, "StylePredictor", lambda *a, **k: fake_predictor)
    monkeypatch.setattr(resolver, "auto_tone", lambda *a, **k: {})
    monkeypatch.setattr(resolver, "_ensure_wb_tags", lambda job: None)
    monkeypatch.setattr(type(fake_predictor.schema), "extract",
                        lambda self, path, meta=None: np.zeros(4, dtype=np.float32))

    class _L3:
        temp_delta = tint_delta = 0.0
        def as_debug(self):
            return {}
    monkeypatch.setattr(resolver.layer3, "refine", lambda *a, **k: _L3())

    import cv2
    img_path = tmp_path / "prev.jpg"
    cv2.imwrite(str(img_path), np.full((8, 8, 3), 128, dtype=np.uint8))

    f = Frame(raw_path="/x/0.CR3", basename="0")
    f.wb.temp_from_raw = 5000.0
    f.wb.color_temp_as_shot = 5000.0
    f.wb.tint_from_raw = 10.0
    f.cluster_id = 0
    f.preview_path = str(img_path)          # <-- the exact thing every other test avoids
    job = Job(id="x10regress", source_folder="/x", frames=[f])

    resolver.resolve_job(job)

    assert fake_predictor.maybe_wb_x10_calls, (
        "resolve_job's batch path must reach _maybe_wb_x10 for a frame WITH a preview_path — "
        "this is the exact bug that left wb_x10 (and V4) inert for almost every real photo.")
    call_preview, call_temp, call_tint = fake_predictor.maybe_wb_x10_calls[0]
    assert call_preview == str(img_path)
    assert call_temp == pytest.approx(5000.0)
    assert fake_predictor.maybe_v4_calls, "the same gap applied to _maybe_v4 (V4 was also inert)"


def test_resolve_job_does_not_double_apply_wb_x10_for_the_no_preview_fallback(monkeypatch, tmp_path):
    """A frame WITHOUT a preview goes through predict_from_preview (which itself calls
    _maybe_wb_x10 internally, exactly as before) — the batch-path fix must not ALSO call
    it a second time for that frame."""
    fake_predictor = _BatchAwarePredictor()
    monkeypatch.setattr(resolver, "StylePredictor", lambda *a, **k: fake_predictor)
    monkeypatch.setattr(resolver, "auto_tone", lambda *a, **k: {})
    monkeypatch.setattr(resolver, "_ensure_wb_tags", lambda job: None)

    class _L3:
        temp_delta = tint_delta = 0.0
        def as_debug(self):
            return {}
    monkeypatch.setattr(resolver.layer3, "refine", lambda *a, **k: _L3())

    f = Frame(raw_path="/x/0.CR3", basename="0")
    f.wb.temp_from_raw = 5000.0
    f.wb.color_temp_as_shot = 5000.0
    f.wb.tint_from_raw = 10.0
    f.cluster_id = 0
    f.preview_path = None
    job = Job(id="noprevfallback", source_folder="/x", frames=[f])

    resolver.resolve_job(job)

    # predict_from_preview is the mock's own stub (_RidgePred, no wb_x10 marker) — the
    # batch-path loop must NOT separately invoke _maybe_wb_x10 for this frame.
    assert fake_predictor.maybe_wb_x10_calls == [], (
        "a no-preview frame must be touched by wb_x10 at most once (inside "
        "predict_from_preview), never a second time from the batch-path loop")


# --------------------------------------------------------------------------------- #
# Mired conversion (spec §5) — direct, at the extremes
# --------------------------------------------------------------------------------- #

@pytest.mark.parametrize("k", [2500, 3000, 4000, 5000, 6000, 7000, 10000])
def test_kelvin_mired_round_trip_at_every_required_temperature(k):
    from wb_space import kelvin_to_mired, mired_to_kelvin
    m = kelvin_to_mired(float(k))
    back = mired_to_kelvin(m)
    assert back == pytest.approx(k, rel=1e-6)


def test_mired_is_the_reciprocal_scale_not_kelvin_arithmetic():
    from wb_space import kelvin_to_mired
    # A fixed mired DELTA is NOT a fixed Kelvin delta — the whole reason mired space
    # exists (wb_space.py's own module docstring). Assert the nonlinearity directly so a
    # future "simplify this to Kelvin arithmetic" change fails here first.
    d_2500_2600 = kelvin_to_mired(2600.0) - kelvin_to_mired(2500.0)
    d_9900_10000 = kelvin_to_mired(10000.0) - kelvin_to_mired(9900.0)
    assert abs(d_2500_2600) > abs(d_9900_10000) * 10, (
        "a 100K step must move mired MUCH more at 2500K than at 10000K — "
        "if this fails, mired and Kelvin have been conflated somewhere")


def test_residual_decode_sign_convention_matches_encode():
    """A positive residual must decode to a WARMER (lower-K... i.e. higher-mired is
    cooler) result consistent with what encode() would have produced for that same
    warmer target — i.e. encode then decode is the identity, both directions."""
    from wb_space import WBTargetSpace
    space = WBTargetSpace(mired_mean=0.0, mired_std=50.0, tint_mean=0.0, tint_std=10.0,
                          residual=True)
    as_shot_k = np.array([5000.0])
    as_shot_tint = np.array([0.0])
    for target_k in (2500.0, 4000.0, 6000.0, 10000.0):
        y = space.encode(np.array([target_k]), np.array([20.0]), as_shot_k, as_shot_tint)
        temp_back, tint_back = space.decode(y, as_shot_k, as_shot_tint)
        assert temp_back[0] == pytest.approx(target_k, rel=1e-3)
        assert tint_back[0] == pytest.approx(20.0, abs=1e-3)


# --------------------------------------------------------------------------------- #
# Real-photo validation fix: resolve_job() wrote resolved WB into f.develop under
# 'temperature'/'tint' — develop_params.BY_NAME only recognises 'temp_delta'/
# 'tint_delta', so build_xmp() (which looks up by that registry) silently dropped both
# and every XMP sidecar got the flat default Temperature=5500/Tint=+0 regardless of
# what the resolver actually computed. 'exposure' used the right key and DID reach XMP
# — which is exactly why this was invisible: every existing delivery test builds
# f.develop by hand with the correct keys already, and every existing resolver test
# never calls build_xmp to check what actually lands in the sidecar. This is the gap
# between those two suites.
# --------------------------------------------------------------------------------- #
def test_resolved_wb_lands_in_develop_under_the_keys_xmp_actually_reads(monkeypatch, tmp_path):
    from app.training.develop_params import BY_NAME

    fake_predictor = _BatchAwarePredictor()
    monkeypatch.setattr(resolver, "StylePredictor", lambda *a, **k: fake_predictor)
    monkeypatch.setattr(resolver, "auto_tone", lambda *a, **k: {})
    monkeypatch.setattr(resolver, "_ensure_wb_tags", lambda job: None)

    class _L3:
        temp_delta = tint_delta = 0.0
        def as_debug(self):
            return {}
    monkeypatch.setattr(resolver.layer3, "refine", lambda *a, **k: _L3())

    f = Frame(raw_path="/x/0.CR3", basename="0")
    f.wb.temp_from_raw = 5000.0
    f.wb.color_temp_as_shot = 5000.0
    f.wb.tint_from_raw = 10.0
    f.cluster_id = 0
    f.preview_path = None
    job = Job(id="develkeys", source_folder="/x", frames=[f])

    resolver.resolve_job(job)

    resolved = job.frames[0]
    assert resolved.resolved_temp is not None and resolved.resolved_tint is not None
    assert "temp_delta" in resolved.develop, (
        "resolver must key the resolved Temperature as 'temp_delta' — the ONLY name "
        "develop_params.BY_NAME (and therefore build_xmp) recognises")
    assert "tint_delta" in resolved.develop
    assert resolved.develop["temp_delta"] == pytest.approx(resolved.resolved_temp)
    assert resolved.develop["tint_delta"] == pytest.approx(resolved.resolved_tint)
    # And BY_NAME must actually be able to resolve them to their crs:* attribute —
    # the assertion above alone can't catch a rename on BOTH sides at once.
    assert BY_NAME["temp_delta"].crs == "Temperature"
    assert BY_NAME["tint_delta"].crs == "Tint"


def test_resolved_wb_actually_reaches_the_written_xmp(monkeypatch, tmp_path):
    """End-to-end: resolver -> develop -> build_xmp, asserting the ACTUAL numeric
    Temperature/Tint in the sidecar — not just that SOME value was written."""
    from app.delivery.xmp import build_xmp

    fake_predictor = _BatchAwarePredictor()
    monkeypatch.setattr(resolver, "StylePredictor", lambda *a, **k: fake_predictor)
    monkeypatch.setattr(resolver, "auto_tone", lambda *a, **k: {})
    monkeypatch.setattr(resolver, "_ensure_wb_tags", lambda job: None)

    class _L3:
        temp_delta = tint_delta = 0.0
        def as_debug(self):
            return {}
    monkeypatch.setattr(resolver.layer3, "refine", lambda *a, **k: _L3())

    f = Frame(raw_path="/x/0.CR3", basename="0")
    f.wb.temp_from_raw = 5000.0
    f.wb.color_temp_as_shot = 5000.0
    f.wb.tint_from_raw = 10.0
    f.cluster_id = 0
    f.preview_path = None
    job = Job(id="devel2xmp", source_folder="/x", frames=[f])
    resolver.resolve_job(job)

    resolved = job.frames[0]
    xmp = build_xmp(resolved)
    expected_temp = int(round(resolved.resolved_temp))
    expected_tint = int(round(resolved.resolved_tint))
    assert f'crs:Temperature="{expected_temp}"' in xmp, (
        f"XMP must carry the resolver's actual Temperature ({expected_temp}), "
        f"not the flat default — got:\n{xmp}")
    assert f'crs:Tint="{expected_tint:+d}"' in xmp
    assert 'crs:Temperature="5500"' not in xmp or expected_temp == 5500
