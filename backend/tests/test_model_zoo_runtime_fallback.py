"""Production slowness fix: a CoreML session that LOADS fine but throws on every RUN call
must be downgraded to CPU once, not retried at full CoreML-failure cost on every frame.

Measured on a real cull (user-reported): DINOv2's grouping embedding failed on every single
inference call, ~15-20s per failure, silently caught per-frame — the whole job crawled at
15-20s/frame with no visible sign why. load_onnx()'s existing CoreML->CPU fallback only
fires when the session fails to CONSTRUCT; a session that constructs but errors on run()
sails straight past it. run_onnx() is the fix: the first runtime failure evicts the session,
reloads CPU-only, and every later call (this frame's retry, and every subsequent frame)
uses that reload directly instead of hitting the CoreML failure path again.
"""
from __future__ import annotations

import pytest

from app import model_zoo


class _FailsAlwaysOnCoreML:
    """A session that reports CoreML in its providers and throws on run() every time —
    exactly the runtime-only failure mode load_onnx()'s own fallback cannot see."""
    def __init__(self):
        self.calls = 0
    def run(self, output_names, feed):
        self.calls += 1
        raise RuntimeError("CoreMLExecutionProvider::GetCapability ... error code: -1")
    def get_providers(self):
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]


class _WorksOnCPU:
    def __init__(self):
        self.calls = 0
    def run(self, output_names, feed):
        self.calls += 1
        return [f"cpu-result-{self.calls}"]
    def get_providers(self):
        return ["CPUExecutionProvider"]


@pytest.fixture(autouse=True)
def _isolated_zoo_state(monkeypatch):
    """Never touch real cached sessions or the real downgrade set between tests."""
    monkeypatch.setattr(model_zoo, "_sessions", {})
    monkeypatch.setattr(model_zoo, "_cpu_only", set())
    yield


def test_a_runtime_failure_downgrades_and_retries_once(monkeypatch):
    bad = _FailsAlwaysOnCoreML()
    good = _WorksOnCPU()
    model_zoo._sessions["fake_model"] = bad
    monkeypatch.setattr(model_zoo, "load_onnx", lambda name: good)

    result = model_zoo.run_onnx("fake_model", bad, {"x": 1})

    assert result == ["cpu-result-1"]
    assert bad.calls == 1, "must not retry the SAME doomed CoreML session more than once"
    assert "fake_model" in model_zoo._cpu_only


def test_the_second_frame_never_touches_coreml_again(monkeypatch):
    """The load-bearing behaviour: frame 2 must go straight to the CPU session, not repeat
    frame 1's CoreML failure — this is what turns 15-20s/frame into a one-time cost."""
    bad = _FailsAlwaysOnCoreML()
    good = _WorksOnCPU()
    model_zoo._sessions["fake_model"] = bad
    load_calls = []
    def fake_load(name):
        load_calls.append(name)
        return good
    monkeypatch.setattr(model_zoo, "load_onnx", fake_load)

    model_zoo.run_onnx("fake_model", bad, {"x": 1})            # frame 1: hits the failure, downgrades
    result2 = model_zoo.run_onnx("fake_model", good, {"x": 2})  # frame 2: caller already has the CPU sess

    assert bad.calls == 1
    assert good.calls == 2
    assert result2 == ["cpu-result-2"]


def test_a_genuine_per_call_failure_after_downgrade_still_raises(monkeypatch):
    """Downgrading is a ONE-TIME grace period, not a permanent swallow — a model that fails
    even on CPU (a truly bad input, not a CoreML quirk) must still raise."""
    class _AlwaysFails:
        def run(self, output_names, feed):
            raise RuntimeError("still broken")
        def get_providers(self):
            return ["CPUExecutionProvider"]
    always_bad = _AlwaysFails()
    model_zoo._cpu_only.add("fake_model")   # simulate: already downgraded by an earlier frame

    with pytest.raises(RuntimeError, match="still broken"):
        model_zoo.run_onnx("fake_model", always_bad, {"x": 1})


def test_load_onnx_strips_coreml_for_a_downgraded_model(monkeypatch):
    """The reload path load_onnx() takes after a runtime downgrade must not put CoreML back
    in the chain — otherwise every reload re-triggers the same slow failure."""
    from app import providers as providers_mod
    monkeypatch.setattr(providers_mod, "onnxruntime_available", lambda: True)
    monkeypatch.setattr(model_zoo, "is_available", lambda name: True)
    monkeypatch.setattr(providers_mod, "provider_chain_for_session",
                        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    model_zoo._cpu_only.add("dinov2")

    captured_chain = {}
    class _FakeSession:
        def __init__(self, *a, providers=None, **k):
            captured_chain["chain"] = providers
        def get_providers(self):
            return captured_chain["chain"]

    import sys, types
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.InferenceSession = _FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(model_zoo, "_sealed_path", lambda name: None)
    monkeypatch.setattr(model_zoo, "path_for", lambda name: "/fake/dinov2.onnx")

    model_zoo.load_onnx("dinov2")
    assert "CoreMLExecutionProvider" not in captured_chain["chain"]
