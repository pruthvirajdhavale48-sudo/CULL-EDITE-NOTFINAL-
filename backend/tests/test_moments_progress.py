"""'Identifying key moments' is a real CLIP pass over every photo in batches — measured
on a real 1,781-photo job, it held the cull progress bar parked at one fixed checkpoint,
indistinguishable from hung, for the whole time this step actually ran (no progress_cb
existed inside it at all). These tests pin that progress_cb is now threaded through and
called once per batch, without changing what classify_moments returns.
"""
from __future__ import annotations

from app.culling.moments import MOMENT_WEIGHTS, classify_moments


def test_progress_cb_is_called_once_per_batch(monkeypatch):
    import app.culling.moments as moments_mod

    # No real CLIP model in the test env — _get_moment_model() returns None, so
    # _moment_batch's own loop never runs. Fake a model so the batch loop executes.
    class _FakeTorch:
        class no_grad:
            def __enter__(self): return self
            def __exit__(self, *a): return False
        @staticmethod
        def stack(xs):
            return _FakeTensor(len(xs))

    class _FakeTensor:
        def __init__(self, n): self.n = n
        def to(self, dev): return self
        def norm(self, dim=-1, keepdim=True): return self
        def __truediv__(self, other): return self
        def __matmul__(self, other): return self
        def __rmul__(self, other): return self
        @property
        def T(self): return self
        def softmax(self, dim=-1): return self
        def cpu(self): return self
        def numpy(self):
            import numpy as np
            # one row per image, uniform score over MOMENT_WEIGHTS keys
            keys = list(MOMENT_WEIGHTS.keys())
            return np.tile(1.0 / len(keys), (self.n, len(keys)))

    class _FakeModel:
        def encode_image(self, x):
            return x

    def fake_get_model():
        keys = list(MOMENT_WEIGHTS.keys())
        return (_FakeModel(), lambda im: im, _FakeTensor(len(keys)), keys, "cpu", _FakeTorch())

    monkeypatch.setattr(moments_mod, "_get_moment_model", fake_get_model)

    class _FakeImage:
        def convert(self, mode): return self
    monkeypatch.setattr(moments_mod, "Image", None, raising=False)
    import PIL.Image as PILImage
    monkeypatch.setattr(PILImage, "open", lambda p: _FakeImage())

    paths = [f"/x/{i}.jpg" for i in range(70)]   # 3 batches at batch=32 (32,32,6)
    calls = []
    result = classify_moments(paths, {}, progress_cb=lambda bi, n: calls.append((bi, n)))

    assert calls == [(1, 3), (2, 3), (3, 3)]
    assert len(result) == 70


def test_no_progress_cb_is_perfectly_fine():
    """Every existing caller (and any test) that doesn't pass progress_cb must be
    completely unaffected — the parameter is additive."""
    result = classify_moments([], {})
    assert result == {}
