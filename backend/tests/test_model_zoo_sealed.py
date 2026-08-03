"""model_zoo loads models from the encrypted vault (memory only) when sealed, and falls
back to plaintext otherwise — without ever crashing."""
from __future__ import annotations

import hashlib
import importlib
import json

import numpy as np
import pytest

pytest.importorskip("cryptography")
pytest.importorskip("onnxruntime")

KEY_HEX = "55" * 32


def _tiny_onnx() -> bytes:
    """A minimal valid ONNX model (identity) as bytes, so the test needs no weights on disk."""
    onnx = pytest.importorskip("onnx")
    from onnx import helper, TensorProto
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    node = helper.make_node("Identity", ["x"], ["y"])
    graph = helper.make_graph([node], "g", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model.SerializeToString()


@pytest.fixture
def zoo(tmp_path, monkeypatch):
    """model_zoo pointed at a throwaway MODELS_DIR, with one registered test model."""
    monkeypatch.setenv("CULLEDIT_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("CULLEDIT_ASSET_KEY", KEY_HEX)
    import app.config as cfg
    importlib.reload(cfg)
    import app.model_zoo as mz
    importlib.reload(mz)
    from app import model_zoo as ModelZoo

    # Register a test model and drop its plaintext weight in.
    ModelZoo.REGISTRY["t_model"] = ModelZoo.ModelSpec(
        "t_model", "onnx", "t/t.onnx", "test", "test")
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "t.onnx").write_bytes(_tiny_onnx())
    from app.security import keyring
    keyring.clear()
    yield ModelZoo
    ModelZoo.REGISTRY.pop("t_model", None)
    keyring.clear()


def _seal(mz, key_hex=KEY_HEX):
    from app.security import vault
    mz.SEALED_DIR.mkdir(parents=True, exist_ok=True)
    blob = vault.encrypt((mz.path_for("t_model")).read_bytes(),
                         bytes.fromhex(key_hex), "t_model")
    (mz.SEALED_DIR / "t_model.cev").write_bytes(blob)
    (mz.SEALED_DIR / "manifest.json").write_text(
        json.dumps({"t_model": hashlib.sha256(blob).hexdigest()}))
    mz._sessions.clear(); mz._vault_tried = False; mz._vault = None


def test_plaintext_when_not_sealed(zoo):
    s = zoo.load_onnx("t_model")
    assert s is not None and s.get_inputs()[0].name == "x"


def test_sealed_loads_from_memory(zoo):
    _seal(zoo)
    s = zoo.load_onnx("t_model")
    assert s is not None, "sealed model failed to load from the vault"
    # ...and it really ran from the encrypted blob (inference still works).
    out = s.run(None, {"x": np.array([[1.0, 2.0]], dtype=np.float32)})
    assert np.allclose(out[0], [[1.0, 2.0]])


def test_sealed_but_no_key_fails_closed(zoo, monkeypatch):
    _seal(zoo)
    monkeypatch.delenv("CULLEDIT_ASSET_KEY", raising=False)
    from app.security import keyring
    keyring.clear()
    zoo._sessions.clear(); zoo._vault_tried = False; zoo._vault = None
    assert zoo.load_onnx("t_model") is None       # unavailable, not a crash, not plaintext


def test_tampered_sealed_blob_is_refused(zoo):
    _seal(zoo)
    p = zoo.SEALED_DIR / "t_model.cev"
    b = bytearray(p.read_bytes()); b[len(b) // 2] ^= 1; p.write_bytes(b)
    zoo._sessions.clear(); zoo._vault_tried = False; zoo._vault = None
    assert zoo.load_onnx("t_model") is None       # integrity/GCM refuses it


def test_wrong_key_cannot_decrypt(zoo, monkeypatch):
    _seal(zoo, key_hex="66" * 32)                 # sealed with a DIFFERENT key
    zoo._sessions.clear(); zoo._vault_tried = False; zoo._vault = None
    from app.security import keyring
    keyring.clear()
    assert zoo.load_onnx("t_model") is None        # env key 0x55 can't open a 0x66 blob


def test_is_available_true_for_sealed(zoo):
    _seal(zoo)
    zoo._vault_tried = False; zoo._vault = None
    assert zoo.is_available("t_model") is True
