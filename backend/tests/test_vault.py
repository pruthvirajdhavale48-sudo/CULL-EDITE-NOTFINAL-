"""Encrypted asset vault: real AES-256-GCM, in-memory only, tamper-evident."""
from __future__ import annotations

import hashlib
import os

import pytest

pytest.importorskip("cryptography")

from app.security import vault


KEY = b"\x11" * 32
KEY2 = b"\x22" * 32


def test_round_trips_exactly():
    data = os.urandom(4096)
    blob = vault.encrypt(data, KEY, "model")
    assert bytes(vault.decrypt(blob, KEY, "model")) == data


def test_ciphertext_is_not_the_plaintext():
    data = b"AI PROMPT: the secret sauce" * 20
    blob = vault.encrypt(data, KEY, "prompt")
    assert data not in blob                      # nothing readable in the container
    assert blob[:4] == vault.MAGIC


def test_wrong_key_fails_opaquely():
    blob = vault.encrypt(b"secret", KEY, "x")
    with pytest.raises(vault.VaultError) as e:
        vault.decrypt(blob, KEY2, "x")
    assert "resource unavailable" in str(e.value)   # no detail leaked


def test_tampered_blob_is_rejected():
    """GCM authentication: flip one byte anywhere -> decryption refuses, never garbage."""
    blob = bytearray(vault.encrypt(b"payload" * 50, KEY, "m"))
    blob[len(blob) // 2] ^= 0x01
    with pytest.raises(vault.VaultError):
        vault.decrypt(bytes(blob), KEY, "m")


def test_name_is_authenticated_so_blobs_cannot_be_swapped():
    """A cheap asset renamed over an expensive one must fail, not silently substitute."""
    blob = vault.encrypt(b"cheap", KEY, "free_model")
    with pytest.raises(vault.VaultError):
        vault.decrypt(blob, KEY, "licensed_model")   # same key, different name -> fail


def test_zeroize_actually_wipes():
    buf = bytearray(b"\xAB" * 64)
    vault.zeroize(buf)
    assert bytes(buf) == b"\x00" * 64


def test_plaintext_context_manager_wipes_on_exit():
    blob = vault.encrypt(b"transient", KEY, "t")
    pt = vault.Plaintext(vault.decrypt(blob, KEY, "t"), "t")
    with pt:
        assert bytes(pt.data) == b"transient"
    assert bytes(pt.data) == b"\x00" * len(b"transient")


# --- Vault directory API --------------------------------------------------------
def test_vault_opens_named_asset(tmp_path):
    (tmp_path / "style.cev").write_bytes(vault.encrypt(b"weights", KEY, "style"))
    v = vault.Vault(tmp_path, key_provider=lambda: KEY)
    with v.open("style") as pt:
        assert bytes(pt.data) == b"weights"


def test_key_provider_is_lazy(tmp_path):
    """An app that never touches a protected asset never materialises the key — so the key
    can come from a network licence check that only fires on demand."""
    calls = {"n": 0}

    def provider():
        calls["n"] += 1
        return KEY

    v = vault.Vault(tmp_path, key_provider=provider)
    assert calls["n"] == 0                        # nothing opened yet -> key untouched
    (tmp_path / "a.cev").write_bytes(vault.encrypt(b"x", KEY, "a"))
    v.open("a").close()
    v.open("a").close()
    assert calls["n"] == 1                        # fetched once, then cached


def test_manifest_detects_a_swapped_encrypted_file(tmp_path):
    good = vault.encrypt(b"real", KEY, "m")
    (tmp_path / "m.cev").write_bytes(good)
    manifest = {"m": hashlib.sha256(good).hexdigest()}
    v = vault.Vault(tmp_path, key_provider=lambda: KEY, manifest=manifest)
    v.open("m").close()                           # matches -> fine

    # Attacker replaces the encrypted blob with a different (validly-encrypted) one.
    (tmp_path / "m.cev").write_bytes(vault.encrypt(b"evil", KEY, "m"))
    with pytest.raises(vault.VaultError):
        v.open("m")                               # manifest hash mismatch -> refused


def test_path_traversal_is_refused(tmp_path):
    v = vault.Vault(tmp_path, key_provider=lambda: KEY)
    for bad in ("../secrets", "a/b", "..\\x", ".hidden"):
        with pytest.raises(vault.VaultError):
            v.open(bad)


def test_bad_key_length_is_rejected(tmp_path):
    (tmp_path / "a.cev").write_bytes(vault.encrypt(b"x", KEY, "a"))
    v = vault.Vault(tmp_path, key_provider=lambda: b"tooshort")
    with pytest.raises(vault.VaultError):
        v.open("a")


def test_derive_key_is_deterministic_and_32_bytes():
    k1 = vault.derive_key(b"licence-secret", b"salt-abc")
    k2 = vault.derive_key(b"licence-secret", b"salt-abc")
    k3 = vault.derive_key(b"licence-secret", b"salt-xyz")
    assert len(k1) == 32 and k1 == k2 and k1 != k3
