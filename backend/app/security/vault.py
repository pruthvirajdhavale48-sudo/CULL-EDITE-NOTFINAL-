"""Encrypted asset vault — AES-256-GCM, decrypt to memory only.

Wraps AI models, presets, LUTs and config as authenticated-encrypted blobs on disk and
hands them back only as in-memory bytes. Nothing decrypted is ever written to disk by this
module, and the plaintext buffer is best-effort zeroized when the caller is done with it.

HONEST SCOPE — read this before trusting it too far:

  * This RAISES the cost of extracting your assets; it does not make it impossible. To
    decrypt in memory the process must hold the key, so an attacker who controls the
    machine (debugger, memory dump of a running process) can recover both the key and the
    plaintext. That is a law of client-side software, not a bug here. The real barrier to
    that attack is the macOS hardened runtime + notarization (which blocks debugger attach
    and code injection on a signed build), NOT this file.

  * "Never on disk" has one true exception in this app: `exiftool` and some RAW tools take
    a file PATH, not bytes. ONNX Runtime CAN load a model from bytes
    (`InferenceSession(blob)`), so models stay memory-only; anything that genuinely needs a
    path must use a tmpfs / securely-deleted temp, which is a weaker guarantee. Don't claim
    "nothing readable on disk" as an absolute — it isn't.

  * GCM is authenticated: a tampered blob fails to decrypt (bad tag) rather than yielding
    garbage. That gives you integrity (spec #9/#11) on the encrypted resources for free.

Key management is deliberately pluggable (`key_provider`) so the weakest link — where the
key comes from — is explicit and swappable. The strongest option for a paid app is to have
the licence server release a per-install key only after a valid, hardware-bound licence
check, so a copied app bundle can't self-decrypt. See app/security/keyring.py.
"""
from __future__ import annotations

import ctypes
import hashlib
import hmac
import logging
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

log = logging.getLogger("cullandedit.vault")

MAGIC = b"CEV1"          # container magic + version
NONCE_LEN = 12           # 96-bit nonce, the GCM standard
KEY_LEN = 32             # AES-256
_HEADER = struct.Struct(">4sB")   # magic, flags


class VaultError(Exception):
    """Decryption or integrity failure. Deliberately vague — see _fail()."""


def _fail() -> "VaultError":
    # Never leak WHY (bad tag vs bad magic vs wrong key vs truncated) — that detail helps
    # an attacker and helps no legitimate user. One opaque error for every failure.
    return VaultError("resource unavailable")


def zeroize(buf: bytearray) -> None:
    """Best-effort wipe of a mutable buffer in place.

    Best-effort is the honest word: Python may have copied the bytes (interning, GC moves,
    the source `bytes` object) beyond our reach, and only a `bytearray` can be mutated at
    all. Use bytearrays for plaintext, wipe them here, and don't pretend the copies the
    runtime made are gone.
    """
    if not isinstance(buf, bytearray):
        return
    n = len(buf)
    if n:
        ctypes.memset((ctypes.c_char * n).from_buffer(buf), 0, n)


@dataclass
class Plaintext:
    """A decrypted asset that wipes itself. Use as a context manager.

        with vault.open("style_model") as pt:
            sess = onnxruntime.InferenceSession(bytes(pt.data))
        # pt.data is zeroized here
    """
    data: bytearray
    name: str

    def __enter__(self) -> "Plaintext":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        zeroize(self.data)


def encrypt(plaintext: bytes, key: bytes, name: str) -> bytes:
    """Build one sealed container: MAGIC | flags | nonce | GCM(ciphertext+tag).

    The asset NAME is bound in as GCM associated-data, so a blob can't be silently swapped
    for another one (rename `cheap_model.cev` over `licensed_model.cev` -> auth failure).
    """
    if len(key) != KEY_LEN:
        raise ValueError("key must be 32 bytes (AES-256)")
    nonce = os.urandom(NONCE_LEN)
    aad = MAGIC + name.encode("utf-8")
    ct = AESGCM(key).encrypt(nonce, plaintext, aad)
    return _HEADER.pack(MAGIC, 0) + nonce + ct


def decrypt(blob: bytes, key: bytes, name: str) -> bytearray:
    """Authenticate + decrypt to a mutable bytearray. Raises the opaque error on any fault.

    Returns a bytearray (not bytes) so the caller can zeroize it — see Plaintext.
    """
    try:
        magic, _flags = _HEADER.unpack_from(blob, 0)
        if magic != MAGIC:
            raise _fail()
        off = _HEADER.size
        nonce = blob[off:off + NONCE_LEN]
        ct = blob[off + NONCE_LEN:]
        if len(nonce) != NONCE_LEN or not ct:
            raise _fail()
        aad = MAGIC + name.encode("utf-8")
        pt = AESGCM(key).decrypt(nonce, ct, aad)   # raises on bad tag / wrong key
    except VaultError:
        raise
    except Exception:
        # Any crypto/parse failure collapses to the same opaque error.
        raise _fail()
    return bytearray(pt)


class Vault:
    """Reads sealed assets from a directory, decrypting each to memory on demand.

    `key_provider` is called ONCE, lazily, the first time an asset is opened — so an app
    that never touches a protected asset never even materialises the key, and the key can
    come from a network licence check that only runs when needed.
    """

    def __init__(self, root: Path, key_provider: Callable[[], bytes],
                 manifest: Optional[dict] = None):
        self._root = Path(root)
        self._key_provider = key_provider
        self._key: Optional[bytearray] = None
        # {name: sha256-hex} of the ENCRYPTED blobs, signed/shipped separately. Lets us
        # detect a swapped or truncated container before we even try to decrypt (spec #9).
        self._manifest = manifest or {}

    def _load_key(self) -> bytes:
        if self._key is None:
            k = self._key_provider()
            if not isinstance(k, (bytes, bytearray)) or len(k) != KEY_LEN:
                raise _fail()
            self._key = bytearray(k)
        return bytes(self._key)

    def _blob_path(self, name: str) -> Path:
        # Names are asset ids, never paths — refuse traversal.
        if "/" in name or "\\" in name or name.startswith("."):
            raise _fail()
        return self._root / f"{name}.cev"

    def open(self, name: str) -> Plaintext:
        """Decrypt asset `name` to a self-wiping in-memory buffer."""
        p = self._blob_path(name)
        try:
            blob = p.read_bytes()
        except OSError:
            raise _fail()

        expect = self._manifest.get(name)
        if expect is not None:
            got = hashlib.sha256(blob).hexdigest()
            if not hmac.compare_digest(got, expect):
                # Encrypted resource was modified/replaced on disk — refuse (spec #9/#11).
                log.warning("integrity check failed for a protected resource")
                raise _fail()

        return Plaintext(data=decrypt(blob, self._load_key(), name), name=name)

    def close(self) -> None:
        if self._key is not None:
            zeroize(self._key)
            self._key = None


def derive_key(secret: bytes, salt: bytes, info: bytes = b"cullandedit-vault") -> bytes:
    """HKDF-SHA256 -> 32-byte key. Use to turn a licence secret / device seed into a key
    without ever using the raw secret directly as the AES key."""
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    from cryptography.hazmat.primitives import hashes
    return HKDF(algorithm=hashes.SHA256(), length=KEY_LEN, salt=salt, info=info).derive(secret)
