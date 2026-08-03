"""Where the asset-decryption key comes from — the one honest weak point, made explicit.

The vault (vault.py) is only as strong as this. Whoever can call `asset_key()` can decrypt
every sealed asset, so the whole game is keeping the key OUT of the shipped bundle and
releasing it only to a validated install.

Sources, best-first:

  1. A provider registered at RUNTIME by the licence layer (`set_key_provider`). This is
     the production path: after the licence server validates the install (hardware-bound,
     nonce-signed) it hands back a per-install secret, and the licence layer registers a
     provider that HKDF-derives the asset key from it. The key never rests on disk.

  2. `CULLEDIT_ASSET_KEY` env var (64 hex). For CI / your own sealing+smoke-test only.

  3. Nothing -> `None`. The caller then falls back to plaintext assets (dev/unsealed
     builds) instead of crashing. A SEALED production build ships no plaintext, so "no key"
     there simply means the protected feature is unavailable until the licence check runs —
     which is the correct, fail-closed behaviour.

The key is cached in a bytearray so it can be wiped on logout/shutdown (`clear`).
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Callable, Optional

log = logging.getLogger("cullandedit.keyring")

_lock = threading.Lock()
_provider: Optional[Callable[[], bytes]] = None
_cached: Optional[bytearray] = None


def set_key_provider(fn: Optional[Callable[[], bytes]]) -> None:
    """Register (or clear) the runtime key source. Called by the licence layer once an
    install is validated. Passing None + clear() forgets the key (logout)."""
    global _provider
    with _lock:
        _provider = fn


def _from_env() -> Optional[bytes]:
    hexkey = os.environ.get("CULLEDIT_ASSET_KEY")
    if not hexkey:
        return None
    try:
        k = bytes.fromhex(hexkey.strip())
    except ValueError:
        return None
    return k if len(k) == 32 else None


def asset_key() -> Optional[bytes]:
    """The 32-byte AES-256 asset key, or None if no source can provide one.

    Lazy + cached: a run that never opens a sealed asset never fetches a key, so the key
    can come from a network call that only fires on demand.
    """
    global _cached
    with _lock:
        if _cached is not None:
            return bytes(_cached)
        key: Optional[bytes] = None
        if _provider is not None:
            try:
                k = _provider()
                if isinstance(k, (bytes, bytearray)) and len(k) == 32:
                    key = bytes(k)
            except Exception as e:                 # a failed licence call must not crash us
                log.debug("key provider failed: %s", e)
        if key is None:
            key = _from_env()
        if key is None:
            return None
        _cached = bytearray(key)
        return bytes(_cached)


def clear() -> None:
    """Forget and wipe the cached key (logout / shutdown / licence revoked)."""
    global _cached
    with _lock:
        if _cached is not None:
            from .vault import zeroize
            zeroize(_cached)
            _cached = None
