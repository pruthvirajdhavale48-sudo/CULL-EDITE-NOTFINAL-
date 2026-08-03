"""Seal the model registry into MODELS_DIR/sealed/<name>.cev for a production build.

    python3 tools/seal_models.py --key-hex <64hex>

Each ONNX model in model_zoo.REGISTRY that exists as plaintext is encrypted to
`<registry-name>.cev` — sealed UNDER its registry name, which is exactly the id
model_zoo.load_onnx decrypts under (GCM binds the name, so the two must match). Writes
`manifest.json` (sha256 of each blob) for the runtime integrity check.

After sealing, a production build should ship ONLY models/sealed/ (the .cev files +
manifest) and DELETE the plaintext weights — otherwise the encryption bought you nothing.

The key must NOT be committed or shipped in the bundle. In production the licence server
issues it per-install (see app/security/keyring.py). This tool is the build-time sealer;
key issuance is separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import model_zoo   # noqa: E402
from app.security import vault   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-hex", required=True, help="64 hex chars = 32-byte AES-256 key")
    ap.add_argument("--delete-plaintext", action="store_true",
                    help="remove the plaintext weight after sealing (do this for release)")
    args = ap.parse_args()

    key = bytes.fromhex(args.key_hex)
    if len(key) != 32:
        print("key-hex must decode to exactly 32 bytes", file=sys.stderr)
        return 2

    out = model_zoo.SEALED_DIR
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}

    for name, spec in model_zoo.REGISTRY.items():
        if spec.kind != "onnx":
            continue                                     # only ONNX is memory-loadable today
        src = model_zoo.path_for(name)
        if src is None or not src.is_file():
            continue
        blob = vault.encrypt(src.read_bytes(), key, name)   # sealed UNDER the registry name
        (out / f"{name}.cev").write_bytes(blob)
        manifest[name] = hashlib.sha256(blob).hexdigest()
        print(f"  sealed {name:<20} {src.stat().st_size:>12,} B -> {name}.cev")
        if args.delete_plaintext:
            src.unlink()

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"\n{len(manifest)} models sealed -> {out}")
    if not args.delete_plaintext:
        print("NOTE: plaintext weights still present. Add --delete-plaintext for a release "
              "build, or the encryption is pointless.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
