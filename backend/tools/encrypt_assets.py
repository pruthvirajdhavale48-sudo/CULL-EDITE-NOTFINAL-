"""Seal models / presets / LUTs into encrypted .cev blobs for shipping.

    python3 tools/encrypt_assets.py --in models --out models_sealed --key-hex <64hex>

Produces one `<name>.cev` per asset plus `manifest.json` (sha256 of each ENCRYPTED blob,
for the runtime integrity check). Ship the .cev files and the manifest; DO NOT ship the
plaintext originals, and DO NOT commit the key.

Where the key lives is the whole ballgame (see app/security/vault.py). For a paid app the
right answer is: the key is NOT in the bundle — the licence server hands a per-install,
hardware-bound key to a validated client, which derives the asset key via HKDF. This tool
just seals the assets; keyring/keyring wiring is separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.security import vault   # noqa: E402

# Which files to seal, and the asset-id they become. Extend as needed.
SEAL_EXTS = {".onnx", ".task", ".pt", ".json", ".xmp", ".cube", ".txt"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True, help="directory of plaintext assets")
    ap.add_argument("--out", dest="dst", required=True, help="directory for .cev blobs")
    ap.add_argument("--key-hex", required=True, help="64 hex chars = 32-byte AES-256 key")
    args = ap.parse_args()

    key = bytes.fromhex(args.key_hex)
    if len(key) != 32:
        print("key-hex must decode to exactly 32 bytes", file=sys.stderr)
        return 2

    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}

    for f in sorted(src.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in SEAL_EXTS:
            continue
        # Asset id = path under src, flattened, extension dropped. Stable + traversal-free.
        name = f.relative_to(src).with_suffix("").as_posix().replace("/", "__")
        blob = vault.encrypt(f.read_bytes(), key, name)
        (dst / f"{name}.cev").write_bytes(blob)
        manifest[name] = hashlib.sha256(blob).hexdigest()
        print(f"  sealed {f.relative_to(src)}  ->  {name}.cev  ({len(blob):,} B)")

    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"\n{len(manifest)} assets sealed -> {dst}")
    print("Ship the .cev files + manifest.json. Do NOT ship the plaintext or the key.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
