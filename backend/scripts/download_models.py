#!/usr/bin/env python3
"""Download every retouch model, verify, extract, and skip what's already present.

Usage:
    python -m scripts.download_models                 # all models, skip present
    python -m scripts.download_models --force         # re-download everything
    python -m scripts.download_models firered sam2    # only these keys
    python -m scripts.download_models --list          # show registry + presence

Models land under  <repo>/models/retouch/<key>/  (override with CULLEDIT_RETOUCH_MODELS_DIR).
MirrorPPR has no public weights, so it is reported as "supply weights by hand", never fetched.
Sources are the registry in app/retouch/config.py — override any URL/repo there or in
models/retouch/retouch.json without touching this script.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running as a plain script (python scripts/download_models.py) as well as -m.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.retouch.config import CONFIG                      # noqa: E402
from app.retouch.downloader import ensure, is_present      # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("download_models")


def _list() -> None:
    print(f"Retouch models dir: {CONFIG.models_dir}\n")
    print(f"{'key':<12} {'present':<8} {'kind':<5} {'verified':<9} source")
    print("-" * 88)
    for key, spec in CONFIG.registry.items():
        present = "yes" if is_present(spec) else "—"
        ver = "yes" if spec.verified else "UNVERIFIED"
        src = spec.source or "(supply by hand)"
        print(f"{key:<12} {present:<8} {spec.kind:<5} {ver:<9} {src}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Download retouch models (offline-first, resumable).")
    ap.add_argument("keys", nargs="*", help="only these model keys (default: all)")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--list", action="store_true", help="list registry + presence and exit")
    args = ap.parse_args()

    if args.list:
        _list()
        return 0

    keys = args.keys or list(CONFIG.registry.keys())
    ok = True
    for key in keys:
        if key not in CONFIG.registry:
            log.warning("unknown model %r — skipping", key)
            continue
        spec = CONFIG.registry[key]
        if not spec.source:
            log.info("• %-11s : no public weights — drop files into %s to enable", key, spec.dir)
            continue
        if not args.force and is_present(spec):
            log.info("• %-11s : already present — skip", key)
            continue
        if not spec.verified:
            log.info("• %-11s : source UNVERIFIED (override in retouch.json if needed): %s",
                     key, spec.source)
        log.info("• %-11s : downloading from %s …", key, spec.source)
        res = ensure(spec, force=args.force)
        if res.ok:
            log.info("  ✓ %s ready at %s", key, res.path)
        else:
            ok = False
            log.error("  ✗ %s failed: %s", key, res.error)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
