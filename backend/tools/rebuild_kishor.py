"""One-shot: rebuild the style model from scratch on all three kishor catalogs.

This is the exact operation the admin "Rebuild from scratch" checkbox triggers, run
head-less so it can go in the background. rebuild=True DISCARDS the drifted 62,225 model
and fits fresh, which (a) fixes the wrong constants (param_darks 0->35, vibrance 6.36->0),
(b) builds a CAMERA-AWARE v2 model (registry learned from these catalogs), and (c) learns
the newly-added SplitToning grade. The previous model was backed up before this ran.

READ-ONLY on the catalogs (decodes Smart Previews; never writes the .lrcat). The only
write is the model npz — the intended artifact.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.training.admin_train import train_from_catalogs  # noqa: E402

CATS = [
    "/Volumes/Work/aftershoot training catalog/kishor/kishor test 1/kishor test 1.lrcat",
    "/Volumes/Work/aftershoot training catalog/kishor/kishor test 2/kishor test 2.lrcat",
    "/Volumes/Work/aftershoot training catalog/kishor/kishor test 3/kishor test 3.lrcat",
]

_last = [0.0]


def progress(phase, done, total, msg=""):
    now = time.time()
    if phase in ("scanning", "training") or now - _last[0] > 15:   # throttle the reading spam
        _last[0] = now
        pct = (done / total * 100) if total else 0
        print(f"[{time.strftime('%H:%M:%S')}] {phase:9} {done}/{total} ({pct:4.1f}%) {msg}",
              flush=True)


def main() -> int:
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] rebuild starting on {len(CATS)} catalogs", flush=True)
    res = train_from_catalogs(CATS, progress_cb=progress, aspects=None, rebuild=True)
    dt = time.time() - t0
    print(f"\n[{time.strftime('%H:%M:%S')}] DONE in {dt/60:.1f} min", flush=True)
    print("result:", {k: res.get(k) for k in ("ok", "version", "n_samples", "catalogs", "error")},
          flush=True)
    return 0 if res.get("ok", True) and not res.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
