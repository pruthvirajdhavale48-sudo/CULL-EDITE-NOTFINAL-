"""DINOv2 A/B — does appending the 768-d DINOv2 embedding actually cut held-out WB error?

Upgrade rollout step (a). Leave-one-catalog-out (train kishor 1+2, hold kishor 3), ONE decode pass
with a V3 schema so each sample carries [V2 base | DINOv2 768]. Two models on the SAME split:
  - BASELINE  = the V2 columns only (what ships today).
  - +DINOv2   = full V3 vector.
We report held-out median |temp err| / |tint err| and the benchmark verdict. DECISION RULE (this
project's law): DINOv2 is enabled ONLY if it beats the V2 baseline; otherwise it stays off.

Run (subsample small — DINOv2 is ~1s/preview):  python tools/measure_dinov2_ab.py [n_train] [n_held]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CULLEDIT_UP_DINOV2_PRIMARY", "1")   # the A/B needs the embedding computed
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.training.admin_train import (_build_registries, _decode_samples,  # noqa: E402
                                      _gather_jobs)
from app.training.develop_params import TARGET_NAMES  # noqa: E402
from app.training.features import SCHEMA_V2, SCHEMA_V3, FeatureSchema  # noqa: E402
from app.training.regressor_numpy import HeteroscedasticRidge  # noqa: E402
from app.wb import benchmark as B  # noqa: E402

BASE = "/Volumes/Work/aftershoot training catalog/kishor"
TRAIN = [f"{BASE}/kishor test 1/kishor test 1.lrcat", f"{BASE}/kishor test 2/kishor test 2.lrcat"]
HELD = [f"{BASE}/kishor test 3/kishor test 3.lrcat"]
N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
N_HELD = int(sys.argv[2]) if len(sys.argv) > 2 else 600


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _sub(jobs, n, seed=0):
    if len(jobs) <= n:
        return jobs
    idx = np.random.default_rng(seed).choice(len(jobs), size=n, replace=False)
    return [jobs[i] for i in idx]


def _med(a):
    return float(np.median(np.abs(a)))


def main() -> int:
    t0 = time.time()
    train_jobs = _sub(_gather_jobs(TRAIN), N_TRAIN)
    held_jobs = _sub(_gather_jobs(HELD), N_HELD, seed=1)
    cam_reg, lens_reg = _build_registries(train_jobs)

    # V3 schema carries [V2 base | DINOv2]. The V2 baseline is exactly the first `v2_dim` columns.
    kw = dict(use_lens=False, camera_slots=cam_reg.slots, lens_slots=lens_reg.slots,
              n_camera_slots=cam_reg.width, n_lens_slots=lens_reg.width)
    v2_dim = FeatureSchema(version=SCHEMA_V2, **kw).dim
    schema = FeatureSchema(version=SCHEMA_V3, use_dinov2=True, **kw)
    _log(f"v2_dim={v2_dim}  v3_dim={schema.dim}  (DINOv2 adds {schema.dim - v2_dim})")

    _log(f"decoding {len(train_jobs)} train + {len(held_jobs)} held (DINOv2 ~1s/preview)…")
    tr = _decode_samples(train_jobs, schema=schema)
    hd = _decode_samples(held_jobs, schema=schema)
    _log(f"decoded train={len(tr)} held={len(hd)}")
    if not tr or not hd:
        _log("no samples decoded — is the catalog mounted / readable?")
        return 1

    Xtr = np.stack([s.features for s in tr])
    Xhd = np.stack([s.features for s in hd])
    Ytr = np.array([[s.values.get("temp_delta", 0.0), s.values.get("tint_delta", 0.0)] for s in tr])
    temp_true = np.array([s.values.get("temp_delta", 0.0) for s in hd])
    tint_true = np.array([s.values.get("tint_delta", 0.0) for s in hd])
    cams = [s.camera or "unknown" for s in hd]
    as_shot = [s.as_shot_temp for s in hd]

    base = HeteroscedasticRidge(l2=5.0).fit(Xtr[:, :v2_dim], Ytr)     # V2 baseline
    dino = HeteroscedasticRidge(l2=5.0).fit(Xtr, Ytr)                 # V2 + DINOv2
    pb, _ = base.predict(Xhd[:, :v2_dim])
    pd, _ = dino.predict(Xhd)

    tb, nb = _med(pb[:, 0] - temp_true), _med(pb[:, 1] - tint_true)
    td, nd = _med(pd[:, 0] - temp_true), _med(pd[:, 1] - tint_true)
    print(f"\n============ DINOv2 A/B — held-out kishor 3 (n={len(hd)}) ============")
    print(f"{'model':26}{'median |temp err| K':>20}{'median |tint err|':>20}")
    print(f"{'BASELINE (V2)':26}{tb:>20.0f}{nb:>20.2f}")
    print(f"{'+ DINOv2 (V3)':26}{td:>20.0f}{nd:>20.2f}")
    d_temp, d_tint = tb - td, nb - nd
    print(f"{'Δ (baseline − +dino)':26}{d_temp:>+20.0f}{d_tint:>+20.2f}   (positive = DINOv2 better)")

    rb = B.evaluate(pb[:, 0], temp_true, pb[:, 1], tint_true, cameras=cams, as_shot_temps=as_shot,
                    label="BASELINE V2")
    rd = B.evaluate(pd[:, 0], temp_true, pd[:, 1], tint_true, cameras=cams, as_shot_temps=as_shot,
                    label="+DINOv2 V3")
    print()
    print(B.format_report(rd))

    # DECISION — the project's law: enable only if it beats baseline (with a small margin for noise).
    better = d_temp >= 10.0 and d_tint >= -0.2
    print("\n---- verdict ----")
    if better:
        print(f"  ✅ DINOv2 REDUCES held-out temp error by {d_temp:.0f} K — worth enabling & retraining V3.")
    else:
        print(f"  ❌ DINOv2 does NOT beat V2 (Δtemp {d_temp:+.0f} K, Δtint {d_tint:+.2f}). "
              f"KEEP IT OFF (consumed=False), consistent with the DINOv2/SigLIP2 idle finding.")
    print(f"  (subsample n_train={N_TRAIN} n_held={N_HELD}; raise for a tighter number.)")
    _log(f"DONE in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
