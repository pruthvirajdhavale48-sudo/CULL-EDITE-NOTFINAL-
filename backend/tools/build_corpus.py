"""Phase 1 — build a MULTI-WEDDING training corpus.

Why this exists. Every model so far was trained on ONE wedding, and the three-unseen-
wedding validation showed exactly what that produces: a model that carries one shoot's
centre into the next and is wrong by the difference. Highlights scored R2 0.005 and was
9.9% worse than a constant on new work.

The fix is not a better feature or a bigger backbone — measured, DINOv2 bought +10% over
the classical features and still did not beat a constant. The fix is showing the model how
the photographer's choices MOVE BETWEEN WEDDINGS, which needs many weddings.

Selection rule, applied to every catalog on the machine:
  Smart Previews present, >= 300 edited photos, and highlights/shadows/whites std >= 5
  (i.e. real per-photo movement, not a synchronised preset).
Aftershoot-dominated catalogs fail that last test on their own — kishor test 1/2/3 have
whites std 0.00 — so no exclusion list is needed; the data disqualifies them.
"""
import sys, json, time
sys.path.insert(0, "/Volumes/Work/CULL&EDIT/backend")
import numpy as np
from app.training.admin_train import _gather_jobs, _decode_samples, _build_registries
from app.training.features import FeatureSchema, SCHEMA_V2
from app.training.develop_params import TARGET_NAMES

S = "/private/tmp/claude-501/-Volumes-Work-CULL-EDIT/0fe5b371-37df-4089-a3a4-ad042260079e/scratchpad"
corpus = json.load(open(f"{S}/corpus.json"))
paths = [c["path"] for c in corpus]
print(f"{len(paths)} catalogs, {sum(c['n'] for c in corpus)} edited photos", flush=True)

# ONE registry across every wedding, so a camera means the same column everywhere.
jobs_all = _gather_jobs(paths)
cam, lens = _build_registries(jobs_all)
schema = FeatureSchema(version=SCHEMA_V2, use_lens=False, camera_slots=cam.slots,
                       lens_slots=lens.slots, n_camera_slots=cam.width, n_lens_slots=lens.width)
print(f"schema dim {schema.dim}  ({len(cam.slots)} cameras across all weddings)", flush=True)
json.dump(schema.to_dict(), open(f"{S}/corpus_schema.json", "w"))

out = {}
t0 = time.time()
for ci, c in enumerate(corpus):
    jobs = _gather_jobs([c["path"]])
    samples = _decode_samples(jobs, schema=schema)
    if not samples:
        print(f"  SKIP {c['name'][:40]}: no decodable samples", flush=True); continue
    X = np.stack([s.features for s in samples])
    Y = np.full((len(samples), len(TARGET_NAMES)), np.nan, dtype=np.float32)
    M = np.zeros_like(Y, dtype=bool)
    for i, s in enumerate(samples):
        for j, n in enumerate(TARGET_NAMES):
            if n in (s.missing or set()) or n in (s.parse_failed or set()):
                continue
            v = (s.values or {}).get(n)
            if v is not None:
                Y[i, j] = float(v); M[i, j] = True
    key = c["name"]
    out[f"X|{key}"] = X; out[f"Y|{key}"] = Y; out[f"M|{key}"] = M
    out[f"B|{key}"] = np.array([s.basename for s in samples])
    el = time.time() - t0
    print(f"  [{ci+1}/{len(corpus)}] {c['name'][:38]:<40} {len(samples):>5} samples  "
          f"{el/60:.1f} min elapsed", flush=True)

np.savez_compressed(f"{S}/corpus.npz", **out)
print(f"\nsaved {len([k for k in out if k.startswith('X|')])} weddings, "
      f"{sum(v.shape[0] for k,v in out.items() if k.startswith('X|'))} photos", flush=True)
print("DONE_CORPUS", flush=True)
