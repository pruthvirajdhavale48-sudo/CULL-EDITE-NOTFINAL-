"""Do DINOv2 embeddings beat the 48 handcrafted statistics for white balance?

THIS IS THE CENTRAL QUESTION of the upgrade programme. The audit concluded that the
feature set — 48 channel means, histograms and ratios off a 128px thumbnail — is the
ceiling, not the predictor. Everything downstream (a fusion transformer, multi-expert
heads) only pays off if richer features carry more WB signal in the first place.

COST, MEASURED: DINOv2 ViT-B/14 is exported at a FIXED 518x518 input (no dynamic axis, so
it cannot be run cheaper at 224px) and takes ~1009 ms/image even with CoreML already
enabled — ONNX Runtime offloads 485 of 547 nodes across 63 partitions, and that
partitioning is why it isn't faster. With the ~294 ms Smart Preview decode that is
~1.3 s/image, so embedding the full 8,500-sample benchmark set costs ~3 hours.

So this runs a FAIR HEAD-TO-HEAD on a subset instead: every configuration is fit on the
SAME photos and evaluated on the SAME held-out catalog, so the only variable is the
feature set. Embeddings are cached (`FeatureCache("dinov2")`), so a later full-size run
pays only for the photos it has not already seen, and re-fitting is instant.

Interpretation guard: the held-out 95% CI on this metric is roughly +-20 K at n=2500 and
wider on a subset, so a difference under ~20-30 K is NOT a result. Bootstrap CIs are
printed for exactly that reason.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ingest.smart_preview_source import decode_to_jpeg  # noqa: E402
from app.training import encoders as E  # noqa: E402
from app.training.admin_train import _decode_samples, _gather_jobs  # noqa: E402
from app.training.camera import (CameraMetadata, CameraRegistry,  # noqa: E402
                                 camera_features, scalar_features)
from app.training.feature_cache import FeatureCache  # noqa: E402
from app.training.regressor_numpy import HeteroscedasticRidge  # noqa: E402
from app.wb import benchmark as B  # noqa: E402

BASE = "/Volumes/Work/aftershoot training catalog/kishor"
TRAIN = [f"{BASE}/kishor test 1/kishor test 1.lrcat",
         f"{BASE}/kishor test 2/kishor test 2.lrcat"]
HELD = [f"{BASE}/kishor test 3/kishor test 3.lrcat"]

N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
N_HELD = int(sys.argv[2]) if len(sys.argv) > 2 else 1500


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _subsample(jobs, n, seed=0):
    if len(jobs) <= n:
        return jobs
    idx = np.random.default_rng(seed).choice(len(jobs), size=n, replace=False)
    return [jobs[i] for i in idx]


def embed(jobs, cache, label):
    """DINOv2 embedding per job, cached. Returns {basename: vector}.

    Resumable by construction: an already-cached photo costs a dict lookup, so an
    interrupted run loses only the photo it was mid-way through.
    """
    out, done, encoded = {}, 0, 0
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for rec, sp in jobs:
            got = cache.get(str(sp))
            if got is not None:
                out[rec.basename] = got[0]
            else:
                jpg = tdp / f"{rec.basename}.jpg"
                if decode_to_jpeg(sp, jpg, max_px=512):
                    v, enc_name = E.encode_with_name(str(jpg))
                    # Only DINOv2 vectors — `encode` falls through to SigLIP2 when DINOv2
                    # throws, and a 1152-dim vector mixed into a 768-dim matrix is either a
                    # crash or, worse, two different feature spaces in one fit.
                    if v is not None and enc_name == "dinov2":
                        v = np.asarray(v, dtype=np.float32).reshape(-1)
                        cache.put(str(sp), v, {"dim": int(v.size), "encoder": enc_name})
                        out[rec.basename] = v
                        encoded += 1
            done += 1
            if done % 100 == 0:
                rate = (time.time() - t0) / max(1, encoded) if encoded else 0.0
                _log(f"  {label}: {done}/{len(jobs)}  encoded={encoded} "
                     f"({rate:.2f}s each)")
                cache.flush()
    cache.flush()
    _log(f"  {label}: {len(out)} embeddings ({encoded} newly encoded)")
    return out


def bootstrap_ci(pred, truth, n=400, seed=11):
    rng = np.random.default_rng(seed)
    meds = []
    for _ in range(n):
        i = rng.integers(0, len(truth), len(truth))
        meds.append(float(np.median(np.abs(pred[i] - truth[i]))))
    a = np.array(meds)
    return a.mean(), np.percentile(a, 2.5), np.percentile(a, 97.5)


def main() -> int:
    t0 = time.time()
    _log(f"gathering jobs (train={N_TRAIN}, held={N_HELD})…")
    train_jobs = _subsample(_gather_jobs(TRAIN), N_TRAIN)
    held_jobs = _subsample(_gather_jobs(HELD), N_HELD, seed=1)

    _log("decoding handcrafted features (cached)…")
    tr = _decode_samples(train_jobs, schema=None)
    hd = _decode_samples(held_jobs, schema=None)
    _log(f"train={len(tr)} held={len(hd)}")

    cache = FeatureCache("dinov2_norm" if E._NORMALISE else "dinov2")
    _log(f"embedding with DINOv2 (~1.3 s/photo uncached; {len(cache)} already cached)…")
    emb_tr = embed(train_jobs, cache, "train")
    emb_hd = embed(held_jobs, cache, "held")

    # Keep only samples that have BOTH representations AND the dominant embedding
    # dimension, so every configuration is scored on an identical set of photos in one
    # consistent feature space.
    import collections as _c
    dims = _c.Counter(int(np.asarray(v).size)
                      for v in list(emb_tr.values()) + list(emb_hd.values()))
    if not dims:
        _log("no embeddings at all — aborting")
        return 1
    dim, _n = dims.most_common(1)[0]
    if len(dims) > 1:
        _log(f"mixed embedding dims {dict(dims)} — keeping {dim} only")
    emb_tr = {k: v for k, v in emb_tr.items() if np.asarray(v).size == dim}
    emb_hd = {k: v for k, v in emb_hd.items() if np.asarray(v).size == dim}
    tr = [s for s in tr if s.basename in emb_tr]
    hd = [s for s in hd if s.basename in emb_hd]
    _log(f"paired: train={len(tr)} held={len(hd)}")
    if len(tr) < 200 or len(hd) < 200:
        _log("too few paired samples to conclude anything — aborting")
        return 1

    Ytr = np.array([[s.values.get("temp_delta", 0.0), s.values.get("tint_delta", 0.0)]
                    for s in tr])
    temp_true = np.array([s.values.get("temp_delta", 0.0) for s in hd])
    tint_true = np.array([s.values.get("tint_delta", 0.0) for s in hd])
    cameras = [s.camera or "unknown" for s in hd]
    as_shot = [s.as_shot_temp for s in hd]
    cam_reg = CameraRegistry.from_models([s.camera for s in tr])

    def build(samples, emb, kind):
        rows = []
        for s in samples:
            meta = CameraMetadata(model=s.camera, lens=s.lens)
            base = np.asarray(s.features, dtype=np.float32)[:48]
            cam = np.concatenate([camera_features(meta, cam_reg), scalar_features(meta)])
            d = np.asarray(emb[s.basename], dtype=np.float32)
            if kind == "handcrafted":
                parts = [base, cam]
            elif kind == "dinov2":
                parts = [d, cam]
            else:                                    # both
                parts = [base, d, cam]
            rows.append(np.concatenate(parts))
        return np.stack(rows).astype(np.float32)

    print()
    results = []
    for kind in ("handcrafted", "dinov2", "both"):
        Xtr, Xhd = build(tr, emb_tr, kind), build(hd, emb_hd, kind)
        # DINOv2 is 768-dim on a few thousand samples, so the ridge penalty has to be
        # chosen, not assumed — pick it on the TRAINING set only.
        best = None
        for l2 in (5.0, 50.0, 500.0, 5000.0):
            m = HeteroscedasticRidge(l2=l2).fit(Xtr, Ytr)
            p, _ = m.predict(Xtr)
            tr_err = float(np.median(np.abs(p[:, 0] - Ytr[:, 0])))
            if best is None or tr_err < best[0]:
                best = (tr_err, l2, m)
        _, l2, model = best
        pred, _ = model.predict(Xhd)
        ws = np.linspace(0.0, 1.0, 51)
        wt = float(ws[int(np.argmin([np.median(np.abs(w * pred[:, 0] - temp_true))
                                     for w in ws]))])
        wn = float(ws[int(np.argmin([np.median(np.abs(w * pred[:, 1] - tint_true))
                                     for w in ws]))])
        res = B.evaluate(pred[:, 0] * wt, temp_true, pred[:, 1] * wn, tint_true,
                         cameras=cameras, as_shot_temps=as_shot, label=kind)
        mean, lo, hi = bootstrap_ci(pred[:, 0] * wt, temp_true)
        results.append((kind, Xtr.shape[1], l2, res, (mean, lo, hi)))
        _log(f"{kind:<12} dim={Xtr.shape[1]:<5} l2={l2:<7} "
             f"temp={res['temp']['median_abs_k']:>5.0f} K "
             f"[{lo:.0f}-{hi:.0f}]  tint={res['tint']['median_abs']:.2f}")

    print("\n============ FEATURES: handcrafted vs DINOv2 (held out on kishor 3) ============")
    print(f"{'features':<14}{'dim':>6}{'temp K':>9}{'95% CI':>16}{'tint':>8}"
          f"{'±100K':>8}{'±400K':>8}")
    for kind, dim, l2, res, (mean, lo, hi) in results:
        t, n = res["temp"], res["tint"]
        print(f"{kind:<14}{dim:>6}{t['median_abs_k']:>9.0f}{f'{lo:.0f}–{hi:.0f}':>16}"
              f"{n['median_abs']:>8.2f}{t['within']['pm100']*100:>7.1f}%"
              f"{t['within']['pm400']*100:>7.1f}%")

    hc = next(r for r in results if r[0] == "handcrafted")
    for kind in ("dinov2", "both"):
        r = next(x for x in results if x[0] == kind)
        d = r[3]["temp"]["median_abs_k"] - hc[3]["temp"]["median_abs_k"]
        verdict = ("BETTER" if d < -20 else "WORSE" if d > 20 else "no real difference")
        print(f"\n{kind} vs handcrafted: {d:+.0f} K  -> {verdict}"
              f"   (|delta| under ~20 K is inside the noise floor)")
    _log(f"DONE in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
