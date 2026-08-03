"""Does the lens one-hot actually help white balance — and at what minimum support?

WHY THIS EXISTS. Fixing the camera registry (which used to discard 8 of 31 bodies
alphabetically) also stopped the LENS registry truncating, and the feature vector jumped
from 92 to 205 dims. MEASURED on kishor 1: 176 distinct lens strings over 19,995 frames,
of which 29 appear exactly ONCE and 62 appear four times or fewer. A one-hot column backed
by a single sample cannot generalise — it fits that sample's residual. That is a plausible
reason camera-awareness now buys only 17 K (444 -> 427) while making tint WORSE
(8.21 -> 9.18).

Plausible is not measured, so this measures it. Every configuration is fit on the SAME
cached 48-dim image features and evaluated on the SAME held-out catalog, so the only thing
that varies is the lens encoding.

Runs in seconds on a warm feature cache; the first run pays the ~45-minute decode once.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.training.admin_train import _decode_samples, _gather_jobs  # noqa: E402
from app.training.camera import (CameraMetadata, CameraRegistry,  # noqa: E402
                                 LensRegistry, camera_features,
                                 lens_features, scalar_features)
from app.training.regressor_numpy import HeteroscedasticRidge  # noqa: E402
from app.wb import benchmark as B  # noqa: E402

BASE = "/Volumes/Work/aftershoot training catalog/kishor"
TRAIN = [f"{BASE}/kishor test 1/kishor test 1.lrcat",
         f"{BASE}/kishor test 2/kishor test 2.lrcat"]
HELD = [f"{BASE}/kishor test 3/kishor test 3.lrcat"]
N_TRAIN, N_HELD = 6000, 2500


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _subsample(jobs, n, seed=0):
    if len(jobs) <= n:
        return jobs
    idx = np.random.default_rng(seed).choice(len(jobs), size=n, replace=False)
    return [jobs[i] for i in idx]


def _encode(samples, cam_reg, lens_reg, use_lens: bool, use_camera: bool = True):
    """Rebuild the feature matrix from the SAME cached 48-dim base vectors.

    The base features never change between configurations — only the one-hot half does —
    so this is pure numpy and costs nothing.
    """
    rows = []
    for s in samples:
        meta = CameraMetadata(model=s.camera, lens=s.lens)
        parts = [np.asarray(s.features, dtype=np.float32)[:48]]
        if use_camera:
            parts.append(camera_features(meta, cam_reg))
        if use_lens:
            parts.append(lens_features(meta, lens_reg))
        parts.append(scalar_features(meta))
        rows.append(np.concatenate(parts))
    return np.stack(rows).astype(np.float32)


def main() -> int:
    t0 = time.time()
    _log("gathering jobs…")
    train_jobs = _subsample(_gather_jobs(TRAIN), N_TRAIN)
    held_jobs = _subsample(_gather_jobs(HELD), N_HELD, seed=1)

    # schema=None -> the raw 48-dim image features, straight from the cache.
    _log(f"decoding {len(train_jobs)} train (cached after the first run)…")
    tr = _decode_samples(train_jobs, schema=None)
    _log(f"decoding {len(held_jobs)} held-out…")
    hd = _decode_samples(held_jobs, schema=None)
    _log(f"train={len(tr)} held={len(hd)}  ({time.time()-t0:.0f}s)")

    Ytr = np.array([[s.values.get("temp_delta", 0.0), s.values.get("tint_delta", 0.0)]
                    for s in tr])
    temp_true = np.array([s.values.get("temp_delta", 0.0) for s in hd])
    tint_true = np.array([s.values.get("tint_delta", 0.0) for s in hd])
    cameras = [s.camera or "unknown" for s in hd]
    as_shot = [s.as_shot_temp for s in hd]

    # Registries come from the TRAINING catalogs only — a lens seen only in the held-out
    # set must encode as unknown, exactly as it would in production.
    cam_reg = CameraRegistry.from_models([s.camera for s in tr])
    train_lenses = [s.lens for s in tr]

    configs = [
        ("no lens columns", None, False),
        ("lens, min_support=1 (all 176)", 1, True),
        ("lens, min_support=5", 5, True),
        ("lens, min_support=20", 20, True),
        ("lens, min_support=100", 100, True),
    ]

    results = []
    for label, ms, use_lens in configs:
        lens_reg = (LensRegistry.from_models(train_lenses, min_support=ms)
                    if use_lens else LensRegistry())
        Xtr = _encode(tr, cam_reg, lens_reg, use_lens)
        Xhd = _encode(hd, cam_reg, lens_reg, use_lens)
        model = HeteroscedasticRidge(l2=5.0).fit(Xtr, Ytr)
        pred, _ = model.predict(Xhd)

        # Evaluate at the blend the resolver would actually pick for this config.
        ws = np.linspace(0.0, 1.0, 51)
        wt = float(ws[int(np.argmin([np.median(np.abs(w * pred[:, 0] - temp_true))
                                     for w in ws]))])
        wn = float(ws[int(np.argmin([np.median(np.abs(w * pred[:, 1] - tint_true))
                                     for w in ws]))])
        res = B.evaluate(pred[:, 0] * wt, temp_true, pred[:, 1] * wn, tint_true,
                         cameras=cameras, as_shot_temps=as_shot, label=label)
        n_lens = len(lens_reg.slots) if use_lens else 0
        results.append((label, Xtr.shape[1], n_lens, wt, wn, res))
        _log(f"{label:<32} dim={Xtr.shape[1]:<4} lenses={n_lens:<4} "
             f"temp={res['temp']['median_abs_k']:>6.0f} K  tint={res['tint']['median_abs']:>5.2f}")

    print("\n================ LENS ENCODING — held out on kishor 3 ================")
    print(f"{'config':<32}{'dim':>5}{'lenses':>8}{'temp K':>9}{'tint':>8}"
          f"{'±100K':>8}{'±400K':>8}")
    for label, dim, n_lens, wt, wn, res in results:
        t, n = res["temp"], res["tint"]
        print(f"{label:<32}{dim:>5}{n_lens:>8}{t['median_abs_k']:>9.0f}"
              f"{n['median_abs']:>8.2f}{t['within']['pm100']*100:>7.1f}%"
              f"{t['within']['pm400']*100:>7.1f}%")

    best = min(results, key=lambda r: r[5]["temp"]["median_abs_k"])
    print(f"\nbest temperature: {best[0]}  ({best[5]['temp']['median_abs_k']:.0f} K)")
    best_tint = min(results, key=lambda r: r[5]["tint"]["median_abs"])
    print(f"best tint       : {best_tint[0]}  ({best_tint[5]['tint']['median_abs']:.2f})")

    baseline = B.load_baseline(Path(__file__).resolve().parents[1] / "data" / "wb_baseline.json")
    if baseline:
        print(f"\ncurrent baseline: {baseline['temp']['median_abs_k']:.0f} K / "
              f"{baseline['tint']['median_abs']:.2f} tint")
    _log(f"DONE in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
