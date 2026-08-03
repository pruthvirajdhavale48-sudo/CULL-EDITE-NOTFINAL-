"""Train the photographer PREFERENCE model on a catalog's 5-star picks.

The culler's preference model (app/culling/preference.py) is the one lever that makes culling
match THIS photographer's eye — but it was never trained. This fits it on a real catalog:
  positive (keep)  = 5-star   OR pick=+1
  negative (reject)= 0-star/unrated (not selected)  OR pick=-1
  skip             = 1–4 star (ambiguous middle)

For each labelled frame it decodes the Smart Preview, runs the REAL culling detectors
(analyze_frame) to get the same FrameSignals culling uses, turns them into the fixed
preference feature vector, then fits the L2 logistic model. It reports held-out accuracy/AUC —
so we KNOW whether it learned the taste before anything is wired into live culling.

    python tools/train_preference.py --catalog ".../eternal wedding catalog.lrcat" \
        --out models/culling/preference_personal.npz --limit 3000
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.culling.detectors import analyze_frame  # noqa: E402
from app.culling.preference import PreferenceModel, feature_vector  # noqa: E402
from app.training.admin_train import _sp_index  # noqa: E402
from app.ingest.smart_preview_source import decode_to_jpeg  # noqa: E402


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def read_binary_labels(catalog: str):
    """{basename -> 1.0 keep / 0.0 reject}. 5★|pick+ = keep; 0★/unrated|pick- = reject; 1–4★ skip."""
    uri = f"file:{Path(catalog).as_posix()}?immutable=1&mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        rows = con.execute(
            "SELECT lf.baseName, ai.pick, ai.rating "
            "FROM Adobe_images ai JOIN AgLibraryFile lf ON lf.id_local = ai.rootFile").fetchall()
    finally:
        con.close()
    labels = {}
    for base, pick, rating in rows:
        if not base:
            continue
        p = None if pick is None else int(round(float(pick)))
        r = float(rating) if rating is not None else 0.0
        if p == 1 or r >= 5:
            labels[str(base)] = 1.0
        elif p == -1 or r == 0:
            labels[str(base)] = 0.0
        # 1–4★ (without an explicit pick) are intentionally skipped
    return labels


def read_collection_labels(catalog: str):
    """{basename -> 1.0 in a collection (a curated SELECT) / 0.0 not in any}. The photographer's
    own curation, organised by scene — a cleaner keep/reject than star ratings."""
    uri = f"file:{Path(catalog).as_posix()}?immutable=1&mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        in_coll = {str(r[0]) for r in con.execute(
            "SELECT DISTINCT lf.baseName FROM AgLibraryCollectionImage ci "
            "JOIN Adobe_images ai ON ai.id_local=ci.image "
            "JOIN AgLibraryFile lf ON lf.id_local=ai.rootFile").fetchall() if r[0]}
        allb = {str(r[0]) for r in con.execute(
            "SELECT DISTINCT lf.baseName FROM Adobe_images ai "
            "JOIN AgLibraryFile lf ON lf.id_local=ai.rootFile").fetchall() if r[0]}
    finally:
        con.close()
    return {b: (1.0 if b in in_coll else 0.0) for b in allb}


def _balanced(labels, sp_index, limit, seed=0):
    rng = np.random.default_rng(seed)
    pos = [(b, 1.0) for b, y in labels.items() if y == 1.0 and b in sp_index]
    neg = [(b, 0.0) for b, y in labels.items() if y == 0.0 and b in sp_index]
    n = min(limit, len(pos), len(neg))
    rng.shuffle(pos); rng.shuffle(neg)
    return pos[:n] + neg[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out", default="models/culling/preference_personal.npz")
    ap.add_argument("--limit", type=int, default=3000, help="max frames PER class")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--labels", choices=["rating", "collection"], default="rating",
                    help="rating = 5★ vs 0★; collection = in-a-collection vs not")
    a = ap.parse_args()
    t0 = time.time()

    _log(f"reading labels ({a.labels})…")
    labels = read_collection_labels(a.catalog) if a.labels == "collection" \
        else read_binary_labels(a.catalog)
    npos = sum(1 for v in labels.values() if v == 1.0)
    _log(f"labels: {npos} keep / {len(labels)-npos} reject (5★ vs 0★)")
    _log("indexing smart previews…")
    sp_index = _sp_index(a.catalog)
    jobs = _balanced(labels, sp_index, a.limit)
    if len(jobs) < 40:
        _log(f"only {len(jobs)} labelled frames with previews — need more"); return 1
    _log(f"decoding + running culling detectors on {len(jobs)} frames "
         f"({sum(1 for _,y in jobs if y==1)} keep / {sum(1 for _,y in jobs if y==0)} reject)…")

    def _feat(job):
        base, y = job
        try:
            with TemporaryDirectory() as td:
                out = Path(td) / f"{base}.jpg"
                if not decode_to_jpeg(sp_index[base], out, max_px=1024):
                    return None
                sig = analyze_frame(str(out))
            return (feature_vector(sig), y)
        except Exception:                                # noqa: BLE001
            return None

    feats = []
    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(_feat, jobs):
            done += 1
            if r is not None:
                feats.append(r)
            if done % 500 == 0:
                _log(f"  {done}/{len(jobs)}")
    if len(feats) < 40:
        _log("too few features extracted"); return 1

    X = np.stack([f for f, _ in feats])
    y = np.array([t for _, t in feats], np.float32)
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(X))
    nval = int(len(X) * a.val_frac)
    va, tr = idx[:nval], idx[nval:]
    model = PreferenceModel.fit(X[tr], y[tr], l2=1.0)

    # held-out metrics — does it actually predict the photographer's 5-star?
    p = model.predict(X[va])
    acc = float(((p >= 0.5) == (y[va] >= 0.5)).mean())
    keep_mean = float(p[y[va] == 1].mean()) if (y[va] == 1).any() else float("nan")
    rej_mean = float(p[y[va] == 0].mean()) if (y[va] == 0).any() else float("nan")
    # AUC via rank statistic
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    npos_v = int((y[va] == 1).sum()); nneg_v = int((y[va] == 0).sum())
    auc = float((ranks[y[va] == 1].sum() - npos_v * (npos_v + 1) / 2) / (npos_v * nneg_v)) \
        if npos_v and nneg_v else float("nan")

    print(f"\n══ PREFERENCE model — held-out (n_val={len(va)}) ══")
    print(f"  accuracy {acc:.3f}   AUC {auc:.3f}")
    print(f"  mean P(keep):  on real KEEPS {keep_mean:.3f}   on real REJECTS {rej_mean:.3f}"
          f"   (separation {keep_mean-rej_mean:+.3f})")
    # most-influential features (standardised weights)
    from app.culling.preference import _SCALAR_FEATURES, _SCENES
    names = _SCALAR_FEATURES + [s.value if hasattr(s, "value") else str(s) for s in _SCENES]
    top = sorted(zip(names, model.w), key=lambda kv: -abs(kv[1]))[:8]
    print("  top features:", ", ".join(f"{n} {w:+.2f}" for n, w in top))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    print(f"\n  saved -> {out}  (trained on {len(tr)} frames)")
    verdict = "✅ learned the taste (AUC>0.65, keeps score higher)" if (auc > 0.65 and keep_mean > rej_mean) \
        else "◐ weak signal — more data / features may be needed before wiring into culling"
    print(f"  {verdict}")
    _log(f"DONE in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
