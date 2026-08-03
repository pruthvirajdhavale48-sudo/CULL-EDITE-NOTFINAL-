"""Learn the photographer's culling TASTE from their collection selects, using DEEP features.

The earlier preference model used hand-crafted signals (sharpness/eyes/tone) and could not
separate selects from rejects (AUC ~0.56). Taste is about the LOOK of a frame — which is what
DINOv2 + SigLIP2 encode. This trains on the same collection labels but on the 2048-d
DINOv2+SigLIP2 embedding, which is the right feature for an editorial/aesthetic choice.

  keep   = photo is in one of the photographer's collections (a curated select)
  reject = photo in the same shoots but NOT selected

Reports held-out AUC — the honest test of whether deep features learn the taste. Nothing is
wired into live culling here; this only answers "is it learnable at all".

    python tools/train_taste_deep.py --catalog ".../eternal wedding catalog.lrcat" --limit 1500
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

# Keep the import surface SMALL — no culling/InsightFace stack — so the two large ViTs have
# all the RAM/MPS headroom (the heavy import is what OOM-crashed the first run).
import cv2  # noqa: E402
from editor.config import HF_CACHE, EncoderConfig  # noqa: E402
from editor.encoders.fusion import EncoderFusion  # noqa: E402
from app.culling.preference import PreferenceModel  # noqa: E402
from app.ingest.smart_preview_source import decode_to_jpeg  # noqa: E402
from app.training.admin_train import _sp_index  # noqa: E402


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def read_collection_labels(catalog: str):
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out", default="models/culling/taste_deep.npz")
    ap.add_argument("--limit", type=int, default=1500, help="max frames PER class")
    ap.add_argument("--val-frac", type=float, default=0.2)
    a = ap.parse_args()
    t0 = time.time()

    _log("reading collection labels…")
    labels = read_collection_labels(a.catalog)
    sp = _sp_index(a.catalog)
    pos = [b for b, y in labels.items() if y == 1.0 and b in sp]
    neg = [b for b, y in labels.items() if y == 0.0 and b in sp]
    rng = np.random.default_rng(0); rng.shuffle(pos); rng.shuffle(neg)
    n = min(a.limit, len(pos), len(neg))
    jobs = [(b, 1.0) for b in pos[:n]] + [(b, 0.0) for b in neg[:n]]
    if len(jobs) < 40:
        _log(f"only {len(jobs)} labelled frames with previews"); return 1
    _log(f"{n} keep + {n} reject frames — decoding + DINOv2+SigLIP2 embedding…")

    fusion = EncoderFusion(EncoderConfig(), cache_dir=HF_CACHE, device="auto")

    def _decode(job):
        b, y = job
        try:
            with TemporaryDirectory() as td:
                out = Path(td) / f"{b}.jpg"
                if not decode_to_jpeg(sp[b], out, max_px=448):
                    return None
                bgr = cv2.imread(str(out))
            return None if bgr is None else (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), y)
        except Exception:  # noqa: BLE001
            return None

    feats, ys, done = [], [], 0
    CH = 32
    with ThreadPoolExecutor(max_workers=6) as ex:
        for start in range(0, len(jobs), CH):
            chunk = [r for r in ex.map(_decode, jobs[start:start + CH]) if r is not None]
            if chunk:
                emb = fusion.embed([r[0] for r in chunk])   # (k, 2048) DINOv2+SigLIP2
                if emb is not None:
                    feats.append(emb); ys.extend(r[1] for r in chunk)
            done += CH
            if done % 320 == 0:
                _log(f"  {min(done,len(jobs))}/{len(jobs)}")

    X = np.concatenate(feats, 0); y = np.asarray(ys, np.float32)
    _log(f"embedded {len(X)} frames, dim {X.shape[1]}")
    rng = np.random.default_rng(1); idx = rng.permutation(len(X))
    nval = int(len(X) * a.val_frac); va, tr = idx[:nval], idx[nval:]
    # 2048-d -> stronger L2 to avoid overfit on ~2k samples
    model = PreferenceModel.fit(X[tr], y[tr], l2=20.0, iters=800, lr=0.5)

    p = model.predict(X[va])
    acc = float(((p >= 0.5) == (y[va] >= 0.5)).mean())
    km = float(p[y[va] == 1].mean()); rm = float(p[y[va] == 0].mean())
    order = np.argsort(p); ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    npos = int((y[va] == 1).sum()); nneg = int((y[va] == 0).sum())
    auc = float((ranks[y[va] == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else float("nan")

    print(f"\n══ DEEP TASTE model (DINOv2+SigLIP2) — held-out (n_val={len(va)}) ══")
    print(f"  accuracy {acc:.3f}   AUC {auc:.3f}")
    print(f"  mean P(keep): KEEPS {km:.3f}  REJECTS {rm:.3f}  (separation {km-rm:+.3f})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); model.save(a.out)
    print(f"  saved -> {a.out}")
    if auc >= 0.70:
        print("  ✅ DEEP features LEARN your taste — worth wiring into culling as a select-score.")
    elif auc >= 0.62:
        print("  ◐ modest signal — deep features help vs hand-crafted, but not strong yet.")
    else:
        print("  ❌ even deep features can't separate your selects — the choice isn't in the frame alone.")
    _log(f"DONE in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
