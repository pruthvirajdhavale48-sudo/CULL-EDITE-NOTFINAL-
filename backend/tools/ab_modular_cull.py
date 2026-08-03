"""A/B the modular culling layer against the photographer's OWN keeps.

Runs the real cull_job twice on the same frames — legacy (CULLEDIT_MODULAR_CULL off) vs
modular (on) — and scores each config's Selected set against ground truth = the frames the
photographer actually rated 5x or picked. Whichever config's Selected better matches the
real keeps is the better culler. This is the validation that decides whether to flip the
modular default on.

History is sandboxed to a temp CULLEDIT_DATA_DIR so this can never pollute real runs.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

# Sandbox History BEFORE importing anything that resolves the data dir.
_SANDBOX = tempfile.mkdtemp(prefix="ab_cull_")
os.environ["CULLEDIT_DATA_DIR"] = _SANDBOX
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from app.training.admin_train import _gather_jobs  # noqa: E402
from app.ingest.smart_preview_source import decode_to_jpeg  # noqa: E402
from app.culling.preference import read_keep_labels  # noqa: E402
from app.ingest.job_model import Frame, Job  # noqa: E402
import app.culling.service as service  # noqa: E402

CAT = "/Volumes/Work/aftershoot training catalog/kishor/kishor test 1/kishor test 1.lrcat"
N = int(os.environ.get("AB_N", "1200"))          # consecutive photos, bursts kept intact


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _build_frames(tmpdir: Path):
    jobs = _gather_jobs([CAT])[:N]
    labels = read_keep_labels(CAT)
    frames, kept = [], set()
    for k, (rec, sp) in enumerate(jobs):
        out = tmpdir / f"{rec.basename}.jpg"
        if not decode_to_jpeg(sp, out, max_px=512):
            continue
        frames.append(Frame(raw_path=f"{rec.basename}.CR3", basename=rec.basename,
                            preview_path=str(out), capture_epoch=float(k), cluster_id=0))
        lab = labels.get(rec.basename)
        if lab and lab.keep is not None and lab.keep >= 1.0:   # 5-star or pick = a real keep
            kept.add(rec.basename)
    return frames, kept


def _selected(frames, modular: bool) -> set:
    service._MODULAR_CULL = modular
    job = Job(name=f"ab_{modular}", source_folder="/tmp",
              frames=[Frame(**{**f.__dict__}) for f in frames])   # fresh copy per run
    job = service.cull_job(job, options={"detect_duplicates": True})
    return {f.basename for f in job.frames if f.bucket == "Selected"}


def _score(sel: set, kept: set) -> str:
    hit = len(sel & kept)
    prec = hit / len(sel) if sel else 0.0
    rec = hit / len(kept) if kept else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return f"selected={len(sel):4d}  hit={hit:4d}  precision={prec:.3f}  recall={rec:.3f}  F1={f1:.3f}"


def main() -> int:
    _log(f"sandbox History at {_SANDBOX}")
    with tempfile.TemporaryDirectory() as td:
        _log("decoding previews + building frames…")
        frames, kept = _build_frames(Path(td))
        _log(f"{len(frames)} frames, {len(kept)} are real keeps (5-star/pick)")
        _log("culling LEGACY (modular off)…")
        legacy = _selected(frames, modular=False)
        _log("culling MODULAR (on)…")
        modular = _selected(frames, modular=True)

    print("\n================ A/B vs the photographer's own keeps ================")
    print(f"  ground truth keeps: {len(kept)} of {len(frames)}")
    print(f"  LEGACY   {_score(legacy, kept)}")
    print(f"  MODULAR  {_score(modular, kept)}")
    print(f"  overlap legacy∩modular selected: {len(legacy & modular)}")
    _log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
