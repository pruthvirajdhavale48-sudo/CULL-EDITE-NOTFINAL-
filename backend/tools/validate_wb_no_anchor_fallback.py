"""Offline-mode simulation for the reverted no-anchor WB estimate (see
tests/test_wb_no_anchor_estimate_reverted.py for the full writeup of why it was
reverted). Kept so the same measurement can be re-run if a future, better-signalled
version of the estimate is proposed — don't re-enable writing WB with no anchor without
re-running this and beating the numbers recorded in the test.

For real RAW files whose originals ARE reachable, computes:
  (1) the TRUE as-shot anchor (rawpy camera_whitebalance neutral) — the ground truth the
      has_anchor=True path would have used, and
  (2) what the EV/flash-bucket + Layer 3 estimate would have produced, using ONLY the
      EXIF fields and preview pixels a no-RAW job actually has — the RAW file itself is
      used only to get the preview and EXIF, never its as-shot reading, mirroring
      exactly what a no-anchor job sees in production.

Read-only, inference-only: no training, no writes to any catalog or RAW file. Excludes
any path containing "kishor" (the held-out WB eval set) by construction.

Usage:
    python tools/validate_wb_no_anchor_fallback.py <dir> [<dir> ...] [--n-per-dir 60]
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingest import exif as exifmod
from app.wb import layer3
from app.wb.scene_classifier import _ev as scene_ev, _flash_fired as scene_flash
from app.wb.wb_scene_priors import (EV_INDOOR_MAX, EV_OUTDOOR_MIN,
                                    INDOOR_TEMP_MIN_K, INDOOR_TEMP_MAX_K,
                                    OUTDOOR_TEMP_MIN_K, OUTDOOR_TEMP_MAX_K)

RAW_EXTS = ("*.ARW", "*.CR3", "*.NEF", "*.RAF", "*.CR2")


def true_stratum(as_shot_temp: float) -> str:
    if as_shot_temp < 4200:
        return "indoor"
    if as_shot_temp >= 5200:
        return "outdoor"
    return "mixed"


def fallback_bucket(exif_dict: dict):
    if scene_flash(exif_dict):
        return "indoor"
    ev = scene_ev(exif_dict)
    if ev is None:
        return None
    if ev <= EV_INDOOR_MAX:
        return "indoor"
    if ev >= EV_OUTDOOR_MIN:
        return "outdoor"
    return None


def fallback_estimate(bucket: str, preview_path, exif_dict: dict):
    lo, hi = ((INDOOR_TEMP_MIN_K, INDOOR_TEMP_MAX_K) if bucket == "indoor"
             else (OUTDOOR_TEMP_MIN_K, OUTDOOR_TEMP_MAX_K))
    base_t, base_i, method = (lo + hi) / 2.0, 0.0, "none"
    if preview_path:
        r = layer3.refine(str(preview_path), has_face=False, exif=exif_dict)
        method = getattr(r, "method", "none")
        if method != "none":
            base_t += float(r.temp_delta)
            base_i += float(r.tint_delta)
    return (min(hi, max(lo, base_t)), min(25.0, max(-25.0, base_i)), method)


def sample_raw_files(dirs: list[str], n_per_dir: int) -> list[Path]:
    import random
    random.seed(42)
    out: list[Path] = []
    for d in dirs:
        files: list[Path] = []
        for ext in RAW_EXTS:
            files += [p for p in Path(d).rglob(ext) if "kishor" not in str(p).lower()]
        random.shuffle(files)
        out += files[:n_per_dir]
    return out


def run(paths: list[Path], preview_dir: Path) -> list[dict]:
    preview_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in paths:
        if not p.exists():
            continue
        try:
            rec = subprocess.run(["exiftool", "-j", "-n", "-Model", "-Aperture", "-ShutterSpeed",
                                  "-ISO", "-Flash", str(p)], capture_output=True, text=True)
            j = json.loads(rec.stdout)[0]
        except Exception:
            continue
        camera = j.get("Model")
        exif_dict = {"iso": j.get("ISO"), "shutter": j.get("ShutterSpeed"),
                    "aperture": j.get("Aperture"), "flash": j.get("Flash")}

        anchor = exifmod.raw_white_balance(p)
        if not anchor or anchor.get("temp_from_raw") is None:
            continue
        as_shot_temp = anchor["temp_from_raw"]
        as_shot_tint = anchor.get("tint_from_raw", 0.0)

        preview_path = preview_dir / f"{p.stem}.jpg"
        if not preview_path.exists():
            got = exifmod.extract_preview(p, preview_dir)
            preview_path = Path(got) if got else None

        bucket = fallback_bucket(exif_dict)
        if bucket is None:
            continue  # would be left untouched -> no comparison to make
        f_temp, f_tint, method = fallback_estimate(bucket, preview_path, exif_dict)
        stratum = true_stratum(as_shot_temp)
        misclassified = ((bucket == "indoor" and stratum == "outdoor") or
                         (bucket == "outdoor" and stratum == "indoor"))
        rows.append(dict(camera=camera, path=str(p), as_shot_temp=as_shot_temp,
                         as_shot_tint=as_shot_tint, fallback_temp=f_temp, fallback_tint=f_tint,
                         bucket=bucket, stratum=stratum, misclassified=misclassified,
                         abs_diff_temp=abs(f_temp - as_shot_temp),
                         abs_diff_tint=abs(f_tint - as_shot_tint), l3_method=method,
                         via_flash=bool(scene_flash(exif_dict)), ev=scene_ev(exif_dict)))
    return rows


def report(rows: list[dict]) -> None:
    if not rows:
        print("No classifiable frames in the sample.")
        return
    print(f"\nUsable (classifiable) frames: {len(rows)}")
    print(f"median |fallback_temp - as_shot_temp| = "
         f"{statistics.median(r['abs_diff_temp'] for r in rows):.0f} K")
    print(f"median |fallback_tint - as_shot_tint| = "
         f"{statistics.median(r['abs_diff_tint'] for r in rows):.2f}")
    print(f"bucket misclassification rate = "
         f"{sum(r['misclassified'] for r in rows) / len(rows):.1%}")

    by_cam = defaultdict(list)
    for r in rows:
        by_cam[r["camera"]].append(r)
    print(f"\n{'camera':22s} {'n':>4s} {'med|dT|':>8s} {'med|dTint|':>10s} {'miscls%':>8s}")
    for cam, rs in sorted(by_cam.items(), key=lambda kv: -len(kv[1])):
        print(f"{cam:22s} {len(rs):4d} "
             f"{statistics.median(r['abs_diff_temp'] for r in rs):8.0f} "
             f"{statistics.median(r['abs_diff_tint'] for r in rs):10.2f} "
             f"{sum(r['misclassified'] for r in rs) / len(rs):8.1%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--n-per-dir", type=int, default=60)
    ap.add_argument("--out", default=None, help="write per-frame rows to this JSON path")
    args = ap.parse_args()

    paths = sample_raw_files(args.dirs, args.n_per_dir)
    print(f"Sampled {len(paths)} RAW files across {len(args.dirs)} director{'y' if len(args.dirs)==1 else 'ies'} "
         "(kishor excluded)")
    rows = run(paths, Path(__file__).with_name("_wb_validation_previews"))
    report(rows)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))
        print(f"\nFull rows written to {args.out}")


if __name__ == "__main__":
    main()
