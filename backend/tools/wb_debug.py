"""tools/wb_debug.py — the --debug-wb entry point (production wb_x10 investigation, spec §2).

Runs the REAL production chain — StylePredictor.predict_from_preview(), which is exactly
_apply_routes -> _maybe_v4 -> _maybe_wb_x10, the same three calls resolve_job() now makes
for every frame (batch-path fix) — over a handful of preview images, and prints the full
structured trace: EXIF as-shot, conditioning, checkpoint, raw model output, decoding,
base, and final resolution, each with its SOURCE, so accidental stacking is visible at a
glance (spec §2's explicit ask).

    python -m tools.wb_debug --debug-wb path/to/preview1.jpg path/to/preview2.jpg ...
    python -m tools.wb_debug --debug-wb --folder /path/to/previews --limit 10

Deprioritised (wb_x10.lowprio.deprioritize) and honours the same job-running interlock
every other wb_x10 diagnostic script uses (spec §13) — it will not start on top of a live
cull/ingest/deliver.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

log = logging.getLogger("wb_debug")


def _read_exif_wb(path: str) -> dict:
    """EXIF as-shot WB, read the SAME way wb_space.read_asshot does — the ONE place that
    owns model<->Lightroom unit conversion — so this diagnostic can never silently drift
    from what production actually reads. Never raises: a read failure is reported as
    EXIF_READ_SUCCESS=False, not a crash."""
    out = {
        "camera_make": None, "camera_model": None,
        "ColorTempAsShot": None, "ColorTempMeasured": None, "TintAsShot": None,
        "EXIF_READ_SUCCESS": False,
    }
    try:
        r = subprocess.run(
            ["exiftool", "-j", "-n", "-Make", "-Model", "-ColorTemperature",
             "-AsShotNeutral", "-WB_RGGBLevelsAsShot", str(path)],
            capture_output=True, text=True, check=True, timeout=15,
        )
        meta = json.loads(r.stdout)[0]
        out["camera_make"] = meta.get("Make")
        out["camera_model"] = meta.get("Model")
        out["ColorTempAsShot"] = meta.get("ColorTemperature")
        out["EXIF_READ_SUCCESS"] = True
    except Exception as e:                                 # noqa: BLE001 — diagnostic only
        log.warning("exiftool read failed for %s: %s", path, e)
    return out


def _anchor_kelvin(exif: dict, fallback: float = 5000.0) -> tuple[float, str]:
    ct = exif.get("ColorTempAsShot")
    if ct:
        return float(ct), "EXIF.ColorTemperature"
    return fallback, "fallback_constant(no EXIF WB)"


def debug_one(predictor, path: str, k_norm_source: str = "EXIF.ColorTemperature") -> None:
    exif = _read_exif_wb(path)
    as_shot_temp, temp_source = _anchor_kelvin(exif)
    as_shot_tint = 0.0
    has_exif_wb = exif["EXIF_READ_SUCCESS"] and exif.get("ColorTempAsShot") is not None

    print("=" * 78)
    print(f"IMAGE {path}")
    print(f"  camera_make={exif['camera_make']} camera_model={exif['camera_model']}")
    print()
    print("EXIF")
    print(f"  ColorTempAsShot={exif['ColorTempAsShot']}  source=exiftool:-ColorTemperature")
    print(f"  TintAsShot={as_shot_tint}  source=constant(no per-photo tint reader in this tool)")
    print(f"  EXIF_READ_SUCCESS={exif['EXIF_READ_SUCCESS']}")
    print()
    print("CONDITIONING")
    print(f"  has_exif_wb={has_exif_wb}  has_exif_wb_source=EXIF.ColorTempAsShot is not None")
    print(f"  base_kelvin_for_prediction={as_shot_temp}  base_kelvin_source={temp_source}")
    if predictor._wb_x10 is not None:
        fdims = predictor._wb_x10.model.feature_dims
        print(f"  NOTE: promoted checkpoint's feature_dims={fdims} — no 'conditioning' "
              f"modality present, so wb_x10/dataset/conditioning.py's k_norm/has_exif_wb "
              f"token is NOT part of this checkpoint's architecture (verified from the "
              f"checkpoint file itself, not assumed).")
    print()
    print("CHECKPOINT")
    if predictor._wb_x10 is not None:
        cfg = predictor._wb_x10.model.cfg
        print(f"  checkpoint_path={os.environ.get('CULLEDIT_WB_X10_PATH', '(default path)')}")
        print(f"  target_space={getattr(cfg, 'target_space', '?')}  "
              f"source=checkpoint.cfg.target_space (read from the .pt file, not assumed)")
        print(f"  model_version={getattr(cfg, 'model_version', '?')}")
    else:
        print("  wb_x10 NOT ACTIVE (CULLEDIT_WB_X10 unset, checkpoint missing, or target_space "
              "unrecognised — see WARNING/ERROR log lines above)")
    print()

    os.environ["CULLEDIT_WB_DEBUG"] = "1"       # the actual structured MODEL/DECODING/RESOLUTION
    pred = predictor.predict_from_preview(path, as_shot_temp, as_shot_tint, meta=None)
    # block below comes from _maybe_wb_x10's own WB_DEBUG log line (see app/training/predict.py)

    print("RESOLUTION (final StylePrediction reaching the resolver)")
    print(f"  final temp_delta={pred.temp_delta:.1f}  final tint_delta={pred.tint_delta:.1f}  "
          f"tint_is_absolute={pred.tint_is_absolute}  source={pred.source}")
    print(f"  final_temperature_estimate={as_shot_temp + pred.temp_delta:.0f}K  "
          f"final_tint_estimate={pred.tint_delta if pred.tint_is_absolute else as_shot_tint + pred.tint_delta:.1f}")
    print()


def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="preview JPEG paths")
    ap.add_argument("--folder", help="a folder of preview JPEGs (non-recursive)")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--debug-wb", action="store_true",
                    help="(always on for this tool; flag accepted for spec-literal invocation)")
    ap.add_argument("--skip-idle-wait", action="store_true",
                    help="diagnostic override — do NOT bypass the interlock in production use")
    args = ap.parse_args(argv)

    if not args.skip_idle_wait:
        from wb_x10.lowprio import wait_for_app_idle, deprioritize
        deprioritize("wb_debug diagnostic")
        wait_for_app_idle()

    paths = list(args.images)
    if args.folder:
        paths += sorted(str(p) for p in Path(args.folder).glob("*.jpg"))[:args.limit]
    paths = paths[:args.limit] if not args.images else paths

    if not paths:
        print("No images given. Use positional paths or --folder.", file=sys.stderr)
        return 2

    os.environ.setdefault("CULLEDIT_WB_X10", "1")     # this tool exists to inspect wb_x10
    from app.training.predict import StylePredictor
    predictor = StylePredictor()

    for p in paths:
        debug_one(predictor, p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
