"""Quality/enhancement model manager — status + best-effort procurement.

    python tools/quality_models.py status          # what's registered, present, active
    python tools/quality_models.py fetch [names…]  # try to download ONNX weights
    python tools/quality_models.py demo <image>    # run the ensemble on one image

The learned IQA/enhancement weights are NOT vendored (licences + size). This tool records
their sources and pulls the ones that publish a direct ONNX. Anything needing a torch->ONNX
conversion prints the recipe instead of guessing. Honest by design: a model is only ACTIVE
once its weight is on disk and its flag is on — status shows exactly that.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import datasets, model_zoo, upgrade  # noqa: E402
from app.config import MODELS_DIR  # noqa: E402

# Curated sources. Direct-ONNX entries can be auto-fetched; the rest carry a conversion note.
SOURCES = {
    "nima":   {"onnx": None,
               "note": "NIMA (Google) — export from idealo/image-quality-assessment (MobileNet) "
                       "to ONNX; 10-bin aesthetic head. ~14 MB."},
    "musiq":  {"onnx": None,
               "note": "MUSIQ (google-research) — TF-Hub 'musiq/koniq-10k'; convert via tf2onnx. "
                       "Single MOS output."},
    "maniqa": {"onnx": None,
               "note": "MANIQA (IIGROUP, CVPRW'22 winner) — torch checkpoint -> torch.onnx.export "
                       "at 224. Single quality score."},
    "aimv2":  {"onnx": None,
               "note": "AIMv2 (apple/aimv2-large-patch14-224, HF) — export vision tower to ONNX. "
                       "ENCODER only; needs an aesthetic head to score."},
    "curl":   {"onnx": None,
               "note": "CURL (sjmoran/CURL) — train on MIT-Adobe FiveK (Expert C), then "
                       "torch.onnx.export. See tools/train_curl.py scaffold + app.datasets."},
}


def cmd_status(_args):
    print("── quality / enhancement MODELS ──")
    print(f"{'name':10}{'present':9}{'flag':16}{'active':8}path")
    for key in ("nima", "musiq", "maniqa", "aimv2", "curl"):
        spec = model_zoo.REGISTRY.get(key)
        if not spec:
            continue
        present = model_zoo.is_available(key)
        flag = {"nima": "iqa_ensemble", "musiq": "iqa_ensemble", "maniqa": "iqa_ensemble",
                "aimv2": "aimv2", "curl": "curl_enhance"}[key]
        en = upgrade.enabled(flag)
        active = present and en
        print(f"{key:10}{str(present):9}{flag+('' if en else '·off'):16}{str(active):8}{spec.filename}")
    print("\n── training DATASETS (not runtime models) ──")
    for d in datasets.status():
        print(f"  {d['name']:18} trains={d['trains']:12} present={d['present']}  {d['path']}")
    print("\nNote: MIT-Adobe FiveK is a DATASET — it trains CURL; it is never run on a photo.")


def cmd_fetch(args):
    names = args or list(SOURCES)
    out_dir = MODELS_DIR
    for name in names:
        src = SOURCES.get(name)
        if not src:
            print(f"[{name}] unknown"); continue
        dest = out_dir / model_zoo.REGISTRY[name].filename
        if dest.is_file():
            print(f"[{name}] already present -> {dest}"); continue
        url = src.get("onnx")
        if not url:
            print(f"[{name}] no direct ONNX. {src['note']}"); continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            print(f"[{name}] downloading {url} …")
            urllib.request.urlretrieve(url, dest)
            print(f"[{name}] saved -> {dest}")
        except Exception as e:                           # noqa: BLE001
            print(f"[{name}] FAILED ({e}). {src['note']}")


def cmd_demo(args):
    if not args:
        print("usage: demo <image>"); return 1
    import cv2
    from app.quality.ensemble import score_image
    bgr = cv2.imread(args[0])
    if bgr is None:
        print("could not read image"); return 1
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    s = score_image(rgb, want_embedding=True)
    print("ensemble:", s.as_dict())
    print("active learned members:", s.active or "(none — classical floor used)")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        cmd_status(None); return 0
    cmd = sys.argv[1]
    rest = sys.argv[2:]
    return {"status": cmd_status, "fetch": cmd_fetch, "demo": cmd_demo}.get(
        cmd, lambda a: print(f"unknown command {cmd}"))(rest) or 0


if __name__ == "__main__":
    raise SystemExit(main())
