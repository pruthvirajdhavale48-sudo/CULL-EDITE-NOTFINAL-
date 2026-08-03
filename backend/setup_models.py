#!/usr/bin/env python3
"""setup_models.py — fetch & place the AI model weights CullAndEdit uses.

Run ONCE on a networked machine; afterward the app runs 100% offline. Weights
land at the exact paths `app/model_zoo.py` expects, so the /models panel flips
from "classical fallback" to real inference (and gated toggles like AI Masking
enable automatically).

    python setup_models.py                 # download everything obtainable
    python setup_models.py sam2 yunet      # just these
    python setup_models.py --list          # show status + sources

Models that need a local export step (no single canonical download) print the
exact command to produce them. Nothing here runs at app runtime — this is a
one-time, opt-in setup, honoring the "no network at runtime" contract.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.model_zoo import MODELS_DIR, REGISTRY  # noqa: E402

# kind: "download" (direct url) | "export" (needs a local conversion step) |
#       "pip" (fetched by a python package on first use)
MANIFEST = {
    "yunet": {
        "kind": "download",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/"
               "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    },
    "face_landmarker": {
        "kind": "download",
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
               "face_landmarker/float16/1/face_landmarker.task",
        "note": "MediaPipe Face Mesh — the eye line for AI Straightening. Strongly "
                "recommended: without it straightening falls back to YuNet's 5 coarse "
                "landmarks, whose ~2.7deg error is bigger than the tilts we correct "
                "(measured 17% vs 70% accurate). 3.7 MB.",
    },
    "pose_landmarker": {
        "kind": "download",
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
               "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "note": "MediaPipe Pose — shoulder line, used for straightening only when the "
                "face is hidden or turned away. Optional. 5 MB.",
    },
    "insightface_analysis": {
        "kind": "pip",
        "note": "pip install insightface onnxruntime — the 'buffalo_l' pack "
                "auto-downloads to models/insightface/ on first face analysis.",
    },
    "sam2": {
        "kind": "export",
        "note": "Segment Anything 2 (subject masks / AI Masking).\n"
                "    pip install git+https://github.com/facebookresearch/sam2\n"
                "    # export the image encoder+decoder to ONNX, then save as:\n"
                "    #   models/seg/sam2.onnx\n"
                "    Community ONNX exports also exist (search 'sam2 onnx').",
    },
    "dinov2": {
        "kind": "export",
        "note": "DINOv2 ViT-B/14 image encoder.\n"
                "    import torch; m=torch.hub.load('facebookresearch/dinov2','dinov2_vitb14')\n"
                "    torch.onnx.export(m, torch.randn(1,3,518,518), 'models/encoders/dinov2_vitb14.onnx', opset_version=17)",
    },
    "siglip2": {
        "kind": "export",
        "note": "SigLIP2 image tower — export from HuggingFace transformers to "
                "models/encoders/siglip2_so400m.onnx (optimum-cli onnx export).",
    },
    "bisenet_parse": {
        "kind": "export",
        "note": "BiSeNet face-parsing (skin/hair). Convert the CelebAMask-HQ "
                "checkpoint from github.com/zllrunning/face-parsing.PyTorch to "
                "models/seg/bisenet_faceparse.onnx (torch.onnx.export).",
    },
    "modnet": {
        "kind": "download",
        "url": "https://github.com/lucasjinreal/ModNet/releases/download/1.0/modnet.onnx",
        "note": "Portrait matting. If this mirror is down, export from "
                "github.com/ZHKKKe/MODNet to models/seg/modnet.onnx.",
    },
    "yolo": {
        "kind": "export",
        "note": "Subject detection. pip install ultralytics; "
                "yolo export model=yolov8n.pt format=onnx  ->  models/detect/yolo.onnx",
    },
    "horizon": {
        "kind": "optional",
        "note": "Learned horizon detector for AI Straightening. Train from labels "
                "or export a line-detection model to models/crop/horizon.onnx. "
                "Without it, the classical estimator (app/straighten.py) is used.",
    },
    "lama": {
        "kind": "export",
        "note": "LaMa inpainting (heal). Export big-lama from "
                "github.com/advimman/lama to models/retouch/lama.onnx.",
    },
    "diffusion_inpaint": {
        "kind": "optional",
        "note": "Diffusion inpainting (advanced heal). Export an SD-inpaint UNet "
                "to models/retouch/diffusion_inpaint.onnx. Heavy; optional.",
    },
    "gfpgan": {
        "kind": "download",
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
        "note": "This is the .pth — convert to ONNX (see repo) as "
                "models/retouch/gfpgan.onnx. Face restoration.",
    },
    "real_esrgan": {
        "kind": "export",
        "note": "Real-ESRGAN x2. Export from github.com/xinntao/Real-ESRGAN to "
                "models/retouch/realesrgan_x2.onnx.",
    },
    # Locally-TRAINED models — produced by CullAndEdit, not downloaded.
    "style_regressor": {"kind": "trained", "note": "Train via the Edit tab (catalog) — Module 3."},
    "flyaway_unet": {"kind": "trained", "note": "Train via app.retouch.flyaway_train — Module 5."},
    "face_quality": {"kind": "trained", "note": "Train a small quality head, or classical fallback is used."},
    "eye_state": {"kind": "trained", "note": "Train a blink classifier, or classical fallback is used."},
    "composition": {"kind": "trained", "note": "Train an aesthetics head, or rule-of-thirds fallback is used."},
}


def _dest(name: str) -> Path:
    return MODELS_DIR / REGISTRY[name].filename


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def download(name: str) -> bool:
    spec = MANIFEST.get(name, {})
    dest = _dest(name)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"  ✓ {name}: already present ({dest})")
        return True
    if spec.get("kind") != "download":
        kind = spec.get("kind", "?")
        print(f"  • {name}: needs {kind} step")
        if spec.get("note"):
            print("      " + spec["note"].replace("\n", "\n      "))
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = spec["url"]
    print(f"  ↓ {name}: downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as out:
            total = int(r.headers.get("Content-Length", 0))
            got = 0
            while True:
                buf = r.read(1 << 20)
                if not buf:
                    break
                out.write(buf); got += len(buf)
                if total:
                    print(f"\r      {got * 100 // total}%  ", end="", flush=True)
        print(f"\r  ✓ {name}: saved {dest} (sha {_sha256(dest)})    ")
        if spec.get("note"):
            print("      note: " + spec["note"].replace("\n", "\n      "))
        return True
    except Exception as e:
        print(f"\r  ✗ {name}: download failed ({e}). See docs/MODELS.md for a manual source.")
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False


def show_list() -> None:
    print(f"Models dir: {MODELS_DIR}\n")
    for name in REGISTRY:
        spec = MANIFEST.get(name, {})
        dest = _dest(name)
        present = dest.exists() and (dest.is_dir() or dest.stat().st_size > 1024)
        status = "present" if present else spec.get("kind", "?")
        print(f"  [{'x' if present else ' '}] {name:20s} {status:9s} {REGISTRY[name].filename}")
        if not present and spec.get("note"):
            print("        " + spec["note"].splitlines()[0])


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch CullAndEdit model weights.")
    ap.add_argument("models", nargs="*", help="specific model names (default: all)")
    ap.add_argument("--list", action="store_true", help="show status + sources")
    args = ap.parse_args()

    if args.list:
        show_list()
        return

    names = args.models or list(REGISTRY.keys())
    print(f"Setting up {len(names)} model(s) into {MODELS_DIR}\n")
    ok = 0
    for n in names:
        if n not in REGISTRY:
            print(f"  ? unknown model '{n}'")
            continue
        if download(n):
            ok += 1
    print(f"\nDone. {ok} ready by direct download. Run with --list to see the rest.")
    print("After adding weights, restart the app — /models will show them, and gated")
    print("features (AI Masking, DINOv2 culling, etc.) enable automatically.")


if __name__ == "__main__":
    main()
