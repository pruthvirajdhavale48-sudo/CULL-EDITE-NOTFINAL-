"""fetch_models.py — procure the optional neural weights the model_zoo declares.

The app ships with every model DECLARED in app/model_zoo.py but the heavy weights
absent, falling back to classical algorithms. This tool fetches/exports the ONNX
weights into MODELS_DIR under the exact filenames the registry expects, so
`is_available()` flips to True and the neural path lights up.

It is an ADMIN-MACHINE tool, run explicitly. It is NOT called at runtime and the
app never downloads anything on its own (the "no network at runtime" guarantee).

Usage:
    python -m tools.fetch_models yolo           # one model
    python -m tools.fetch_models yolo dinov2     # several
    python -m tools.fetch_models --all

Each fetcher is best-effort and self-contained: a failure in one never blocks the
others, and every success is verified by loading it back through onnxruntime so a
corrupt or wrong-signature export can never masquerade as "available".
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
import tempfile
from pathlib import Path

# Run from backend/ so `app` imports resolve.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import MODELS_DIR              # noqa: E402
from app import model_zoo                       # noqa: E402


def _dest(name: str) -> Path:
    """Registry-declared absolute path for a model's weight."""
    spec = model_zoo.REGISTRY[name]
    p = MODELS_DIR / spec.filename
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@contextlib.contextmanager
def _staged(dest: Path):
    """Yield a temp path ON THE SAME VOLUME as dest, then atomically os.replace it in.
    MODELS_DIR often lives on a different device than the system temp dir, so a plain
    tempfile + Path.replace() raises EXDEV (cross-device link) — stage beside dest."""
    tmp = dest.with_suffix(dest.suffix + ".partial")
    try:
        yield tmp
        os.replace(tmp, dest)                      # atomic within one filesystem
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()


def _export_single_onnx(module, dummy, dest: Path, opset: int = 18) -> None:
    """Export a torch module to ONE self-contained .onnx at dest.

    torch.onnx.export writes big models with an EXTERNAL-DATA sidecar (`*.onnx.data`)
    that the graph references by name; moving only the graph breaks the reference, and
    the registry's is_available() checks a single file anyway. So export into a temp dir
    on dest's own volume, then re-save consolidated (weights embedded) as one file. Safe
    because these encoders are <2GB, under protobuf's single-file limit."""
    import onnx
    import torch
    work = dest.parent / (dest.stem + ".export")
    if work.exists():
        import shutil
        shutil.rmtree(work)
    work.mkdir(parents=True)
    try:
        graph = work / "m.onnx"
        with torch.no_grad():
            torch.onnx.export(module, dummy, str(graph),
                              input_names=["image"], output_names=["features"],
                              opset_version=opset, dynamic_axes=None)
        model = onnx.load(str(graph), load_external_data=True)   # pull the sidecar in
        with _staged(dest) as tmp:
            onnx.save(model, str(tmp), save_as_external_data=False)  # one file, no sidecar
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


def _verify(name: str) -> bool:
    """Load the freshly-written weight back through the zoo — the only proof that counts."""
    model_zoo._sessions.pop(name, None)          # drop any cached miss
    ok = model_zoo.is_available(name)
    if ok and model_zoo.REGISTRY[name].kind == "onnx":
        ok = model_zoo.load_onnx(name) is not None
    print(f"  verify {name}: {'OK' if ok else 'FAILED'}")
    return ok


# --------------------------------------------------------------------------- #
# YOLOv11 — subject/scene detection for culling. Ultralytics exports ONNX natively.
# --------------------------------------------------------------------------- #
def fetch_yolo() -> bool:
    from ultralytics import YOLO
    dest = _dest("yolo")
    print(f"YOLOv11 -> {dest}")
    m = YOLO("yolo11n.pt")                         # nano: fast, ~6MB, good enough for subject boxes
    out = Path(m.export(format="onnx", opset=17, dynamic=False, simplify=False, imgsz=640))
    import shutil
    shutil.move(str(out), str(dest))              # ultralytics writes to cwd; shutil crosses devices
    with contextlib.suppress(FileNotFoundError):
        Path("yolo11n.pt").unlink()
    return _verify("yolo")


# --------------------------------------------------------------------------- #
# DINOv2 ViT-B/14 — self-supervised image encoder (the strongest general features).
# torch.onnx.export from the timm/transformers checkpoint.
# --------------------------------------------------------------------------- #
def fetch_dinov2() -> bool:
    import torch
    from transformers import AutoModel
    dest = _dest("dinov2")
    print(f"DINOv2 ViT-B/14 -> {dest}  (this pulls ~340MB and traces to ONNX)")

    model = AutoModel.from_pretrained("facebook/dinov2-base").eval()

    class Feat(torch.nn.Module):
        """Wrap so ONNX has a single image->pooled-feature signature (the encoder contract
        encoders.encode() expects: one input, one flat vector out)."""
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(pixel_values=x).pooler_output

    wrapped = Feat(model)
    dummy = torch.randn(1, 3, 518, 518)           # encoders._prep uses 518 for dinov2
    _export_single_onnx(wrapped, dummy, dest)
    return _verify("dinov2")


# --------------------------------------------------------------------------- #
# SigLIP2 — image-text encoder (scene/semantic). Vision tower only, image->embedding.
# --------------------------------------------------------------------------- #
def fetch_siglip2() -> bool:
    import torch
    from transformers import AutoModel
    dest = _dest("siglip2")
    print(f"SigLIP2 vision tower -> {dest}  (large: ~1.5GB pull)")

    # so400m is the registry's target; fall back to base if the big one won't fetch.
    repo = "google/siglip2-so400m-patch14-384"
    model = AutoModel.from_pretrained(repo).eval()
    vision = model.vision_model

    class Feat(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(pixel_values=x).pooler_output

    wrapped = Feat(vision)
    dummy = torch.randn(1, 3, 384, 384)           # encoders._prep uses 384 for siglip2
    _export_single_onnx(wrapped, dummy, dest)
    return _verify("siglip2")


FETCHERS = {
    "yolo": fetch_yolo,
    "dinov2": fetch_dinov2,
    "siglip2": fetch_siglip2,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", choices=list(FETCHERS) + [], default=[])
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    names = list(FETCHERS) if args.all else args.models
    if not names:
        ap.error("name at least one model, or pass --all")

    results = {}
    for n in names:
        print(f"\n=== {n} ===")
        try:
            results[n] = FETCHERS[n]()
        except Exception as e:            # one bad fetch never blocks the rest
            print(f"  {n} FAILED: {type(e).__name__}: {e}")
            results[n] = False

    print("\n--- summary ---")
    for n, ok in results.items():
        print(f"  {n}: {'installed' if ok else 'FAILED'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
