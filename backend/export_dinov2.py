#!/usr/bin/env python3
"""export_dinov2.py — download DINOv2 and export it to ONNX for CullAndEdit.

Run on a machine with torch (GPU optional). Produces the file the model_zoo
expects; afterwards the app uses DINOv2 features for culling/style automatically.

    pip install torch torchvision onnx
    python export_dinov2.py                 # ViT-B/14 (default)
    python export_dinov2.py --variant vitl14
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.model_zoo import MODELS_DIR, REGISTRY  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="vitb14",
                    choices=["vits14", "vitb14", "vitl14", "vitg14"])
    ap.add_argument("--size", type=int, default=518, help="input resolution (mult of 14)")
    args = ap.parse_args()

    try:
        import torch
    except Exception:
        sys.exit("PyTorch is required: pip install torch torchvision onnx")

    dest = MODELS_DIR / REGISTRY["dinov2"].filename
    dest.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading dinov2_{args.variant} from torch.hub…")
    model = torch.hub.load("facebookresearch/dinov2", f"dinov2_{args.variant}")
    model.eval()

    class Wrap(torch.nn.Module):
        """Return the pooled CLS feature vector (what the encoder abstraction uses)."""
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x): return self.m(x)  # [N, embed_dim]

    dummy = torch.randn(1, 3, args.size, args.size)
    print(f"Exporting to {dest} …")
    torch.onnx.export(
        Wrap(model), dummy, str(dest),
        input_names=["image"], output_names=["features"],
        dynamic_axes={"image": {0: "n"}, "features": {0: "n"}},
        opset_version=17,
    )
    mb = dest.stat().st_size / 1e6
    print(f"✓ Saved {dest} ({mb:.0f} MB). Restart the app — DINOv2 features are now active.")


if __name__ == "__main__":
    main()
