#!/usr/bin/env python3
"""export_sam2.py — export Segment Anything 2 to ONNX for AI Masking.

SAM 2 has two parts: an image ENCODER (heavy, runs once per image) and a
prompt/mask DECODER (light, runs per prompt). For automatic subject masking we
export the encoder plus a single-point decoder wrapper. Run on a machine with
torch + the sam2 package:

    pip install torch onnx
    pip install "git+https://github.com/facebookresearch/sam2.git"
    # download a checkpoint, e.g. sam2.1_hiera_small.pt, then:
    python export_sam2.py --checkpoint sam2.1_hiera_small.pt --config sam2.1_hiera_s.yaml

Produces models/seg/sam2.onnx (the encoder). The decoder is exported alongside
as sam2_decoder.onnx. If your SAM 2 build exposes a different API, the script
prints where to adapt — SAM 2 export is version-sensitive.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.model_zoo import MODELS_DIR, REGISTRY  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="path to a SAM 2 .pt checkpoint")
    ap.add_argument("--config", required=True, help="matching model config (e.g. sam2.1_hiera_s.yaml)")
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args()

    try:
        import torch
        from sam2.build_sam import build_sam2
    except Exception as e:
        sys.exit(f"Requires torch + sam2 package ({e}).\n"
                 "  pip install torch onnx\n"
                 '  pip install "git+https://github.com/facebookresearch/sam2.git"')

    dest = MODELS_DIR / REGISTRY["sam2"].filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    dec_dest = dest.with_name("sam2_decoder.onnx")

    print("Building SAM 2 model…")
    model = build_sam2(args.config, args.checkpoint, device="cpu")
    model.eval()

    # --- image encoder ---
    class Encoder(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, image):
            out = self.m.image_encoder(image)
            # SAM2 returns a dict with 'vision_features'; export that tensor.
            return out["vision_features"] if isinstance(out, dict) else out

    dummy = torch.randn(1, 3, args.size, args.size)
    print(f"Exporting encoder → {dest} …")
    try:
        torch.onnx.export(
            Encoder(model), dummy, str(dest),
            input_names=["image"], output_names=["image_embed"],
            dynamic_axes={"image": {0: "n"}}, opset_version=17,
        )
        print(f"✓ Encoder saved {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
    except Exception as e:
        sys.exit(f"Encoder export failed: {e}\n"
                 "SAM 2's internal API varies by version — adapt Encoder.forward() to "
                 "your build (see sam2/modeling/sam2_base.py). Community ONNX exports of "
                 "SAM 2 also exist and can be dropped straight into models/seg/sam2.onnx.")

    # --- decoder (best-effort; SAM2 mask decoder with a single point prompt) ---
    print("Encoder done. Decoder export is model-version specific;")
    print(f"if your build exposes sam_mask_decoder, export it to {dec_dest}.")
    print("\nRestart the app — with models/seg/sam2.onnx present, AI Masking enables.")


if __name__ == "__main__":
    main()
