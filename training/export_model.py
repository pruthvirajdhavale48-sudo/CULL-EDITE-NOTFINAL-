#!/usr/bin/env python3
"""Export a trained matting checkpoint into the app's flyaway detector.

Loads `checkpoints/best.pth` (P3MMattingNet), wraps it to output a single [0,1] alpha tensor, and
saves it as TorchScript to `models/retouch/p3m/p3m_trained_ts.pt`. The app's P3MMatte prefers that
file over the stock pretrained P3M, so the Flyaways slider immediately uses YOUR trained model —
no code change. TorchScript means the app needs no architecture code.

    python export_model.py --ckpt checkpoints/best.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from model import P3MMattingNet

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "models" / "retouch" / "p3m" / "p3m_trained_ts.pt"


class _AlphaOnly(nn.Module):
    """Wrapper so the scripted graph returns just the full-res alpha tensor (what the app wants)."""

    def __init__(self, net: P3MMattingNet):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)["alpha"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints" / "best.pth"))
    ap.add_argument("--dest", default=str(DEST))
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        print(f"Checkpoint not found: {ckpt_path}\nTrain first: python train.py")
        return 1

    net = P3MMattingNet(pretrained=False)
    ck = torch.load(ckpt_path, map_location="cpu")
    net.load_state_dict(ck["model"] if "model" in ck else ck)
    net.eval()

    wrapped = _AlphaOnly(net).eval()
    # Script (not trace) so the export accepts ANY input size the app feeds (multiples of 32).
    scripted = torch.jit.script(wrapped)

    dest = Path(args.dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(dest))

    # sanity: reload and run a couple of sizes
    m = torch.jit.load(str(dest), map_location="cpu").eval()
    with torch.no_grad():
        for hw in ((512, 512), (768, 512)):
            a = m(torch.rand(1, 3, *hw))
            assert a.dim() == 4 and a.shape[1] == 1, a.shape
    print(f"✓ Exported trained model -> {dest}")
    print("  The app's Flyaways slider will now use YOUR model (restart the backend).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
