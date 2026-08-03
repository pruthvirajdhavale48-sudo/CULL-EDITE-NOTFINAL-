"""Portrait-matting network — a P3M-style encoder/decoder that predicts a 1-channel alpha matte.

We deliberately do NOT clone P3M-Net's exact ViTAE backbone (large, brittle to reimplement).
Instead this is a clean, well-understood U-Net with a pretrained ResNet-34 encoder and a matting
decoder — it trains reliably on P3M-10K and is easy to reason about. Two heads, in the P3M spirit:
  • a coarse semantic head (downsampled) that learns the fg/bg body,
  • a full-resolution alpha head that recovers the fine hair boundary,
returned separately so the loss can supervise both. Swap in a heavier backbone later if wanted.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cbr(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class _Up(nn.Module):
    """Upsample x2, concat the skip, then two conv-bn-relu blocks."""

    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.block = _cbr(cin + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.block(x)


class P3MMattingNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import resnet34
        try:
            weights = "IMAGENET1K_V1" if pretrained else None
            enc = resnet34(weights=weights)
        except Exception:                       # offline / no weights available
            enc = resnet34(weights=None)

        # ResNet-34 stages (channels): stem=64(/2), layer1=64(/4), 2=128(/8), 3=256(/16), 4=512(/32)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)     # /2, 64
        self.pool = enc.maxpool                                     # /4
        self.enc1, self.enc2, self.enc3, self.enc4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4

        self.center = _cbr(512, 512)
        self.up4 = _Up(512, 256, 256)          # /16
        self.up3 = _Up(256, 128, 128)          # /8
        self.up2 = _Up(128, 64, 64)            # /4
        self.up1 = _Up(64, 64, 64)             # /2

        # coarse semantic head at /4 (P3M-style global branch)
        self.semantic_head = nn.Conv2d(64, 1, 1)
        # full-resolution alpha head
        self.alpha_head = nn.Sequential(_cbr(64, 32), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        s = self.stem(x)                       # /2, 64
        e1 = self.enc1(self.pool(s))           # /4, 64
        e2 = self.enc2(e1)                     # /8, 128
        e3 = self.enc3(e2)                     # /16, 256
        e4 = self.enc4(e3)                     # /32, 512

        c = self.center(e4)
        d4 = self.up4(c, e3)                   # /16
        d3 = self.up3(d4, e2)                  # /8
        d2 = self.up2(d3, e1)                  # /4
        semantic = torch.sigmoid(self.semantic_head(d2))            # /4 coarse alpha

        d1 = self.up1(d2, s)                   # /2
        d0 = F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False)  # /1
        alpha = torch.sigmoid(self.alpha_head(d0))                 # full-res alpha
        return {"alpha": alpha, "semantic": semantic}
