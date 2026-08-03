"""P3M-10K portrait-matting dataset, paired augmentations, and DataLoader factory.

Matting is not classification: every GEOMETRIC transform (flip, crop, resize) must be applied
IDENTICALLY to the image, the alpha matte, and the trimap, or they desync and the labels become
wrong. PHOTOMETRIC transforms (ColorJitter, Normalize) apply to the image ONLY — never to the
alpha/trimap. `PairedAugment` below enforces exactly that.

Public API:
    PairedAugment(size, train=...)          -> callable(image, alpha, trimap) -> tensors
    P3MDataset(root, list_file, ...)         -> torch Dataset yielding {image, alpha, [trimap]}
    build_dataloader(dataset, ...)           -> torch DataLoader with the required settings
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ImageNet statistics — match the pretrained P3M-Net preprocessing so a trained model is comparable.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PairedAugment:
    """Apply the required transforms with correct image/label coupling.

    Pipeline (train): RandomHorizontalFlip -> RandomCrop (a sub-region) -> Resize(size, size)
                      -> ColorJitter (image only) -> ToTensor -> Normalize (image only)
    Pipeline (eval):  Resize(size, size) -> ToTensor -> Normalize (image only)

    Geometry is shared across image/alpha/trimap; colour ops touch only the image. Alpha is resized
    bilinearly (it is continuous in [0,1]); trimap is resized with NEAREST (it is categorical).
    """

    def __init__(self, size: int = 1024, train: bool = True,
                 crop_scale: Tuple[float, float] = (0.6, 1.0), hflip_p: float = 0.5,
                 jitter=(0.2, 0.2, 0.2, 0.05)):
        self.size = int(size)
        self.train = bool(train)
        self.crop_scale = crop_scale
        self.hflip_p = hflip_p
        self.jitter = T.ColorJitter(*jitter) if jitter else None

    def __call__(self, image: Image.Image, alpha: Image.Image,
                 trimap: Optional[Image.Image] = None):
        if self.train:
            # --- RandomHorizontalFlip (paired) ---
            if random.random() < self.hflip_p:
                image, alpha = TF.hflip(image), TF.hflip(alpha)
                if trimap is not None:
                    trimap = TF.hflip(trimap)

            # --- RandomCrop (paired): pick one square-ish box, apply to all three ---
            w, h = image.size
            scale = random.uniform(*self.crop_scale)
            ch = cw = max(1, int(round(min(w, h) * scale)))
            top = random.randint(0, max(0, h - ch))
            left = random.randint(0, max(0, w - cw))
            image = TF.crop(image, top, left, ch, cw)
            alpha = TF.crop(alpha, top, left, ch, cw)
            if trimap is not None:
                trimap = TF.crop(trimap, top, left, ch, cw)

        # --- Resize(size, size): bilinear for image/alpha, nearest for trimap ---
        image = TF.resize(image, [self.size, self.size], TF.InterpolationMode.BILINEAR)
        alpha = TF.resize(alpha, [self.size, self.size], TF.InterpolationMode.BILINEAR)
        if trimap is not None:
            trimap = TF.resize(trimap, [self.size, self.size], TF.InterpolationMode.NEAREST)

        # --- ColorJitter: IMAGE ONLY ---
        if self.train and self.jitter is not None:
            image = self.jitter(image)

        # --- ToTensor + Normalize (image only) ---
        image_t = TF.to_tensor(image)                       # [3,H,W] in [0,1]
        image_t = TF.normalize(image_t, IMAGENET_MEAN, IMAGENET_STD)
        alpha_t = TF.to_tensor(alpha)                       # [1,H,W] in [0,1], NOT normalised
        trimap_t = None
        if trimap is not None:
            # keep trimap as class indices {0,1,2} for bg / unknown / fg
            tm = np.asarray(trimap, dtype=np.uint8)
            idx = np.zeros_like(tm, dtype=np.int64)
            idx[tm >= 200] = 2                              # foreground (255)
            idx[(tm > 50) & (tm < 200)] = 1                # unknown (128)
            trimap_t = torch.from_numpy(idx)[None]          # [1,H,W]
        return image_t, alpha_t, trimap_t


def _read_list(list_file: Path) -> List[Tuple[str, str]]:
    """Parse `train.txt` etc. Each line: `image_rel_path alpha_rel_path`."""
    pairs = []
    for line in Path(list_file).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            pairs.append((parts[0], parts[1]))
    return pairs


def _trimap_from_alpha(alpha: Image.Image, unknown: int = 12) -> Image.Image:
    """Synthesize a trimap when no ground-truth trimap file exists: erode/dilate the binarised
    alpha to make a band of 'unknown' pixels around the boundary (standard matting practice)."""
    import cv2
    a = np.asarray(alpha, dtype=np.uint8)
    fg = (a > 250).astype(np.uint8)
    k = np.ones((unknown, unknown), np.uint8)
    sure_fg = cv2.erode(fg, k)
    maybe_fg = cv2.dilate((a > 5).astype(np.uint8), k)
    tri = np.full(a.shape, 128, np.uint8)                  # unknown
    tri[maybe_fg == 0] = 0                                  # background
    tri[sure_fg == 1] = 255                                # foreground
    return Image.fromarray(tri)


class P3MDataset(Dataset):
    """Returns a dict per sample: {'image', 'alpha', ['trimap'], 'image_path', 'alpha_path'}.

    `root` is the dataset root; the list file holds paths relative to it. Trimaps are optional:
    if `with_trimap` and a file exists under `trimap_dir/<stem>.png` it is loaded, otherwise one is
    synthesized from the alpha.
    """

    def __init__(self, root: str, list_file: str, transform: Optional[PairedAugment] = None,
                 with_trimap: bool = False, trimap_dir: str = "trimap"):
        self.root = Path(root)
        self.pairs = _read_list(Path(list_file))
        self.transform = transform or PairedAugment(train=False)
        self.with_trimap = with_trimap
        self.trimap_dir = trimap_dir
        if not self.pairs:
            raise RuntimeError(f"No samples parsed from {list_file}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        img_rel, alpha_rel = self.pairs[i]
        image = Image.open(self.root / img_rel).convert("RGB")
        alpha = Image.open(self.root / alpha_rel).convert("L")

        trimap = None
        if self.with_trimap:
            tri_path = self.root / self.trimap_dir / (Path(alpha_rel).stem + ".png")
            trimap = Image.open(tri_path).convert("L") if tri_path.is_file() \
                else _trimap_from_alpha(alpha)

        image_t, alpha_t, trimap_t = self.transform(image, alpha, trimap)
        out = {"image": image_t, "alpha": alpha_t,
               "image_path": img_rel, "alpha_path": alpha_rel}
        if trimap_t is not None:
            out["trimap"] = trimap_t
        return out


def build_dataloader(dataset: Dataset, batch_size: int = 8, num_workers: int = 8,
                     shuffle: bool = True, pin_memory: bool = True,
                     persistent_workers: bool = True, drop_last: Optional[bool] = None) -> DataLoader:
    """DataLoader with the required settings. persistent_workers needs num_workers>0."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=bool(persistent_workers and num_workers > 0),
        drop_last=shuffle if drop_last is None else drop_last,
    )
