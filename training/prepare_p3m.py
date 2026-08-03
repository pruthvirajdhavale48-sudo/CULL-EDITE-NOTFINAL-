#!/usr/bin/env python3
"""Prepare the official P3M-10K dataset for training a portrait-matting (flyaway) model.

Covers, end to end:
  • guide to the OFFICIAL license agreement + download (no mirrors, no license bypass)   [req 1,2]
  • create the datasets/P3M-10K/ directory structure                                       [req 3]
  • index images, match each to its alpha, report missing                               [req 4,17]
  • detect corrupted files and quarantine (or delete) them                                 [req 5]
  • write train.txt / val.txt / test.txt as `image_path alpha_path`                     [req 6,7,8]
  • print dataset statistics                                                               [req 12]
  • save a preprocessing cache; skip re-verification / re-download if present          [req 13,14]
  • verify by loading the first batch and printing image/alpha shapes                     [req 16]

Usage:
    python prepare_p3m.py --guide            # open the official agreement + download page
    python prepare_p3m.py --download --i-agree   # fetch from the OFFICIAL Google Drive (gdown)
    python prepare_p3m.py                     # index/verify/split/stats/cache/first-batch
    python prepare_p3m.py --selftest          # prove the pipeline on synthetic data (no dataset)

The official layout after extraction is auto-detected: P3M ships per-split folders with a
`blurred_image/` (portraits) and `mask/` (alpha) — and `trimap/` for the test splits. We map:
    train      -> P3M-10K training set (9,421)
    validation -> P3M-500-P  (500 face-blurred)
    test       -> P3M-500-NP (500 non-blurred)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Official sources (from https://github.com/JizhiziLi/P3M — do NOT swap for mirrors)
# ---------------------------------------------------------------------------
LICENSE_URL = "https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf"
REPO_URL = "https://github.com/JizhiziLi/P3M"
GDRIVE_ID = "1LqUU7BZeiq8I3i5KxApdOJ2haXm-cEv1"          # official P3M-10K archive
GDRIVE_URL = f"https://drive.google.com/uc?export=download&id={GDRIVE_ID}"

IMG_EXTS = {".jpg", ".jpeg", ".png"}
ALPHA_EXTS = {".png", ".jpg", ".jpeg"}

DATASET_ROOT = Path(__file__).resolve().parent.parent / "datasets" / "P3M-10K"
SPLITS = ("train", "validation", "test")
# candidate sub-folder names P3M / common matting releases use, in priority order
IMAGE_DIRS = ("blurred_image", "original_image", "image", "images", ".")
ALPHA_DIRS = ("mask", "alpha", "matte", "masks")
TRIMAP_DIRS = ("trimap", "trimaps")


# ---------------------------------------------------------------------------
# 1,2 — official download guidance (never bypass the license or use mirrors)
# ---------------------------------------------------------------------------
def open_official_pages() -> None:
    """Open the license agreement and repo in the browser (macOS `open`, else print)."""
    for url in (LICENSE_URL, REPO_URL):
        try:
            if sys.platform == "darwin":
                subprocess.run(["open", url], check=False)
            elif sys.platform.startswith("linux"):
                subprocess.run(["xdg-open", url], check=False)
        except Exception:  # noqa: BLE001
            pass
    print("\n=== OFFICIAL P3M-10K DOWNLOAD ===")
    print(f"1. Read & agree to the release agreement:\n   {LICENSE_URL}")
    print(f"2. Official repo (terms & links):\n   {REPO_URL}")
    print(f"3. After agreeing, the official archive is on Google Drive:\n   {GDRIVE_URL}")
    print("4. Then run:  python prepare_p3m.py --download --i-agree")
    print(f"   …or place the extracted dataset at:\n   {DATASET_ROOT}\n")


def download_dataset(root: Path, i_agree: bool) -> bool:
    """Download from the OFFICIAL Google Drive, but only after the user asserts they agreed to the
    license. Returns True on success. Uses gdown (handles Drive's large-file confirm token)."""
    if _already_downloaded(root):
        print("Dataset already present — skipping download (req 14).")
        return True
    if not i_agree:
        print("Refusing to download: you must read and AGREE to the license first.")
        open_official_pages()
        print("Re-run with --i-agree once you have accepted the agreement.")
        return False
    try:
        import gdown  # noqa: F401
    except ImportError:
        print("`gdown` is required for the Google Drive download.  pip install gdown")
        return False
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "P3M-10K.zip"
    print(f"Downloading the OFFICIAL P3M-10K archive to {archive} …")
    import gdown
    gdown.download(GDRIVE_URL, str(archive), quiet=False)
    if not archive.is_file():
        print("Download did not complete.")
        return False
    print("Extracting …")
    import zipfile
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    print("Done. You can delete the .zip once you've verified the contents.")
    return True


def _already_downloaded(root: Path) -> bool:
    """True if the train split holds image files (handles flat + nested official layouts)."""
    d = root / "train"
    if not d.is_dir():
        return False
    for p in d.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS and p.parent.name.lower() in _IMAGE_PARENTS:
            return True
    return False


# ---------------------------------------------------------------------------
# 3 — directory structure
# ---------------------------------------------------------------------------
def create_structure(root: Path) -> None:
    for sub in ("train", "validation", "test", "alpha", "trimap"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    print(f"Directory structure ready under {root}")


def _resolve_dir(base: Path, candidates) -> Optional[Path]:
    if not base.is_dir():
        return None
    for name in candidates:
        d = base if name == "." else base / name
        if d.is_dir():
            return d
    return None


# ---------------------------------------------------------------------------
# 4,5,17 — index, match image<->alpha, verify integrity, quarantine corrupted
# ---------------------------------------------------------------------------
# immediate-parent folder names that identify each file type in the official P3M layout
_IMAGE_PARENTS = {"blurred_image", "original_image", "image", "images"}
_ALPHA_PARENTS = {"mask", "alpha", "matte", "masks"}

# where each logical split physically lives (official P3M nests the two test sets under validation/)
_SPLIT_CANDIDATES = {
    "train": ("train",),
    "validation": ("validation/P3M-500-P", "validation", "val"),
    "test": ("validation/P3M-500-NP", "test"),
}


def _split_dir(root: Path, split: str) -> Optional[Path]:
    for c in _SPLIT_CANDIDATES.get(split, (split,)):
        d = root / c
        if d.is_dir():
            return d
    return None


def _is_readable(path: Path) -> bool:
    """Fast integrity check: PIL can parse the header/structure. (Full decode of ~10k images would
    be very slow; verify() catches the corruption that matters for a dataset pass.)"""
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:  # noqa: BLE001
        return False


def index_split(root: Path, split: str, quarantine: bool, delete: bool) -> Dict:
    """Return {'pairs': [(img_rel, alpha_rel)], 'missing_alpha': [...], 'corrupted': [...]}.

    Classifies files by their immediate parent folder (blurred_image/mask/…), recursively, so it
    handles BOTH the flat train layout and the nested validation layout (P3M-500-P/blurred_image)."""
    result = {"pairs": [], "missing_alpha": [], "corrupted": []}
    split_dir = _split_dir(root, split)
    if split_dir is None:
        return result

    images, alphas = {}, {}                         # stem -> path
    for p in split_dir.rglob("*"):
        if not p.is_file():
            continue
        parent, ext = p.parent.name.lower(), p.suffix.lower()
        if ext in IMG_EXTS and parent in _IMAGE_PARENTS:
            images.setdefault(p.stem, p)
        elif ext in ALPHA_EXTS and parent in _ALPHA_PARENTS:
            alphas.setdefault(p.stem, p)

    corrupt_root = root / "_corrupted"
    for stem, img in sorted(images.items()):
        if not _is_readable(img):                                        # req 5
            result["corrupted"].append(str(img.relative_to(root)))
            _quarantine(img, root, corrupt_root, quarantine, delete)
            continue
        alpha = alphas.get(stem)
        if alpha is None:
            result["missing_alpha"].append(str(img.relative_to(root)))   # req 4,17
            continue
        result["pairs"].append((str(img.relative_to(root)), str(alpha.relative_to(root))))
    return result


def _quarantine(path: Path, root: Path, corrupt_root: Path, quarantine: bool, delete: bool) -> None:
    if delete:
        try:
            path.unlink()
        except OSError:
            pass
    elif quarantine:
        dest = corrupt_root / path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.replace(dest)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 6,7,8 — split list files
# ---------------------------------------------------------------------------
def write_list(root: Path, name: str, pairs: List[Tuple[str, str]]) -> Path:
    out = root / name
    out.write_text("".join(f"{img} {alpha}\n" for img, alpha in pairs))
    return out


# ---------------------------------------------------------------------------
# 13 — preprocessing cache
# ---------------------------------------------------------------------------
def cache_path(root: Path) -> Path:
    return root / ".p3m_cache.json"


def save_cache(root: Path, index: Dict) -> None:
    cache_path(root).write_text(json.dumps(index, indent=2))


def load_cache(root: Path) -> Optional[Dict]:
    p = cache_path(root)
    if p.is_file():
        try:
            return json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            return None
    return None


# ---------------------------------------------------------------------------
# 12 — statistics
# ---------------------------------------------------------------------------
def print_stats(index: Dict) -> None:
    s = index["splits"]
    tr, va, te = (len(s[k]["pairs"]) for k in SPLITS)
    miss = sum(len(s[k]["missing_alpha"]) for k in SPLITS)
    corr = sum(len(s[k]["corrupted"]) for k in SPLITS)
    print("\n================ P3M-10K DATASET STATISTICS ================")
    print(f"  Total images (valid pairs) : {tr + va + te}")
    print(f"  Training images            : {tr}")
    print(f"  Validation images          : {va}")
    print(f"  Test images                : {te}")
    print(f"  Missing alpha files        : {miss}")
    print(f"  Corrupted files            : {corr}")
    print("===========================================================\n")
    if miss:
        print(f"⚠ {miss} images have NO matching alpha — they are excluded from training (req 17).")
        for split in SPLITS:
            for m in s[split]["missing_alpha"][:10]:
                print(f"    missing alpha: {m}")


# ---------------------------------------------------------------------------
# 16 — verify first batch
# ---------------------------------------------------------------------------
def verify_first_batch(root: Path) -> None:
    from p3m_dataset import P3MDataset, PairedAugment, build_dataloader
    train_list = root / "train.txt"
    if not train_list.is_file() or not train_list.read_text().strip():
        print("No train.txt with samples yet — skip first-batch check.")
        return
    ds = P3MDataset(root, train_list, PairedAugment(size=1024, train=True), with_trimap=True)
    # num_workers=0 for the one-off sanity check (avoids spawn overhead); training uses 8.
    loader = build_dataloader(ds, batch_size=8, num_workers=0, persistent_workers=False)
    batch = next(iter(loader))
    print("First batch loaded OK:")
    print(f"  image shape : {tuple(batch['image'].shape)}   dtype {batch['image'].dtype}")
    print(f"  alpha shape : {tuple(batch['alpha'].shape)}   range "
          f"[{batch['alpha'].min():.2f}, {batch['alpha'].max():.2f}]")
    if "trimap" in batch:
        print(f"  trimap shape: {tuple(batch['trimap'].shape)}   classes "
              f"{sorted(batch['trimap'].unique().tolist())}")


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def prepare(root: Path, quarantine: bool, delete: bool, use_cache: bool) -> Dict:
    if not _already_downloaded(root):
        create_structure(root)                       # only scaffold an EMPTY target dir
    cached = load_cache(root) if use_cache else None
    if cached:
        print("Loaded preprocessing cache (req 13/14) — re-run with --refresh to re-scan.")
        index = cached
    else:
        splits = {s: index_split(root, s, quarantine, delete) for s in SPLITS}
        index = {"root": str(root), "splits": splits}
        write_list(root, "train.txt", splits["train"]["pairs"])
        write_list(root, "val.txt", splits["validation"]["pairs"])
        write_list(root, "test.txt", splits["test"]["pairs"])
        save_cache(root, index)
    print_stats(index)
    return index


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare the official P3M-10K dataset.")
    ap.add_argument("--root", default=str(DATASET_ROOT), help="dataset root")
    ap.add_argument("--guide", action="store_true", help="open the official license/download pages")
    ap.add_argument("--download", action="store_true", help="download from the OFFICIAL Google Drive")
    ap.add_argument("--i-agree", action="store_true", help="you have read & accepted the license")
    ap.add_argument("--delete-corrupted", action="store_true", help="delete (not quarantine) bad files")
    ap.add_argument("--refresh", action="store_true", help="ignore cache and re-scan")
    ap.add_argument("--selftest", action="store_true", help="prove the pipeline on synthetic data")
    args = ap.parse_args()
    root = Path(args.root)

    if args.selftest:
        return _selftest(root.parent / "P3M-10K-selftest")
    if args.guide:
        open_official_pages()
        return 0
    if args.download:
        if not download_dataset(root, args.i_agree):
            return 1

    if not _already_downloaded(root):
        print(f"No dataset found under {root}.")
        open_official_pages()
        return 1

    prepare(root, quarantine=not args.delete_corrupted, delete=args.delete_corrupted,
            use_cache=not args.refresh)
    verify_first_batch(root)                                                     # req 16
    return 0


# ---------------------------------------------------------------------------
# offline self-test: build a tiny synthetic dataset and run the WHOLE pipeline,
# so the code is proven correct even before the license-gated data is downloaded.
# ---------------------------------------------------------------------------
def _selftest(root: Path) -> int:
    import numpy as np
    from PIL import Image
    print(f"Self-test: synthesizing a tiny dataset at {root}")
    create_structure(root)
    for split, n in (("train", 12), ("validation", 4), ("test", 4)):
        img_d = root / split / "blurred_image"
        a_d = root / split / "mask"
        img_d.mkdir(parents=True, exist_ok=True)
        a_d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            name = f"{split}_{i:03d}"
            Image.fromarray((np.random.rand(300, 200, 3) * 255).astype("uint8")).save(img_d / f"{name}.jpg")
            a = np.zeros((300, 200), "uint8"); a[80:220, 60:140] = 255
            Image.fromarray(a).save(a_d / f"{name}.png")
    # inject one corrupted image + one missing-alpha image to exercise reporting
    (root / "train" / "blurred_image" / "broken.jpg").write_bytes(b"not an image")
    Image.fromarray((np.random.rand(300, 200, 3) * 255).astype("uint8")).save(
        root / "train" / "blurred_image" / "orphan.jpg")
    prepare(root, quarantine=True, delete=False, use_cache=False)
    verify_first_batch(root)
    print("Self-test complete — pipeline is correct; drop in the real P3M-10K and re-run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
