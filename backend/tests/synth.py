"""Synthetic fixture generation for offline testing.

We cannot ship real CR3s, and exiftool cannot read a fabricated RAW. So the
synthetic path builds `Frame` objects directly (bypassing exiftool) plus JPEG
preview images with controlled color casts, letting us exercise clustering,
culling, WB resolution, and delivery end-to-end with zero external assets.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

from app.ingest.job_model import Frame, WBAsShot


def make_preview(path: Path, base_rgb, faces: int = 0, sharp: bool = True,
                 seed: int = 0) -> Path:
    """Write a 512x341 JPEG with a color cast; optionally draw simple 'faces'."""
    rng = np.random.default_rng(seed)
    h, w = 341, 512
    img = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        img[:, :, c] = base_rgb[c]
    img += rng.normal(0, 6, img.shape)
    # simple skin-toned ellipses as 'faces'
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(faces):
        cx = int((i + 1) * w / (faces + 1))
        cy = h // 2
        mask = ((xx - cx) / 40) ** 2 + ((yy - cy) / 55) ** 2 < 1
        skin = np.array([205, 160, 135], dtype=np.float32)
        for c in range(3):
            img[:, :, c] = np.where(mask, skin[c], img[:, :, c])
    if not sharp:
        # cheap blur via downscale/upscale
        small = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((w // 6, h // 6))
        img = np.asarray(small.resize((w, h))).astype(np.float32)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path, quality=90)
    return path


def synth_style_samples(n_clusters: int = 12, per_cluster: int = 22, seed: int = 3):
    """Generate >=240 style Samples across clusters with a KNOWN, learnable
    delta-from-as-shot relationship + noise, for the training verification.

    Ground truth: the WB temp/tint deltas are a deterministic function of the
    image's color cast (captured in the feature vector), so a regressor should
    beat the zero-delta ('trust as-shot') baseline on held-out clusters.
    """
    from app.training.dataset import Sample
    from app.training.features import features_from_array

    rng = np.random.default_rng(seed)
    samples = []
    for c in range(n_clusters):
        # each cluster has its own lighting cast + as-shot WB
        cast = rng.uniform(-0.25, 0.25, size=3)  # RGB cast
        as_shot_temp = float(rng.uniform(3000, 8000))
        as_shot_tint = float(rng.uniform(-10, 10))
        for j in range(per_cluster):
            base = 0.5 + cast + rng.normal(0, 0.02, size=3)
            arr = np.clip(np.ones((64, 64, 3), dtype=np.float32) * base, 0, 1)
            feats = features_from_array(arr)
            # ground-truth deltas: warmer image (more red) -> cool it (negative temp delta)
            rb = float(base[0] - base[2])
            lum = float(base.mean())
            values = {
                "temp_delta": -1800.0 * rb + rng.normal(0, 80),
                "tint_delta": 30.0 * float(base[1] - base[2]) + rng.normal(0, 1.5),
                "exposure": -0.8 * (lum - 0.5) + rng.normal(0, 0.05),
                # a few other sliders correlated with the image so they also learn
                "contrast": 40.0 * (0.5 - lum) + rng.normal(0, 2),
                "vibrance": 30.0 * abs(rb) + rng.normal(0, 2),
                "clarity": 20.0 * (0.5 - lum) + rng.normal(0, 2),
                "blacks": -25.0 * (lum - 0.5) + rng.normal(0, 2),
            }
            samples.append(Sample(
                basename=f"C{c:02d}_{j:03d}", cluster_key=f"shoot_{c:02d}",
                features=feats, as_shot_temp=as_shot_temp, as_shot_tint=as_shot_tint,
                values=values, crop=None,
            ))
    return samples


def make_fake_lrcat(path: Path) -> Path:
    """Create a minimal SQLite that mimics the LrC tables our reader queries."""
    import sqlite3
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE Adobe_images (id_local INTEGER PRIMARY KEY, id_global TEXT,
            rootFile INTEGER, captureTime TEXT);
        CREATE TABLE Adobe_imageDevelopSettings (id_local INTEGER PRIMARY KEY,
            image INTEGER, text TEXT);
        CREATE TABLE AgLibraryFile (id_local INTEGER PRIMARY KEY, baseName TEXT,
            folder INTEGER);
        CREATE TABLE AgLibraryFolder (id_local INTEGER PRIMARY KEY, pathFromRoot TEXT,
            rootFolder INTEGER);
        CREATE TABLE AgLibraryRootFolder (id_local INTEGER PRIMARY KEY, absolutePath TEXT,
            name TEXT);
        """
    )
    con.execute("INSERT INTO AgLibraryRootFolder VALUES (1, '/Volumes/Photos/', 'Photos')")
    con.execute("INSERT INTO AgLibraryFolder VALUES (1, 'Weddings/Smith/', 1)")
    con.execute("INSERT INTO AgLibraryFile VALUES (10, 'TJSD6246', 1)")
    con.execute("INSERT INTO Adobe_images VALUES (100, 'g100', 10, '2024-06-15T14:32:01')")
    devtext = ("s = { Temperature = 5200, Tint = 8, Exposure2012 = 0.35, "
               "Contrast2012 = 15, Highlights2012 = -30, Shadows2012 = 25, "
               "Whites2012 = 10, Blacks2012 = -12, Texture = 8, Clarity2012 = 6, "
               "Dehaze = 4, Vibrance = 12, Saturation = -3, "
               "HasCrop = true, CropTop = 0.05, CropLeft = 0.02, CropBottom = 0.95, "
               "CropRight = 0.98, CropAngle = 0.0 }")
    con.execute("INSERT INTO Adobe_imageDevelopSettings VALUES (1000, 100, ?)", (devtext,))
    con.commit(); con.close()
    return path


def synth_frames(preview_dir: Path, n: int = 24, start_epoch: float = 1_700_000_000.0,
                 clusters: int = 3) -> List[Frame]:
    """Create n synthetic frames across a few lighting sessions with bursts."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    frames: List[Frame] = []
    # cluster color casts: warm indoor, neutral, cool outdoor
    casts = [
        (185, 150, 110),  # warm
        (150, 150, 150),  # neutral
        (120, 140, 185),  # cool outdoor
    ]
    as_shot_temps = [3200.0, 5200.0, 7200.0]
    t = start_epoch
    idx = 0
    per = max(1, n // clusters)
    for ci in range(clusters):
        cast = casts[ci % len(casts)]
        for j in range(per):
            idx += 1
            # bursts of 3: same second-ish, near-duplicate previews
            burst_pos = j % 3
            t += 0.4 if burst_pos != 0 else 30.0
            name = f"TJSD{6000 + idx:04d}"
            p = preview_dir / f"{name}.jpg"
            make_preview(p, cast, faces=1 if idx % 4 else 0,
                         sharp=(idx % 7 != 0), seed=idx)
            fr = Frame(
                raw_path=str(preview_dir / f"{name}.CR3"),
                basename=name,
                iso=[100, 400, 1600][ci % 3],
                shutter="1/200", aperture=2.8, lens="RF50mm F1.2 L USM",
                capture_time=None, capture_epoch=t, orientation=1,
                wb=WBAsShot(color_temp_as_shot=as_shot_temps[ci % 3],
                            color_temp_measured=as_shot_temps[ci % 3] + 150,
                            rggb_levels_as_shot=[2048.0, 1024.0, 1024.0, 1400.0]),
                preview_path=str(p),
            )
            frames.append(fr)
        t += 600.0  # big gap between sessions
    return frames
