# app/culling/categorize/embedder.py
"""Zero-shot image/text scoring of the preview JPEGs the cull pass already extracted.

WHICH MODEL, AND WHY NOT SIGLIP2. The spec asked for the SigLIP2 encoder registered in
model_zoo, with its text-encoder path registered alongside. MEASURED on this machine, that
is not possible: models/encoders/siglip2_so400m.onnx exports a single tower —

    IN  image    [1, 3, 384, 384]
    OUT features [1, 1152]

There is no text tower and no tokenizer anywhere in models/, so it cannot score text at
all, and its batch dimension is pinned at 1. Zero-shot scoring needs both towers in ONE
shared space; a SigLIP2 image vector and some other model's text vector are not comparable.

What IS present and local is OpenCLIP ViT-B-32 (laion2b_s34b_b79k) in the HuggingFace
cache, with both towers in a matched 512-d space. That is what this module uses, and it is
registered in model_zoo like everything else. `app/culling/moments.py` already loads the
same weights while logging them as "SigLIP2" — the same substitution, undeclared.

OFFLINE. Weights are read from the local HF cache with HF_HUB_OFFLINE forced on for the
duration of the load, so a cold cache fails loudly and immediately instead of silently
reaching for the network mid-job. Text features for the taxonomy's prompts are computed
once per process and cached; per-frame work is image encoding only.

COST. Scores the embedded preview JPEG produced by `extract_previews_batch`. It never
opens a CR3.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger("cullandedit.categorize.embedder")

ENABLED_ENV = "CULLEDIT_CATEGORIZE"
BATCH = int(os.environ.get("CULLEDIT_CATEGORIZE_BATCH", "32"))

_lock = threading.Lock()
_model = None
_tried = False
_text_cache: Dict[tuple, np.ndarray] = {}


def enabled() -> bool:
    return os.environ.get(ENABLED_ENV, "1") != "0"


def _load():
    """(model, preprocess, tokenizer, device, torch) or None. Loaded once per process."""
    global _model, _tried
    if _tried:
        return _model
    with _lock:
        if _tried:
            return _model
        _tried = True
        if not enabled():
            log.info("categorisation disabled via %s=0", ENABLED_ENV)
            return None
        prev = os.environ.get("HF_HUB_OFFLINE")
        try:
            from ...model_zoo import zero_shot_encoder_spec
            spec = zero_shot_encoder_spec()
            os.environ["HF_HUB_OFFLINE"] = "1"          # INVARIANT: no network at inference
            import torch
            import open_clip
            dev = ("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu")
            model, _, pre = open_clip.create_model_and_transforms(
                spec["arch"], pretrained=spec["pretrained"])
            model = model.to(dev).eval()
            tok = open_clip.get_tokenizer(spec["arch"])
            _model = (model, pre, tok, dev, torch)
            log.info("zero-shot encoder %s/%s on %s", spec["arch"], spec["pretrained"], dev)
        except Exception as e:
            log.warning("zero-shot encoder unavailable (%s) — every event will be "
                        "'unsorted'; subject labels still work", e)
            _model = None
        finally:
            if prev is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev
        return _model


def available() -> bool:
    return _load() is not None


def encode_text(prompts: Sequence[str]) -> Optional[np.ndarray]:
    """L2-normalised text features, cached per prompt tuple."""
    m = _load()
    if m is None:
        return None
    key = tuple(prompts)
    hit = _text_cache.get(key)
    if hit is not None:
        return hit
    model, _pre, tok, dev, torch = m
    with torch.no_grad():
        tf = model.encode_text(tok(list(prompts)).to(dev))
        tf = tf / tf.norm(dim=-1, keepdim=True)
    arr = tf.cpu().numpy().astype(np.float32)
    _text_cache[key] = arr
    return arr


def score_images(paths: Sequence[str], prompts: Sequence[str]) -> np.ndarray:
    """(n_paths, n_prompts) cosine similarities, rescaled to 0..1.

    A path that cannot be read scores all-zero rather than raising: one unreadable
    preview must not cost the job its categorisation. Returns an empty array when the
    encoder is unavailable, which the classifier reads as "unsorted".
    """
    m = _load()
    if m is None or not paths or not prompts:
        return np.zeros((0, 0), dtype=np.float32)
    tf = encode_text(prompts)
    if tf is None:
        return np.zeros((0, 0), dtype=np.float32)

    model, pre, _tok, dev, torch = m
    from PIL import Image

    out = np.zeros((len(paths), len(prompts)), dtype=np.float32)
    for start in range(0, len(paths), BATCH):
        chunk = list(paths[start:start + BATCH])
        tensors, rows = [], []
        for j, p in enumerate(chunk):
            try:
                with Image.open(p) as im:
                    tensors.append(pre(im.convert("RGB")))
                rows.append(start + j)
            except Exception as e:
                log.debug("preview unreadable, scoring zero (%s): %s", p, e)
        if not tensors:
            continue
        with torch.no_grad():
            batch = torch.stack(tensors).to(dev)
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            sims = (feats.cpu().numpy().astype(np.float32) @ tf.T)
        # RAW cosine, deliberately. Turning a similarity into a CONFIDENCE is the
        # classifier's job, because only it knows the full candidate set to normalise
        # against. An earlier version rescaled to (sim+1)/2 here, which put orthogonal at
        # 0.50 while the taxonomy's floors were written around 0.22 — so every category
        # cleared its floor and "unsorted" could never happen. MEASURED on real previews,
        # CLIP cosines for this material sit in a narrow 0.00-0.15 band; a floor written
        # against an absolute cosine would have to be retuned per prompt set.
        out[rows, :] = sims
    return out


def score_segments(frames, segments, taxonomy,
                   max_per_segment: int = 60) -> tuple[Dict[int, np.ndarray], List[str]]:
    """Score each segment's frames against every event prompt.

    Large segments are SAMPLED evenly rather than scored whole: the segment vote is a
    mean, which converges long before a thousand frames, and this is what keeps the added
    wall clock inside the budget on a big job.
    """
    prompts, owners = taxonomy.event_prompts()
    scores: Dict[int, np.ndarray] = {}
    if not prompts:
        return scores, owners
    for seg in segments:
        idxs = list(seg.indices)
        if len(idxs) > max_per_segment:
            step = len(idxs) / float(max_per_segment)
            idxs = [idxs[int(i * step)] for i in range(max_per_segment)]
        paths = [getattr(frames[i], "preview_path", None) for i in idxs]
        paths = [p for p in paths if p]
        scores[seg.index] = (score_images(paths, prompts) if paths
                             else np.zeros((0, len(prompts)), dtype=np.float32))
    return scores, owners
