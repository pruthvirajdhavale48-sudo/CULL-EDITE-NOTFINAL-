"""Semantic MOMENT classification — what is actually HAPPENING in the frame.

This goes beyond scene type (portrait, detail, reception) to identify specific wedding
moments that photographers care about: first kiss, ring exchange, first dance, toast,
cake cutting, bouquet toss, etc. These moments have distinct visual signatures that
SigLIP2 can recognize zero-shot.

A moment classification feeds the ranking heads as a strong signal — a "first kiss" frame
should rank above a generic "reception" frame even if technically slightly softer, because
the moment is irreplaceable. This is the key differentiator vs Aftershoot/Imagen.
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

log = logging.getLogger("cullandedit.culling.moments")

# Enable moment classification (off by default until weights are confirmed working)
_MOMENTS_ENABLED = os.environ.get("CULLEDIT_CULL_MOMENTS", "1") != "0"

# Wedding moments that matter — ordered by importance/irreplacability
# Each moment has a base weight (how much it boosts ranking) and a set of
# positive/negative visual cues for the zero-shot classifier.
MOMENTS = [
    # Ceremony moments (highest weight — once in a lifetime)
    ("first_kiss", "the bride and groom kissing at the altar", 1.0),
    ("ring_exchange", "the bride and groom exchanging wedding rings", 0.95),
    ("vows", "the bride and groom speaking wedding vows to each other", 0.9),
    ("ceremony_processional", "the bride walking down the aisle", 0.85),
    ("ceremony_recessional", "the bride and groom walking back up the aisle married", 0.8),
    ("unity_ceremony", "a unity candle, sand ceremony, or handfasting ritual", 0.75),
    
    # Reception moments (high weight — key memories)
    ("first_dance", "the bride and groom first dance as a married couple", 0.95),
    ("parent_dance", "a parent dancing with the bride or groom", 0.85),
    ("toast", "a person giving a wedding toast with a raised glass", 0.9),
    ("cake_cutting", "the bride and groom cutting the wedding cake together", 0.9),
    ("bouquet_toss", "the bride throwing the bouquet to single women", 0.8),
    ("garter_toss", "the groom throwing the garter to single men", 0.75),
    ("money_dance", "guests pinning money on the bride and groom while dancing", 0.7),
    
    # Getting ready moments (medium weight)
    ("dress_reveal", "the bride seeing herself in the wedding dress for the first time", 0.85),
    ("first_look", "the bride and groom seeing each other before the ceremony", 0.9),
    ("getting_ready_bride", "the bride having hair or makeup done", 0.6),
    ("getting_ready_groom", "the groom putting on his suit or tie", 0.55),
    
    # Details (lower weight but still meaningful)
    ("rings_detail", "close-up of wedding rings on a surface or held", 0.6),
    ("invitation_suite", "wedding invitation, place cards, or stationery detail", 0.5),
    ("floral_detail", "close-up of bouquet, centerpiece, or floral arrangement", 0.55),
    ("table_setting", "reception table place setting or decor detail", 0.5),
    ("cake_detail", "close-up of the wedding cake", 0.55),
    
    # Party/dancing (medium weight — energy matters)
    ("dance_floor", "guests dancing at the reception", 0.65),
    ("party_crowd", "crowd of guests celebrating, cheering, or clapping", 0.6),
    ("sparkler_exit", "guests holding sparklers for the couple's exit", 0.75),
    ("confetti_exit", "guests throwing confetti or petals for the couple's exit", 0.75),
    
    # Portraits (base weight — ranked by quality within type)
    ("couple_portrait", "posed portrait of the bride and groom together", 0.7),
    ("bridal_portrait", "posed portrait of the bride alone", 0.7),
    ("groom_portrait", "posed portrait of the groom alone", 0.65),
    ("bridal_party", "group photo of bridesmaids and/or groomsmen", 0.6),
    ("family_formals", "posed family group photo", 0.6),
    
    # Fallback
    ("other", "a wedding photo not matching a specific moment above", 0.3),
]

MOMENT_KEYS = [m[0] for m in MOMENTS]
MOMENT_PROMPTS = {m[0]: m[1] for m in MOMENTS}
MOMENT_WEIGHTS = {m[0]: m[2] for m in MOMENTS}

# High-priority moments that should nearly always be Selected if technically passable
MUST_KEEP_MOMENTS = {
    "first_kiss", "ring_exchange", "vows", "first_dance", "first_look",
    "dress_reveal", "ceremony_processional", "ceremony_recessional",
    "toast", "cake_cutting", "bouquet_toss", "sparkler_exit", "confetti_exit",
}


@dataclass(frozen=True)
class MomentResult:
    moment: str
    confidence: float
    weight: float
    all_scores: Dict[str, float]


_lock = threading.Lock()
_model = None
_tried = False


def _get_moment_model():
    """Load SigLIP2 for moment classification. Returns (model, preprocess, text_features, keys, device, torch) or None."""
    global _model, _tried
    if _tried:
        return _model
    with _lock:
        if _tried:
            return _model
        _tried = True
        if not _MOMENTS_ENABLED:
            log.info("Moment classification disabled via CULLEDIT_CULL_MOMENTS=0")
            _model = None
            return None
        try:
            import torch
            import open_clip
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            model, _, pre = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k")
            model = model.to(dev).eval()
            tok = open_clip.get_tokenizer("ViT-B-32")
            keys = MOMENT_KEYS
            prompts = [MOMENT_PROMPTS[k] for k in keys]
            with torch.no_grad():
                tf = model.encode_text(tok(prompts).to(dev))
                tf = tf / tf.norm(dim=-1, keepdim=True)
            _model = (model, pre, tf, keys, dev, torch)
            log.info("Moment classifier (SigLIP2 ViT-B/32) loaded on %s with %d moments", dev, len(keys))
        except Exception as e:
            log.info("Moment classifier unavailable (%s) — moments will be 'other'", e)
            _model = None
        return _model


def available() -> bool:
    return _get_moment_model() is not None


def _moment_batch(paths: List[str], batch: int = 32, progress_cb=None) -> Dict[str, Tuple[str, float]]:
    """Zero-shot moment classification for a batch of images."""
    got = _get_moment_model()
    if got is None:
        return {}
    model, pre, tf, keys, dev, torch = got
    from PIL import Image
    out: Dict[str, Tuple[str, float]] = {}
    n_batches = max(1, (len(paths) + batch - 1) // batch)

    # Image decode + CLIP preprocessing (resize/crop/normalize) is plain PIL/numpy work —
    # it never touches the GPU/MPS device the model itself runs on, so doing it one image
    # at a time left every batch waiting on serial disk-read + decode before the actual
    # (fast) forward pass ever started. Measured live on a real 1,781-photo job: the
    # model already correctly selects "mps" when available (this machine has it), yet the
    # backend process sat at 400-590% CPU for the whole phase — exactly the signature of
    # CPU-bound preprocessing dominating a GPU-bound model. Parallelized with threads (PIL
    # decode releases the GIL for its C-level work), one pool reused across every batch
    # rather than spun up 56 times. `ex.map` preserves input order, so `ims`/`keep` stay
    # correctly paired with no risk from completion-order races.
    _prep_workers = int(os.environ.get("CULLEDIT_MOMENT_PREP_WORKERS",
                                       min(8, max(2, os.cpu_count() or 4))))

    def _prep_one(p: str):
        try:
            return pre(Image.open(p).convert("RGB"))
        except Exception:
            return None

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=_prep_workers) as prep_pool:
      for bi, s in enumerate(range(0, len(paths), batch), start=1):
        if progress_cb:
            progress_cb(bi, n_batches)
        chunk = paths[s:s + batch]
        prepped = list(prep_pool.map(_prep_one, chunk))
        ims = []
        keep = []
        for p, im in zip(chunk, prepped):
            if im is not None:
                ims.append(im)
                keep.append(p)
            else:
                out[p] = ("other", 0.0)
        if not ims:
            continue
        try:
            with torch.no_grad():
                x = torch.stack(ims).to(dev)
                f = model.encode_image(x)
                f = f / f.norm(dim=-1, keepdim=True)
                sim = (100.0 * f @ tf.T).softmax(dim=-1).cpu().numpy()
        except Exception as e:
            log.debug("Moment batch failed: %s", e)
            return {}
        for p, row in zip(keep, sim):
            j = int(row.argmax())
            out[p] = (keys[j], float(row[j]))
    return out


def classify_moments(paths: List[str], signals: Dict[int, object], progress_cb=None) -> Dict[int, MomentResult]:
    """Classify the moment for each frame. Returns idx -> MomentResult.

    `progress_cb(batch_i, n_batches)`, when given, is called once per batch as this
    real (not instant) CLIP pass over every photo actually progresses.
    """
    out: Dict[int, MomentResult] = {}

    # Filter to frames that have valid preview paths
    valid = [(i, paths[i]) for i in range(len(paths)) if paths[i]]
    if not valid:
        for i in range(len(paths)):
            out[i] = MomentResult("other", 0.0, MOMENT_WEIGHTS["other"], {})
        return out

    labels = _moment_batch([p for _, p in valid], progress_cb=progress_cb)
    
    for i, p in valid:
        moment, conf = labels.get(p, ("other", 0.0))
        # Low confidence -> fallback to scene-based heuristic
        if conf < 0.35:
            moment = _fallback_moment(signals.get(i))
            conf = 0.2
        weight = MOMENT_WEIGHTS.get(moment, 0.3)
        # Build all_scores for transparency/debugging
        all_scores = {k: 0.0 for k in MOMENT_KEYS}
        all_scores[moment] = conf
        out[i] = MomentResult(moment, conf, weight, all_scores)
    
    # Fill in any missing indices
    for i in range(len(paths)):
        if i not in out:
            out[i] = MomentResult("other", 0.0, MOMENT_WEIGHTS["other"], {})
    
    return out


def _fallback_moment(sig) -> str:
    """Heuristic moment guess from existing signals when CLIP is unavailable/low-conf."""
    if sig is None:
        return "other"
    # Use face count, prominence, creative intent, scene
    n_faces = getattr(sig, "n_faces", 0)
    prom = getattr(sig, "face_prominence", 0.0)
    creative = getattr(sig, "creative_intent", "none")
    scene = getattr(sig, "v_scene", "").lower()
    
    if n_faces == 0:
        if "ring" in scene or "jewel" in scene:
            return "rings_detail"
        if "cake" in scene:
            return "cake_detail"
        if "floral" in scene or "flower" in scene or "bouquet" in scene:
            return "floral_detail"
        if "table" in scene or "decor" in scene:
            return "table_setting"
        if "invitation" in scene or "stationery" in scene:
            return "invitation_suite"
        return "other"
    
    if n_faces == 1:
        if prom > 0.5:
            if creative in ("silhouette", "backlit", "low_key"):
                return "bridal_portrait"
            return "bridal_portrait" if "bride" in scene else "groom_portrait"
        return "getting_ready_bride" if "bride" in scene else "getting_ready_groom"
    
    if n_faces == 2:
        if creative == "motion":
            return "first_dance"
        if "kiss" in scene or "kiss" in str(getattr(sig, "embrace", False)):
            return "first_kiss"
        if "ring" in scene:
            return "ring_exchange"
        return "couple_portrait"
    
    if n_faces >= 3:
        if "dance" in scene or creative == "motion":
            return "dance_floor"
        if "toast" in scene or "speech" in scene:
            return "toast"
        if "cake" in scene:
            return "cake_cutting"
        if "family" in scene or "group" in scene:
            return "family_formals"
        return "bridal_party"
    
    return "other"


def is_must_keep(moment: str) -> bool:
    """True for moments that should almost always be Selected if they pass quality gates."""
    return moment in MUST_KEEP_MOMENTS


def moment_weight(moment: str) -> float:
    """Ranking weight for a moment (0.3-1.0)."""
    return MOMENT_WEIGHTS.get(moment, 0.3)