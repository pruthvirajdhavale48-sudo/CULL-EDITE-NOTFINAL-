"""Photographic INTENT — what kind of picture the photographer was trying to make.

This exists to answer one question the culling engine could not previously ask: *what
is this frame for?* A ring macro and a bride close-up are not competing photographs,
and ranking them against each other is how detail shots get binned for being "soft".

Why the split below is what it is — both halves are measured, not guessed:

  FACES DECIDE portrait/couple/group.  Zero-shot CLIP is BAD at this: asked for "a
  close-up portrait of a person's face at a wedding" on 60 real frames from this
  photographer's catalogs it returned a ceremony couple, a black-and-white couple, a
  man lying down, and a man on a swing (at 0.93 confidence). Not one close-up. A
  portrait is FACE GEOMETRY — one large face — which YuNet already measures exactly and
  cheaply. Using CLIP here would be worse than the detector we already run.

  CLIP DECIDES detail/decor/venue.  On the same 60 frames it was strong precisely where
  YuNet is blind — frames with no faces at all: mandap 1.00, stage/backdrop 1.00,
  jewellery flat-lay 0.97. That is the semantic half the geometry cannot see.

Cost: CLIP ViT-B/32 batched on Apple Silicon (MPS) measured **6.2 ms/image** — about 30
seconds for a 5,000-photo wedding. It is only ever run on the frames that need it (no
faces), so the real cost is a fraction of that. Without CLIP (or torch), the module
degrades to geometry alone and still separates portrait/couple/group from "no-face",
which is what the ranking pool actually needs.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Dict, List, Optional, Sequence

log = logging.getLogger("cullandedit.culling.intent")

# The intent classes. These are RANKING POOLS, not labels for the UI: frames are only
# ever percentile-ranked against other frames of the same intent.
PORTRAIT = "portrait"
COUPLE = "couple"
GROUP = "group"
DETAIL = "detail"          # rings, jewellery, invitation, cake, shoes — an object, close
DECOR = "decor"            # mandap, stage, flowers, table setup — a scene, no people
WIDE = "wide"              # venue / establishing / landscape
CANDID = "candid"          # people, but small in frame — documentary
INTENTS = (PORTRAIT, COUPLE, GROUP, DETAIL, DECOR, WIDE, CANDID)

# Frames whose subject is an OBJECT or a SCENE, not a face. These must never be
# penalised for missing faces, and must never be ranked against portraits.
NO_FACE_INTENTS = (DETAIL, DECOR, WIDE)

# A face this big (share of frame) means the photographer moved in for a portrait.
# Calibrated against face_prominence, which is already normalised (area/0.06 clipped).
PORTRAIT_PROMINENCE = 0.55
# Below this the people are incidental to the scene — a candid, not a posed portrait.
CANDID_PROMINENCE = 0.18

_CLIP_ENABLED = os.environ.get("CULLEDIT_CULL_CLIP", "1") != "0"

# The no-face prompts. Deliberately only the classes CLIP was measured to be good at.
_PROMPTS = {
    DETAIL: "a close-up macro photograph of an object: wedding rings, jewellery, "
            "invitation, cake, shoes or flowers",
    DECOR: "a photograph of wedding decorations, stage, mandap, floral backdrop or "
           "table setup",
    WIDE: "a wide establishing photograph of a venue, building or landscape",
}

_lock = threading.Lock()
_model = None
_tried = False


def _get_clip():
    """(model, preprocess, text_features, device) or None. Process-wide singleton —
    building it costs ~55 s, inference is milliseconds."""
    global _model, _tried
    if _tried:
        return _model
    with _lock:
        if _tried:
            return _model
        _tried = True
        if not _CLIP_ENABLED:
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
            keys = list(_PROMPTS)
            with torch.no_grad():
                tf = model.encode_text(tok([_PROMPTS[k] for k in keys]).to(dev))
                tf = tf / tf.norm(dim=-1, keepdim=True)
            _model = (model, pre, tf, keys, dev, torch)
            log.info("CLIP (ViT-B/32) loaded on %s for no-face intent", dev)
        except Exception as e:
            log.info("CLIP unavailable (%s) — intent falls back to geometry only", e)
            _model = None
        return _model


def available() -> bool:
    return _get_clip() is not None


def _from_geometry(sig) -> Optional[str]:
    """Intent from FACE GEOMETRY alone. None when there is no face to reason about,
    which is exactly when CLIP is worth asking."""
    n = int(getattr(sig, "n_faces", 0) or 0)
    if n <= 0:
        return None
    prom = float(getattr(sig, "face_prominence", 0.0) or 0.0)
    # HOW MANY people is decided before HOW BIG they are. Testing prominence first (as
    # this did) sent every group photo whose faces were individually small — which is
    # most of them, a five-person group is five small faces — to CANDID, and the GROUP
    # pool collapsed to 1 frame in 160. Head-count is the reliable signal; prominence
    # only separates a posed close-up from an incidental one.
    if n >= 3:
        return GROUP
    if n == 2:
        return COUPLE if prom >= CANDID_PROMINENCE else CANDID
    return PORTRAIT if prom >= PORTRAIT_PROMINENCE else CANDID


def _clip_batch(paths: Sequence[str], batch: int = 32):
    """Zero-shot label + confidence for each path, over the no-face prompt set."""
    got = _get_clip()
    if got is None:
        return None
    model, pre, tf, keys, dev, torch = got
    from PIL import Image
    out: List[tuple] = []
    for s in range(0, len(paths), batch):
        chunk = paths[s:s + batch]
        ims = []
        keep = []
        for p in chunk:
            try:
                ims.append(pre(Image.open(p).convert("RGB")))
                keep.append(p)
            except Exception:
                out.append((p, None, 0.0))
        if not ims:
            continue
        try:
            with torch.no_grad():
                x = torch.stack(ims).to(dev)
                f = model.encode_image(x)
                f = f / f.norm(dim=-1, keepdim=True)
                sim = (100.0 * f @ tf.T).softmax(dim=-1).cpu().numpy()
        except Exception as e:
            log.debug("CLIP batch failed: %s", e)
            return None
        for p, row in zip(keep, sim):
            j = int(row.argmax())
            out.append((p, keys[j], float(row[j])))
    return {p: (lbl, c) for p, lbl, c in out}


def classify(paths: Sequence[Optional[str]], signals: Dict[int, object]) -> Dict[int, str]:
    """idx -> intent, for every frame. Never raises: any failure degrades to geometry.

    Frames WITH a face are decided by geometry (measured: better than CLIP). Only the
    frames with NO face are sent to CLIP, in one batch, so the cost scales with the
    number of detail/decor frames rather than the whole shoot.
    """
    out: Dict[int, str] = {}
    need_clip: List[int] = []

    for i in range(len(paths)):
        g = _from_geometry(signals[i])
        if g is not None:
            out[i] = g
        else:
            need_clip.append(i)

    if not need_clip:
        return out

    valid = [(i, paths[i]) for i in need_clip if paths[i]]
    labels = _clip_batch([p for _, p in valid]) if valid else None

    for i in need_clip:
        p = paths[i]
        lbl = None
        if labels and p:
            lbl, conf = labels.get(p, (None, 0.0))
            # A low-confidence guess is worse than the honest default: DECOR is the
            # safest no-face pool (it is the most common and the least specific).
            if conf < 0.40:
                lbl = None
        out[i] = lbl or DECOR
    return out


def pools(intents: Dict[int, str]) -> Dict[str, List[int]]:
    """Group frame indices by intent — these are the percentile-ranking pools."""
    p: Dict[str, List[int]] = {}
    for i, k in intents.items():
        p.setdefault(k, []).append(i)
    return p
