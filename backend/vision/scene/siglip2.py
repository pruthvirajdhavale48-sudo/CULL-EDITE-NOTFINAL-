"""SigLIP2 zero-shot scene + wedding-event classification (spec §10, §11).

Replaces CLIP for scene understanding with `google/siglip2-so400m-patch14-384` (the existing CLIP
path is left intact — this is a separate, opt-in module). Zero-shot: the image embedding is
compared to a precomputed bank of text-prompt embeddings (one natural-language description per
label), sigmoid-scored (SigLIP is sigmoid-trained), and the top label + confidence returned.

  scene_type / scene_confidence   — spec §10 label set
  event_type / event_confidence   — spec §11 wedding-event label set

Frozen, lazy, batched, CPU/CUDA/MPS + FP16 on CUDA (via vision.device). Fully graceful: if
transformers or the weights are unavailable, `available` is False and callers skip it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import get_config
from ..device import autocast, resolve_device, use_fp16

# spec §10 — natural-language prompt per scene label (SigLIP likes descriptive prompts)
SCENE_PROMPTS: Dict[str, str] = {
    "Bride": "a photograph of the bride at a wedding",
    "Groom": "a photograph of the groom at a wedding",
    "Family": "a family group photo at a wedding",
    "Group": "a large group photo of wedding guests",
    "Ceremony": "a wedding ceremony taking place",
    "Reception": "a wedding reception party",
    "Dance": "people dancing at a wedding",
    "Decor": "wedding decorations, flowers and stage decor",
    "Couple Portrait": "a portrait of the wedding couple together",
    "Detail Shot": "a close-up detail photo of wedding rings, jewellery or shoes",
    "Ring Exchange": "the couple exchanging wedding rings",
    "Venue": "a wide photograph of the wedding venue",
    "Outdoor": "an outdoor photograph in daylight",
    "Indoor": "an indoor photograph inside a hall",
}

# spec §11 — wedding-event label set
EVENT_PROMPTS: Dict[str, str] = {
    "Bride Entry": "the bride making her grand entrance at a wedding",
    "Groom Entry": "the groom making his entrance at a wedding",
    "Varmala": "the bride and groom exchanging flower garlands (varmala/jaimala)",
    "Haldi": "a haldi ceremony with turmeric paste",
    "Mehendi": "a mehendi henna ceremony",
    "Sangeet": "a sangeet music and dance night",
    "Wedding Ceremony": "the main wedding ceremony rituals",
    "Reception": "a wedding reception celebration",
    "Cake Cutting": "the couple cutting a wedding cake",
    "First Dance": "the couple's first dance",
    "Family Portrait": "a posed family portrait at a wedding",
    "Couple Portrait": "a romantic portrait of the couple",
    "Decor": "wedding decoration and stage setup",
    "Food": "food, catering or a dinner buffet at a wedding",
    "Candid": "a candid unposed moment at a wedding",
}


@dataclass
class SceneResult:
    scene_type: str
    scene_confidence: float
    event_type: str
    event_confidence: float
    scene_scores: Dict[str, float]
    event_scores: Dict[str, float]


class SigLIP2Scene:
    def __init__(self, model_id: Optional[str] = None, device: str = "auto",
                 fp16: bool = True, cache_dir: Optional[str] = None):
        cfg = get_config()
        self.model_id = model_id or cfg.siglip2_id
        self.device = resolve_device(device)
        self.fp16 = use_fp16(self.device, fp16)
        self.cache_dir = cache_dir
        self._model = None
        self._proc = None
        self._scene_txt = None            # cached text embeddings
        self._event_txt = None
        self._unavailable = False

    def _ensure(self) -> bool:
        if self._model is not None:
            return True
        if self._unavailable:
            return False
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
            self._proc = AutoProcessor.from_pretrained(self.model_id, cache_dir=self.cache_dir)
            m = AutoModel.from_pretrained(self.model_id, cache_dir=self.cache_dir)
            m.eval().to(self.device)
            for p in m.parameters():
                p.requires_grad_(False)
            self._model = m
            self._scene_txt = self._embed_text(list(SCENE_PROMPTS.values()))
            self._event_txt = self._embed_text(list(EVENT_PROMPTS.values()))
            return True
        except Exception:                                # noqa: BLE001
            self._unavailable = True
            return False

    @property
    def available(self) -> bool:
        return self._ensure()

    @staticmethod
    def _coerce(out):
        """Any HF output (tensor / ModelOutput / tuple) -> a (N, D) tensor."""
        import torch
        if isinstance(out, torch.Tensor):
            return out
        if getattr(out, "pooler_output", None) is not None:
            return out.pooler_output
        lhs = getattr(out, "last_hidden_state", None)
        if lhs is not None:
            return lhs.mean(dim=1) if lhs.dim() == 3 else lhs
        return out[0] if isinstance(out, (tuple, list)) else out

    def _embed_text(self, prompts: List[str]):
        import torch
        import torch.nn.functional as F
        inp = self._proc(text=prompts, return_tensors="pt", padding="max_length")
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.no_grad():
            t = self._coerce(self._model.get_text_features(**inp))
        return F.normalize(t, dim=-1)

    def classify_batch(self, images: Sequence) -> List[SceneResult]:
        if not images or not self._ensure():
            return [self._empty() for _ in images]
        import torch
        import torch.nn.functional as F
        from PIL import Image
        pil = []
        for im in images:
            arr = np.asarray(im)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * (255 if arr.max() <= 1.5 else 1), 0, 255).astype(np.uint8)
            pil.append(Image.fromarray(arr[..., :3]))
        out: List[SceneResult] = []
        bs = get_config().batch_size
        scene_lbls, event_lbls = list(SCENE_PROMPTS), list(EVENT_PROMPTS)
        for i in range(0, len(pil), bs):
            batch = pil[i:i + bs]
            inp = self._proc(images=batch, return_tensors="pt")
            inp = {k: v.to(self.device) for k, v in inp.items()}
            with torch.no_grad(), autocast(self.device, self.fp16):
                img = F.normalize(self._coerce(self._model.get_image_features(**inp)).float(), dim=-1)
            s_sim = torch.sigmoid(img @ self._scene_txt.T.float()).cpu().numpy()
            e_sim = torch.sigmoid(img @ self._event_txt.T.float()).cpu().numpy()
            for si, ei in zip(s_sim, e_sim):
                s_best, e_best = int(si.argmax()), int(ei.argmax())
                out.append(SceneResult(
                    scene_lbls[s_best], float(si[s_best]),
                    event_lbls[e_best], float(ei[e_best]),
                    {scene_lbls[j]: float(si[j]) for j in range(len(scene_lbls))},
                    {event_lbls[j]: float(ei[j]) for j in range(len(event_lbls))}))
        return out

    def classify(self, image) -> SceneResult:
        return self.classify_batch([image])[0]

    @staticmethod
    def _empty() -> SceneResult:
        return SceneResult("", 0.0, "", 0.0, {}, {})


_MODEL: Optional[SigLIP2Scene] = None


def get_scene_model() -> SigLIP2Scene:
    global _MODEL
    if _MODEL is None:
        cfg = get_config()
        _MODEL = SigLIP2Scene(device=cfg.device, fp16=cfg.fp16)
    return _MODEL
