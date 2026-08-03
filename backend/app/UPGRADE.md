# AI-editing upgrade — modules, flags, weights, fallbacks

Every upgrade component is **optional and flag-gated** (`app/upgrade.py`), so existing projects keep
working with no retraining, no schema change, and no API change. A component is **active** only when
its flag is on AND its weights resolve on disk; otherwise the documented **fallback** runs.

## Configuration
- Env: `CULLEDIT_UP_<KEY>=1|0` (e.g. `CULLEDIT_UP_HDRNET=1`).
- File: `models/upgrade.json` → `{ "hdrnet": true, "ia_3dlut": {"enabled": true} }`.
- Precedence: **env > models/upgrade.json > default**.
- Inspect: `python -c "from app import upgrade,json; print(json.dumps(upgrade.status(),indent=2))"`.

## Status of the spec (what already existed vs. what's new)
| Spec item | State |
|---|---|
| 1. Preprocessing (LibRaw/lens/demosaic/EXIF/histogram) | **unchanged** — kept as-is |
| 6. Independent per-slider heads | **already present** (`training/develop_params.py`) |
| 7. OpenCV LSD straighten | **already present** (`app/straighten/`) |
| 7. BiSeNet face parse | **already present** (`seg/bisenet_faceparse.onnx`) |
| 8. Flag/fallback system | **built** — `app/upgrade.py` |
| 3. Quality evaluators (gate only) | **built** — `app/quality/` (classical always; NIMA/MUSIQ/MANIQA optional) |
| 2. Fused backbones, 4/5. IA-3DLUT/HDRNet, 7-heavy seg | **scaffolded + gated OFF** — see rollout |

## Weight locations (relative to `models/`)
| Key | Weights | Fallback if absent |
|---|---|---|
| dinov2_primary | `encoders/dinov2_vitl14.onnx` | existing classical feature vector |
| siglip2 | `encoders/siglip2_so400m.onnx` | skip semantic embedding |
| eva_clip | `encoders/eva_clip.onnx` | skip aesthetic embedding |
| internvit | `encoders/internvit.onnx` | skip scene embedding |
| feature_fusion | `encoders/fusion.pt` | use single active backbone |
| quality_eval | `quality/{nima,musiq,maniqa}.onnx` | **classical** exposure/blur/clip/sat metrics |
| iqa_ensemble | `quality/{nima,musiq,maniqa}.onnx` | **classical** sharpness/exposure quality floor |
| aimv2 | `encoders/aimv2.onnx` | no AIMv2 features (IQA models still score) |
| curl_enhance | `enhance/curl.onnx` | no CURL grade (develop pipeline untouched) |

## Quality ENSEMBLE (NIMA + MUSIQ + MANIQA, run simultaneously) — `app/quality/ensemble.py`
`score_image(rgb) -> EnsembleScore(overall[0,1], aesthetic[1,10]=NIMA, technical[0,1]=mean(MUSIQ,MANIQA), per_model, active[])`.
- Members run **concurrently** (independent ONNX sessions) and fuse into one ranking number.
- A **classical** sharpness/exposure score is always computed, so the ensemble returns a usable
  value with **zero** learned models installed (graceful degradation).
- Correct per-model I/O (`app/quality/iqa.py`): NIMA = 10-bin distribution → mean score; MUSIQ/
  MANIQA = single MOS normalised to [0,1]. (The old code took a raw `output.mean()` — wrong for all.)
- **Consumers**: the edit **quality gate** (`quality_eval`, already on) and, behind
  `CULLEDIT_CULL_IQA` (default OFF, measured before it earns a weight), **culling** as a per-frame
  `iqa_score` signal that does NOT yet change the cull decision. **Never** wired into WB/tone —
  physical targets where semantic/aesthetic models were measured to hurt (see the DINOv2 WB finding).

## AIMv2 (Apple) — ENCODER, not a scorer
`app/quality/iqa.aimv2_embed(rgb)` returns an L2-normalised feature vector. Idle until a head
trained on those features consumes it (same honest status as DINOv2/SigLIP2). Kept out of WB.

## CURL — global enhancement (MIT-Adobe FiveK) — `app/enhance/curl.py`
`enhance_curl(rgb, strength) -> rgb`. Optional creative global tone/colour grade applied AFTER
exposure/WB/tone; passthrough when the flag/weight are absent. Trained on the **FiveK dataset**
(a DATASET, registered in `app/datasets.py`, not a runtime model). Must beat the develop
benchmark before it touches output.

## Procurement
`python tools/quality_models.py {status|fetch|demo <img>}` — registers/reports the weights and
records exact conversion recipes (NIMA/MUSIQ from TF, MANIQA/CURL from torch, AIMv2 from HF).
Weights are NOT vendored (licence + size); a model is ACTIVE only once its weight is on disk and
its flag is on — status shows precisely that.
| ia_3dlut | `grade/ia_3dlut.pt` | no creative LUT (tone/WB untouched regardless) |
| hdrnet / deeplpf | `local/hdrnet.pt` / `local/deeplpf.pt` | no local enhancement |
| segformer_sky | `seg/segformer_sky.onnx` | no sky mask |
| vitmatte_hair | `seg/vitmatte.onnx` | P3M / MODNet matte (already present) |
| u2net_saliency | `seg/u2net.onnx` | OpenCV saliency (already used for crop) |
| depth_anything | `seg/depth_anything_v2.onnx` | no depth-aware local edits |

## Quality evaluator (point 3) — a GATE, never a predictor
`app.quality.evaluate(rendered_rgb) -> QualityReport(verdict, issues, metrics, scores)`.
- `verdict`: `ok` | `refine` | `reject`. Hard exposure/clipping ⇒ reject; softness/over-saturation ⇒ refine.
- Classical metrics run always (offline, deterministic). NIMA/MUSIQ/MANIQA add learned scores only
  when installed+enabled; a strong NIMA can rescue a soft `refine`→`ok` but **never** a hard clip reject.
- It only judges output; it does not predict any Lightroom control.

## Rollout for the heavy/unmeasured components (points 2, 4, 5, 7-heavy)
These default **OFF** and are gated because of two facts this project already established:
1. **The 16 GB Mac can't hold them** — four fused vision backbones + IA-3DLUT + HDRNet + heavy seg is
   15–30 GB of models. Target the **RTX 3060 Ti (CUDA)**; on the Mac keep them off (MPS fallback/CPU).
2. **Nothing merges without beating the WB/develop benchmark** — DINOv2 & SigLIP2 are already installed
   but `consumed=False` (idle) because they didn't help. New backbones/graders must be measured
   (`tools/measure_wb_loso.py`, `app/wb/benchmark.py`, and the develop LOSO) and only flipped on if
   they beat the baseline on a held-out shoot.

**Order to add, each measured before the next:** (a) one backbone (DINOv2-L) into the feature vector →
measure; (b) SigLIP2 concat → measure; (c) fusion head → measure; (d) IA-3DLUT creative-only grade
(post-tone, never touching exposure/WB/tone sliders) → visual A/B + benchmark; (e) HDRNet local on
face/sky/dress masks → A/B. Anything that doesn't beat baseline stays off (auto-disable rule).
