# editor — AI Edit-Learning pipeline

Predicts Lightroom **Develop parameters** directly from a RAW/preview + metadata (it is **not**
an image-to-image editor), learning the photographer's style from their own catalogs and
writing the recipe through the existing delivery path. It **extends** the codebase — it never
modifies White Balance, culling, or the catalog writer.

## Pipeline
```
RAW/preview ─┬─ DINOv2-Large ─┐
             └─ SigLIP2-Large ┴─ concat (2048-d) ─┐
metadata + handcrafted (V4 extractor) ────────────┼─ trunk ─ per-attribute heads ─ 53 sliders
photographer style latent (auto-discovered) ──────┘
                                                    └─ Temperature/Tint → deferred to WB V4
```

## Modules (Phase 6 — each independent)
| dir | role |
|---|---|
| `encoders/` | DINOv2-Large + SigLIP2-Large (HF PyTorch, **frozen**, lazy, CPU/CUDA/MPS, AMP, batch) + `EncoderFusion` (concat). Dims read at runtime. |
| `features/` | `TabularExtractor` reuses the measured V4 extractor (histograms/clipping/illuminant/skin/scene/camera) + `extras.py` (sky %, indoor/outdoor, golden hour, white/black %, dims). `FeatureAssembler` = visual + tabular. |
| `regression/` | `EditRegressor` — shared trunk over `[visual ; tabular ; style]` → **one head per slider**. |
| `style/` | `StyleEncoder` — per-photographer latent, discovered from data (id embedding or content MLP). No manual presets. |
| `dataset/` | catalog → `(visual, tabular, label)` samples with a disk **embedding cache** + chunked **batch** embedding. Labels = full `develop_params` schema. |
| `training/` | `CombinedLoss` (SmoothL1 + Huber + histogram + perceptual), AMP `fit_editor` (checkpoint + **resume**), metrics (MAE/RMSE/R²/slider-acc/colour/histogram). |
| `inference/` | `EditPredictor` (single + batch, lazy) → develop dict; `write_develop_xmp` (crs sidecar). |
| `evaluation/` | held-out `benchmark` vs the photographer + a mean-recipe baseline. |
| `pipeline.py` | `EditorModel` — net + scalers + config + registries; self-describing checkpoint. |

## Usage
```bash
# 0. one-time: download the encoders (~3 GB) into models/hf
python tools/editor_download_models.py

# 1. train (all catalogs). --no-encoders for a fast tabular-only run.
python tools/editor_train.py --catalogs A.lrcat B.lrcat C.lrcat --out data/editor/prod

# 2. evaluate on a held-out catalog
python tools/editor_evaluate.py --model data/editor/prod/model.pt --catalogs HELD.lrcat

# 3. inference → develop XMP sidecars (WB deferred to V4)
python tools/editor_infer.py --model data/editor/prod/model.pt --catalog C.lrcat --out-dir data/editor/xmp
```

## Design decisions (and honesty)
- **White balance is owned by WB V4.** The editor trains temp/tint heads (for style) but
  `skip_wb=True` by default omits them on write — the measured WB V4 system stays authoritative
  (Rule: "do not break White Balance").
- **Perceptual & colour/histogram "difference"** are computed in **parameter space**. A true
  pixel-space perceptual loss needs a renderer + pixels in the training loop, which contradicts
  the parametric / non-image-to-image design; the parameter-space proxies (histogram =
  1-D Wasserstein of each slider's distribution; perceptual = saliency-weighted L1) are honest
  substitutes. The heavy proxies default **off** until measured to help.
- **Nothing is claimed without the benchmark.** `editor_evaluate.py` reports the full metric
  suite vs the photographer and a mean-recipe baseline; graduating (and any Imagen/Aftershoot
  comparison) means beating it on a held-out shoot — the project's standing law. Point an
  Imagen/Aftershoot export at the same held set for a head-to-head on identical frames.
- **Graceful degradation.** A missing backbone (not downloaded / no torch) drops out of the
  visual vector; the model still trains/predicts on handcrafted + metadata. Everything loads
  lazily; embeddings are cached so a re-run skips the backbones.

## Status
Code complete and verified end-to-end (dataset → train → benchmark → save → infer → XMP) on a
subsample, with both encoders live (DINOv2 1024 + SigLIP2 1024 = 2048-d). The full 62 k-photo
training is a long run launched via `editor_train.py` (embeddings cache, so it is resumable and
one-time); the held-out benchmark is what decides whether it ships.
```
