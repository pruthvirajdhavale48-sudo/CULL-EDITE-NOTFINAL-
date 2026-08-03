# Model weights — sourcing & placement

## Quick setup

```bash
cd backend
python setup_models.py --list        # status + source of every model
python setup_models.py               # download everything obtainable
python setup_models.py sam2 yunet    # just specific models
```

Run it once on a networked machine; the app then runs 100% offline. Weights land
at the exact paths below, and the app auto-detects them — `/models` flips to
"present" and gated features (AI Masking / SAM 2, DINOv2 culling, etc.) enable.
Models that need a local export step print the exact command; models CullAndEdit
trains itself (style, flyaway) are produced in-app, not downloaded.



## Architecture (target)

```
RAW / embedded preview
        │
        ▼
Vision Encoder  ── DINOv2 (primary) / SigLIP2 (scene)   [encoders.py, model_zoo]
        │            └ classical 48-dim descriptor when weights absent
        ▼
Feature vector
        │
        ▼
Fusion network
        │
        ├── WB head          (Temperature, Tint — delta-from-as-shot)
        ├── Tone head        (Exposure, Contrast, Highlights, Shadows, Whites, Blacks)
        ├── Presence head    (Texture, Clarity, Dehaze, Vibrance, Saturation)
        ├── Curve head       (Parametric Shadows/Darks/Lights/Highlights)
        ├── Calibration head (ShadowTint, R/G/B Hue+Saturation)
        └── Crop head        (top/left/bottom/right/angle)
        │
        ▼
Lightroom parameters  →  XMP sidecar
```

The style model learns **24 develop sliders** across 5 groups (WB delta + tone +
presence + tone-curve + calibration) — not just temp/tint/exposure — mirroring
how Imagen/Aftershoot learn the whole recipe. Culling ranks with sharpness +
**composition (rule-of-thirds)** + **expression/eye-state** + burst similarity.
See `app/training/develop_params.py` for the canonical parameter list.



CullAndEdit is **100% local**: no weight is ever fetched at runtime. You place
weights on disk once; `model_zoo.py` is the single loader that finds them. Until a
weight is present, the corresponding stage uses a **classical fallback** (the app
still boots and runs — see each module's notes).

All paths below are **relative to `models/`** and must match
`backend/app/model_zoo.py`. `models/registry.example.json` is the machine-readable
version of this table.

## Layout

```
models/
├── detect/
│   └── face_detection_yunet_2023mar.onnx      # YuNet — face detection (culling)
├── insightface/
│   └── buffalo_l/                              # InsightFace pack (unzipped dir)
│       ├── det_10g.onnx  w600k_r50.onnx  ...
├── seg/
│   ├── bisenet_faceparse.onnx                  # BiSeNet — skin/hair parsing (WB L3, retouch)
│   └── modnet.onnx                             # MODNet — portrait matte
├── style/
│   ├── convnext_tiny_style.onnx               # TRAINED locally (Module 3)
│   ├── style_ridge.npz                         # numpy fallback (auto-written by train.py)
│   └── style_stats.json
└── retouch/
    ├── flyaway_unet.onnx                       # TRAINED locally (Module 5)
    ├── lama.onnx                               # inpainting / heal
    ├── gfpgan.onnx                             # face restoration
    └── realesrgan_x2.onnx                      # upscale
```

## Downloaded weights

| Model | File | Source | License |
|-------|------|--------|---------|
| **DINOv2** (ViT-B/14) | `encoders/dinov2_vitb14.onnx` | [dinov2](https://github.com/facebookresearch/dinov2) → export ONNX | Apache-2.0 |
| **SigLIP2** | `encoders/siglip2_so400m.onnx` | [SigLIP2 (HF)](https://huggingface.co/google) → export ONNX | Apache-2.0 |
| YuNet | `detect/face_detection_yunet_2023mar.onnx` | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| InsightFace `buffalo_l` | `insightface/buffalo_l/` | [insightface](https://github.com/deepinsight/insightface) | Research — verify for commercial |
| Face quality / eye-state / composition | `culling/*.onnx` | train from labels (or MANIQA/EAR heuristics) | your data |
| **YOLO** (subject) | `detect/yolo.onnx` | [ultralytics](https://github.com/ultralytics/ultralytics) → export ONNX | AGPL/commercial |
| **SAM 2** | `seg/sam2.onnx` | [segment-anything-2](https://github.com/facebookresearch/sam2) → export ONNX | Apache-2.0 |
| Horizon detector | `crop/horizon.onnx` | train (or classical Hough) | your data |
| BiSeNet face-parse | `seg/bisenet_faceparse.onnx` | [face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch) → export ONNX | MIT |
| MODNet | `seg/modnet.onnx` | [MODNet](https://github.com/ZHKKKe/MODNet) | Apache-2.0 |
| LaMa | `retouch/lama.onnx` | [lama](https://github.com/advimman/lama) → export ONNX | Apache-2.0 |
| Diffusion inpaint | `retouch/diffusion_inpaint.onnx` | SD-inpaint / your pipeline → export ONNX | model-dependent |
| GFPGAN v1.4 | `retouch/gfpgan.onnx` | [GFPGAN](https://github.com/TencentARC/GFPGAN) → export ONNX | Apache-2.0 |
| Real-ESRGAN x2 | `retouch/realesrgan_x2.onnx` | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) → export ONNX | BSD-3 |

> Download on a networked machine, verify checksums, then copy the files onto the
> offline workstation. The runtime never reaches the network.

## Locally-trained weights (no download)

These are produced by **your** data — the whole point of the app:

- **`style/convnext_tiny_style.onnx`** — Module 3. Train from your Lightroom
  catalogs, then export:
  ```bash
  # POST /style/train  (catalogs + Smart Preview dirs), or programmatically:
  python -c "from app.training.train import build_samples_from_catalog, train; \
             s=build_samples_from_catalog('/path/Smith.lrcat','/path/Smith Smart Previews.lrdata'); \
             print(train(s))"
  ```
  The ConvNeXt-Tiny backbone starts from torchvision ImageNet weights; export to
  ONNX via `regressor_torch.export_onnx(model, model_zoo.path_for('style_regressor'))`.
  Without torch, `train.py` writes the `style_ridge.npz` fallback used by
  `StylePredictor` automatically.

- **`retouch/flyaway_unet.onnx`** — Module 5. Generate/label data and train:
  ```bash
  python -m app.retouch.synth_flyaways --src clean/ --out train/ --per 8
  python -m app.retouch.label_flyaways --image p.png --strokes s.json --out m.png  # real labels
  # then train (torch) via app.retouch.flyaway_train and export_onnx()
  ```

## Verifying what's loaded

```bash
curl -s http://127.0.0.1:8765/models | python3 -m json.tool
```
Each entry reports `available: true|false` and the exact path checked. Anything
`false` is running on its classical fallback.
