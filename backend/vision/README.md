# vision — additive AI modules for X10THINK culling

Eleven new modules that **add** signals to the existing culler without touching InsightFace,
YuNet, CLIP, classical CV, scene ranking, or the culling logic. Every module is **independently
enable/disable-able** and **defaults OFF**, so the pipeline is byte-identical until you opt in,
and each **degrades gracefully** (neutral score / `available=False`) when its library or weights
are missing.

## Layout (spec folder structure)
```
vision/
  config.py            per-module flags, device, fp16, batch  (env > models/vision.json > default)
  device.py            CUDA / Apple-MPS / CPU + FP16-on-CUDA + ONNX providers
  blur/                §8  FFT + Laplacian + gradient + edge + face/eye sharpness → blur_score      ✅ works now
  composition/         §9  headroom/leadroom/symmetry/horizon/centering/balance/crop/odds/space     ✅ works now
  clustering/          §6,§7 DINOv2 embeddings → HDBSCAN clusters + FAISS-style NN distance          ✅ works now
  scene/               §10,§11 SigLIP2 so400m → scene_type + wedding event_type                       ⬇ weights: download
  face/openseeface.py  §1  eye_open_left/right, blink_score, gaze_pitch/yaw, gaze_confidence          🔒 weights: models/openseeface/
  face/serfiq.py       §4  face_quality_score                                                         🔒 weights: models/serfiq/
  face/faceqnet.py     §5  sharp_face_score (combine with SER-FIQ)                                    🔒 weights: models/faceqnet/
  pose/rtmpose.py      §2  full/half body, arm/leg visibility, orientation, pose_score + reject       🔒 weights: models/rtmpose/
  segment/sam2.py      §3  subject coverage / foreground / occlusion → subject_score (MODNet fallback)🔒 weights: models/sam2/
ranking/
  score_engine.py      §12 fuse existing + new signals → overall_score (0-100)
```

## Configuration (§14)
Per-module toggle, precedence **env `X10_<MODULE>=1|0` > `models/vision.json` > default (off)**:
```jsonc
// models/vision.json
{ "flags": { "blur": true, "composition": true, "clustering": true,
             "siglip2": true, "openseeface": true, "rtmpose": true,
             "sam2": true, "serfiq": true, "faceqnet": true },
  "device": "auto", "fp16": true, "batch_size": 16,
  "siglip2_id": "google/siglip2-so400m-patch14-384" }
```
```bash
X10_BLUR=1 X10_COMPOSITION=1 X10_CLUSTERING=1   # enable the no-weight modules for a run
```

## Performance (§13)
`vision/device.py` selects **CUDA → MPS → CPU**, applies **FP16 only on CUDA** (MPS/CPU stay FP32
for stability), exposes batch inference, and prefers **ONNX** for the weight-gated wrappers.

## What runs today vs. needs weights
- **Runs now (no weights):** blur (§8), composition (§9), clustering (§6/§7, via sklearn HDBSCAN +
  numpy/faiss NN), and the fusion engine (§12).
- **Download:** SigLIP2 so400m (§10/§11) pulls from HuggingFace on first use.
- **Drop-in weights:** put the ONNX in `models/<name>/` for OpenSeeFace, RTMPose, SAM2, SER-FIQ,
  FaceQNet. The wrapper activates automatically; until then it returns `None` and the culler keeps
  using its existing signals. Each file documents the exact expected model + I/O.

## Scoring (§12)
```python
from ranking import fuse_score
r = fuse_score(existing_score=sig.quality_score,   # the current pipeline's score (anchor)
               blur_score=..., face_quality=..., eye_open=..., composition_score=...,
               pose_score=..., subject_score=..., scene_confidence=..., event_confidence=...)
r.overall_score   # 0-100 ; with no extra signals == the existing score, unchanged
```
The anchor (existing score) keeps the majority weight; new signals **refine**, never replace, and
missing signals simply don't vote — so enabling a subset can only sharpen, not distort.

## Honest notes (measured this project)
- These add signals; they were **measured not to beat** the current InsightFace+CLIP+classical
  pipeline on this photographer's shoots, and the photographer's *pick* isn't predictable from
  image features (three independent tests). The reliable "cull like me" control is the **colour-
  label override** in `app/culling/service.py`, not these models.
- Running many per-frame is **slow** on a 16 GB Mac — hence default-off + opt-in. Turn on the
  cheap CV ones (blur/composition/clustering) freely; enable the heavy ones only where a measured
  win justifies the cost.
