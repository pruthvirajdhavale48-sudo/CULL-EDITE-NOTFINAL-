# V4 white-balance learning system

A production-grade, **opt-in** pipeline that predicts Lightroom **Temperature** and **Tint**
from RAW-derived image features + camera metadata, using a PyTorch MLP (with the legacy
Ridge kept selectable for A/B). It lives **alongside** the shipping V2 resolver and never
modifies it — V4 graduates into production only when it beats the V2 benchmark on a held-out
shoot (the project's standing law).

> Context: appending a DINOv2 semantic embedding to the WB vector was measured and **failed**
> (444 K → 853 K held-out temp error). V4 is the opposite bet: not a bigger semantic
> backbone, but *physical* features (illuminant estimators, neutral detection, skin colour,
> camera identity) fed to a small non-linear model. Whether that bet pays is an empirical
> question `tools/measure_wb_v4.py` answers — it is not assumed.

## Layout
| File | Role |
|---|---|
| `config.py` | `FeatureGroups` (toggle each family), `FeatureConfig`, `TrainConfig` — a run is fully described by these two dataclasses, serialised next to every checkpoint. |
| `feature_extractor.py` | Modular extractor (Task 2). Groups: **metadata**, **histograms**, **illuminant**, **faces**, **neutral**, **scene brightness**. Each returns `(values, names)`; disabling a group removes its columns. |
| `dataset.py` | Decodes Smart Previews (reusing the shipping decode + as-shot anchor) → `V4Sample`s. Leakage-safe split **by shoot cluster**. |
| `model.py` | `WBMLPModel` (exact spec MLP) + `WBRidgeModel`, one `WBModel` interface. Input **and** target standardisation live in the wrapper. |
| `trainer.py` | AdamW + Huber, early stopping (patience 15) on held-out temp error, AMP on CUDA, checkpoint/resume, CSV + TensorBoard, learning-curve PNG. |
| `metrics.py` | median / mean / P90 / P95 temp & tint + within-K buckets (±50…±800 K) + plots. |
| `importance.py` | permutation importance (model-agnostic), integrated gradients (MLP), SHAP (optional). |
| `cli.py` | `train` / `eval` / `importance` with `--model {mlp,ridge}` and `--no-<group>` ablations. |
| `tests/test_wbv4.py` | 15 unit tests, no catalog needed. |

## The MLP (spec)
```
Linear(F,512) → ReLU → Dropout(0.2)
Linear(512,256) → ReLU → Dropout(0.2)
Linear(256,128) → ReLU
Linear(128,2)                      # temperature, tint
```
Loss **HuberLoss**, optimiser **AdamW(lr=1e-3, wd=1e-4)**, early stopping **15** epochs.
Targets are standardised during training (temp is O(500 K), tint O(10); without this the
Huber loss is ~50× dominated by temperature and tint never learns) and de-standardised at
`predict` time, so callers always see real Kelvin / tint.

## Usage
```bash
# Train the MLP on two catalogs, hold out a third; writes checkpoint + metrics + plots + importance:
python -m app.wb.v4.cli train \
    --catalogs A.lrcat B.lrcat --test-catalogs C.lrcat --model mlp --out data/wb_v4/run1

# Same data, legacy linear baseline:
python -m app.wb.v4.cli train --catalogs A.lrcat B.lrcat --model ridge --out data/wb_v4/ridge

# Score / explain a checkpoint:
python -m app.wb.v4.cli eval       --model-path data/wb_v4/run1/model.pt --test-catalogs C.lrcat
python -m app.wb.v4.cli importance --model-path data/wb_v4/run1/model.pt --test-catalogs C.lrcat

# Feature-group ablation (Task 6): drop a family and re-measure
python -m app.wb.v4.cli train --catalogs A.lrcat B.lrcat --model mlp --no-faces --no-neutral
```

## Measurement (project law)
```bash
python tools/measure_wb_v4.py [n_train] [n_held]
```
Trains **both** Ridge and MLP on the identical held-out split (kishor 1+2 → kishor 3) and
prints median/within-K for each, the delta, and a verdict against **both** V4-Ridge (does the
MLP help?) and the standing **V2 baseline of 444 K / 3.56** (do the expanded features help?).
Nothing ships unless it clears the baseline; a losing configuration is reported honestly and
left off — exactly as the DINOv2 experiment was.

## Backwards compatibility (Task 7)
V4 is additive. The V2 `FeatureSchema` / `HeteroscedasticRidge` / resolver are untouched and
remain the production path. `--model ridge` reproduces the linear model on the V4 features for
a controlled comparison. Future modules (IA-3DLUT creative grade, exposure/HSL heads) attach
as new `TARGETS` or new feature groups without changing this contract.
```
