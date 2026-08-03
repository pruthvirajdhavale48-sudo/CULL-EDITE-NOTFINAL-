# Flyaway / portrait-matting training

Train a custom P3M-style matting model, then drop it straight into the app's **Flyaways** slider.
The app already ships a *pretrained* P3M for flyaway removal — train only if you need it more
reliable on your own images. **Training needs a CUDA GPU**; a Mac can prep/verify data and
smoke-test but not train at 1024² in reasonable time.

## 0. Install
```bash
pip install torch torchvision numpy pillow opencv-python scikit-image gdown
```

## 1. Get the dataset (official, license-gated)
```bash
python prepare_p3m.py --guide            # opens the license agreement + official download page
# read & ACCEPT the P3M-10k Dataset Release Agreement, then:
python prepare_p3m.py --download --i-agree   # official Google Drive only (no mirrors)
```
Or place the extracted dataset yourself at `../datasets/P3M-10K/`.

## 2. Verify & index (creates train/val/test .txt, stats, cache)
```bash
python prepare_p3m.py
# reports: total / train / val / test / missing-alpha / corrupted, and loads a first batch
```
Prove the whole pipeline without the dataset:
```bash
python prepare_p3m.py --selftest
```

## 3. Train (GPU)
```bash
python train.py --epochs 60 --batch-size 8 --lr 1e-4       # checkpoints/ -> last.pth, best.pth
python train.py --resume checkpoints/last.pth              # resume anytime
python train.py --smoke                                    # 2-step sanity on any machine
```
Metrics per epoch: SAD / MSE / MAD / Grad. Best-by-SAD is saved to `checkpoints/best.pth`.

## 4. Ship it to the app (auto-hookup, zero code change)
```bash
python export_model.py --ckpt checkpoints/best.pth
# -> ../models/retouch/p3m/p3m_trained_ts.pt  (TorchScript)
```
Restart the backend. The app's `P3MMatte` prefers `p3m_trained_ts.pt` over the stock pretrained
model, so the **Flyaways** slider immediately uses YOUR model (running on MPS/CUDA).

## Files
| File | Role |
|---|---|
| `prepare_p3m.py` | official download guide, verify, split files, stats, cache |
| `p3m_dataset.py` | `P3MDataset` + `PairedAugment` (geometry paired; colour/normalize image-only) + loader |
| `model.py` | `P3MMattingNet` (ResNet-34 U-Net, semantic + alpha heads) |
| `losses.py` | alpha L1 + Laplacian-pyramid + gradient + semantic; SAD/MSE/MAD/Grad metrics |
| `train.py` | AMP, cosine warmup, grad-clip, validation, checkpoint + resume |
| `export_model.py` | scripts `best.pth` → TorchScript the app auto-loads |

## Notes
- `P3MMattingNet` is a clean ResNet-34 U-Net, **not** the exact ViTAE P3M-Net — reliable and simple
  to train. Swap in a heavier backbone in `model.py` if you want.
- Composition loss is omitted: P3M-10K ships image + alpha only (no separate foreground layer).
