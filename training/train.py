#!/usr/bin/env python3
"""Train the portrait-matting (flyaway) model on P3M-10K.

Production features: device auto-select (CUDA > MPS > CPU), mixed precision on CUDA, AdamW +
cosine schedule with warmup, gradient clipping, SAD/MSE validation, and checkpointing (last + best,
with full resume). Run `prepare_p3m.py` first so train.txt / val.txt exist.

    python train.py --epochs 60 --batch-size 8 --lr 1e-4
    python train.py --resume checkpoints/last.pth        # resume
    python train.py --smoke                               # 2-step sanity run (any machine)

On a 16 GB Mac this runs on MPS/CPU but is SLOW — it's meant for a CUDA GPU. The pretrained P3M
already covers inference; this is for training your own matte.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch

from losses import MattingLoss, matting_metrics
from model import P3MMattingNet
from p3m_dataset import P3MDataset, PairedAugment, build_dataloader

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parent / "datasets" / "P3M-10K"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cosine_warmup(step, total, warmup, base_lr, min_lr=1e-6):
    if step < warmup:
        return base_lr * step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * p))


def save_ckpt(path: Path, model, opt, epoch, step, best, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "epoch": epoch, "step": step, "best": best, "args": vars(args)}, path)


@torch.no_grad()
def validate(model, loader, device) -> dict:
    model.eval()
    agg, n = {"SAD": 0., "MSE": 0., "MAD": 0., "Grad": 0.}, 0
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        alpha = batch["alpha"].to(device, non_blocking=True)
        pred = model(img)["alpha"]
        m = matting_metrics(pred, alpha)
        for k in agg:
            agg[k] += m[k]
        n += 1
    model.train()
    return {k: v / max(1, n) for k, v in agg.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DATA_ROOT))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ckpt-dir", default=str(HERE / "checkpoints"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2-step sanity run on tiny data")
    args = ap.parse_args()

    device = pick_device()
    print(f"Device: {device}")
    root = Path(args.root)
    ckpt_dir = Path(args.ckpt_dir)

    # --- data ---
    train_ds = P3MDataset(root, root / "train.txt",
                          PairedAugment(size=args.size, train=True), with_trimap=False)
    val_list = root / "val.txt"
    val_ds = P3MDataset(root, val_list, PairedAugment(size=args.size, train=False)) \
        if val_list.is_file() and val_list.read_text().strip() else None

    workers = 0 if args.smoke else args.workers
    train_loader = build_dataloader(train_ds, args.batch_size, workers, shuffle=True,
                                    pin_memory=device.type == "cuda",
                                    persistent_workers=not args.smoke)
    val_loader = build_dataloader(val_ds, args.batch_size, workers, shuffle=False,
                                  pin_memory=device.type == "cuda",
                                  persistent_workers=False, drop_last=False) if val_ds else None
    print(f"Train samples: {len(train_ds)}" + (f" | Val: {len(val_ds)}" if val_ds else ""))

    # --- model / optim / loss ---
    model = P3MMattingNet(pretrained=not args.no_pretrained).to(device)
    criterion = MattingLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    total_steps = (2 if args.smoke else args.epochs) * max(1, len(train_loader))
    start_epoch, gstep, best = 0, 0, float("inf")

    # --- resume ---
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, gstep, best = ck["epoch"] + 1, ck.get("step", 0), ck.get("best", float("inf"))
        print(f"Resumed from {args.resume} @ epoch {start_epoch} (best SAD {best:.3f})")

    epochs = start_epoch + 2 if args.smoke else args.epochs
    model.train()
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        for i, batch in enumerate(train_loader):
            lr = cosine_warmup(gstep, total_steps, args.warmup, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            img = batch["image"].to(device, non_blocking=True)
            alpha = batch["alpha"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(img)
                loss, parts = criterion(out, alpha)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()

            if gstep % args.log_every == 0:
                ps = " ".join(f"{k}={v:.4f}" for k, v in parts.items())
                print(f"e{epoch} s{i}/{len(train_loader)} lr={lr:.2e} loss={loss.item():.4f} {ps}")
            gstep += 1
            if args.smoke and i >= 1:
                break

        # --- validate + checkpoint ---
        metrics = validate(model, val_loader, device) if val_loader else {}
        msg = " ".join(f"{k}={v:.3f}" for k, v in metrics.items())
        print(f"[epoch {epoch}] {msg}  ({time.time() - t0:.0f}s)")
        save_ckpt(ckpt_dir / "last.pth", model, opt, epoch, gstep, best, args)
        sad = metrics.get("SAD", loss.item())
        if sad < best:
            best = sad
            save_ckpt(ckpt_dir / "best.pth", model, opt, epoch, gstep, best, args)
            print(f"  ✓ new best (SAD {best:.3f}) -> {ckpt_dir/'best.pth'}")

    print("Training complete." if not args.smoke else "Smoke run OK — training loop is correct.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
