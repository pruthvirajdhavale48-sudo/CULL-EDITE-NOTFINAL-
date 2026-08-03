"""Training loop for the V4 MLP (Task 3).

Everything the spec asks for, and only what runs everywhere this project runs:
  - AdamW(lr=1e-3, weight_decay=1e-4) + HuberLoss on standardised targets;
  - early stopping (patience 15) on held-out temperature error;
  - checkpointing (best + last) and RESUME from a checkpoint;
  - mixed precision on CUDA (a no-op on MPS/CPU, where autocast would only slow things);
  - CSV logging always; TensorBoard when it is installed (falls back to CSV-only);
  - a learning-curve PNG at the end.

The loop is model-agnostic about architecture: it trains whatever `WBMLPModel.net` is, which
is the exact spec MLP by default but honours any `TrainConfig.hidden`.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .metrics import plot_learning_curves
from .model import Scaler, resolve_device


def _tb_writer(log_dir: Optional[Path]):
    """SummaryWriter, or None if TensorBoard is not installed — CSV still captures everything."""
    if log_dir is None:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(log_dir=str(Path(log_dir) / "tb"))
    except Exception:                                    # noqa: BLE001
        return None


def _median_mae(pred: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    return (float(np.median(np.abs(pred[:, 0] - true[:, 0]))),
            float(np.median(np.abs(pred[:, 1] - true[:, 1]))))


def fit_mlp(model, X_tr: np.ndarray, Y_tr: np.ndarray,
            X_val: Optional[np.ndarray] = None, Y_val: Optional[np.ndarray] = None,
            log_dir: Optional[Path] = None, resume: Optional[Path] = None) -> Dict[str, List[float]]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    cfg = model.train_cfg
    dev = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)

    # Standardise inputs AND targets on the training set only.
    model.scaler.fit(X_tr)
    model.y_scaler.fit(Y_tr)
    Xs = model.scaler.transform(X_tr)
    Ys = model.y_scaler.transform(Y_tr)

    has_val = X_val is not None and len(X_val) > 0
    if has_val:
        Xs_val = torch.from_numpy(np.ascontiguousarray(model.scaler.transform(X_val), np.float32)).to(dev)
        Y_val_np = np.asarray(Y_val, np.float32)

    ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(Xs, np.float32)),
                       torch.from_numpy(np.ascontiguousarray(Ys, np.float32)))
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                    num_workers=cfg.num_workers, drop_last=False)

    net = model.net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.HuberLoss(delta=cfg.huber_delta)
    use_amp = bool(cfg.amp and dev == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: Dict[str, List[float]] = {"epoch": [], "train_loss": [], "val_loss": [],
                                       "val_temp_mae": [], "val_tint_mae": []}
    best_temp = float("inf")
    best_state = None
    start_epoch, bad = 0, 0

    # RESUME — restore weights, optimiser, epoch counter and best-so-far.
    if resume is not None and Path(resume).is_file():
        ck = torch.load(Path(resume), map_location=dev, weights_only=False)
        net.load_state_dict(ck["state_dict"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_epoch = int(ck.get("epoch", 0))
        best_temp = float(ck.get("best_temp", best_temp))
        history = ck.get("history", history)

    log_dir = Path(log_dir) if log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
    tb = _tb_writer(log_dir)
    csv_path = (log_dir / "train_log.csv") if log_dir else None
    if csv_path and not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_temp_mae", "val_tint_mae", "secs"])

    for epoch in range(start_epoch, cfg.max_epochs):
        t0 = time.time()
        net.train()
        run = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = net(xb)
                loss = loss_fn(pred, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += float(loss.item()) * xb.shape[0]
        train_loss = run / max(1, len(ds))

        val_loss = float("nan"); v_temp = float("nan"); v_tint = float("nan")
        if has_val:
            net.eval()
            with torch.no_grad():
                out_s = net(Xs_val).cpu().numpy()
            pred = model.y_scaler.inverse_transform(out_s)          # real K / tint
            v_temp, v_tint = _median_mae(pred, Y_val_np)
            val_loss = float(np.mean(np.abs(out_s - model.y_scaler.transform(Y_val_np))))

        secs = time.time() - t0
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_temp_mae"].append(v_temp)
        history["val_tint_mae"].append(v_tint)
        if tb:
            tb.add_scalar("loss/train", train_loss, epoch)
            if has_val:
                tb.add_scalar("loss/val", val_loss, epoch)
                tb.add_scalar("mae/temp_K", v_temp, epoch)
                tb.add_scalar("mae/tint", v_tint, epoch)
        if csv_path:
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                                        f"{v_temp:.3f}", f"{v_tint:.4f}", f"{secs:.1f}"])

        # Early stopping on held-out TEMPERATURE error (the WB-critical axis). With no val
        # set we simply run the full schedule.
        improved = has_val and v_temp < best_temp - 1e-6
        if improved or not has_val:
            best_temp = v_temp if has_val else best_temp
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            bad = 0
            if log_dir:
                torch.save({"state_dict": best_state, "opt": opt.state_dict(),
                            "epoch": epoch + 1, "best_temp": best_temp, "history": history},
                           log_dir / "best.pt")
        else:
            bad += 1
        if log_dir:
            torch.save({"state_dict": net.state_dict(), "opt": opt.state_dict(),
                        "epoch": epoch + 1, "best_temp": best_temp, "history": history},
                       log_dir / "last.pt")
        if has_val and bad >= cfg.patience:
            break

    # Restore the best weights so the returned model is the one early stopping chose.
    if best_state is not None:
        net.load_state_dict(best_state)
    model.net = net
    if tb:
        tb.close()
    if log_dir:
        plot_learning_curves(history, log_dir / "learning_curves.png")
    return history
