"""AMP trainer with checkpoint + resume (Phase 4).

Trains the EditRegressor on standardised targets with the composite loss, early-stops on
held-out MAE (raw slider units), and writes best/last checkpoints, a CSV log, TensorBoard (if
installed), and a learning-curve PNG. Runs on CPU / CUDA / MPS; mixed precision on CUDA.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..config import TrainConfig
from .losses import CombinedLoss
from .metrics import compute_metrics


def _tb(log_dir):
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(log_dir=str(Path(log_dir) / "tb"))
    except Exception:                                    # noqa: BLE001
        return None


def fit_editor(model, train_samples: List, val_samples: List,
               log_dir: Optional[Path] = None, resume: Optional[Path] = None
               ) -> Dict[str, list]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from app.wb.v4.model import resolve_device

    cfg: TrainConfig = model.cfg.train
    dev = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)

    model.fit_scalers(train_samples)
    v_tr, t_tr, p_tr, y_tr, _ = model.prepared(train_samples)
    has_val = bool(val_samples)
    if has_val:
        v_va, t_va, p_va, _, yraw_va = model.prepared(val_samples)

    net = model.build().net.to(dev) if model.net is None else model.net.to(dev)
    loss_fn = CombinedLoss(model.target_names, cfg.w_smoothl1, cfg.w_huber,
                           cfg.w_histogram, cfg.w_perceptual, cfg.huber_delta).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = bool(cfg.amp and dev == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Tensors. Visual may be absent (no backbone) -> a zero-width placeholder.
    def _t(a, dtype=torch.float32):
        return torch.from_numpy(np.ascontiguousarray(a)).to(dtype)
    vis_tr = _t(v_tr) if v_tr is not None else torch.zeros(len(train_samples), 0)
    ds = TensorDataset(vis_tr, _t(t_tr), _t(p_tr, torch.long), _t(y_tr))
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)

    history: Dict[str, list] = {"epoch": [], "train_loss": [], "val_mae": [], "val_r2": [],
                                "val_slider_acc": []}
    best_mae, best_state, bad, start = float("inf"), None, 0, 0
    if resume and Path(resume).is_file():
        ck = torch.load(Path(resume), map_location=dev, weights_only=False)
        net.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"])
        start = int(ck.get("epoch", 0)); best_mae = float(ck.get("best_mae", best_mae))
        history = ck.get("history", history)

    log_dir = Path(log_dir) if log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
    tb = _tb(log_dir) if log_dir else None
    csv_path = (log_dir / "train_log.csv") if log_dir else None
    if csv_path and not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_mae", "val_r2", "val_slider_acc", "secs"])

    for epoch in range(start, cfg.max_epochs):
        t0 = time.time()
        net.train()
        run = 0.0
        for vb, tb_, pb, yb in dl:
            vb = vb.to(dev) if vb.shape[1] > 0 else None
            tb_, pb, yb = tb_.to(dev), pb.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = net(vb, tb_, photog_id=pb)
                loss, _ = loss_fn(pred, yb)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            run += float(loss.item()) * tb_.shape[0]
        train_loss = run / max(1, len(ds))

        val_mae = val_r2 = val_acc = float("nan")
        if has_val:
            pred_raw = model.predict_arrays(v_va, model.tab_scaler.inverse_transform(t_va), p_va)
            m = compute_metrics(pred_raw, yraw_va, model.target_names)
            val_mae, val_r2, val_acc = m.mae, m.r2, m.slider_accuracy

        history["epoch"].append(epoch); history["train_loss"].append(train_loss)
        history["val_mae"].append(val_mae); history["val_r2"].append(val_r2)
        history["val_slider_acc"].append(val_acc)
        if tb:
            tb.add_scalar("loss/train", train_loss, epoch)
            if has_val:
                tb.add_scalar("val/mae", val_mae, epoch); tb.add_scalar("val/r2", val_r2, epoch)
        if csv_path:
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, f"{train_loss:.5f}", f"{val_mae:.4f}",
                                        f"{val_r2:.4f}", f"{val_acc:.4f}", f"{time.time()-t0:.1f}"])

        improved = has_val and val_mae < best_mae - 1e-6
        if improved or not has_val:
            best_mae = val_mae if has_val else best_mae
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            bad = 0
            if log_dir:
                torch.save({"state_dict": best_state, "opt": opt.state_dict(),
                            "epoch": epoch + 1, "best_mae": best_mae, "history": history},
                           log_dir / "best.pt")
        else:
            bad += 1
        if log_dir:
            torch.save({"state_dict": net.state_dict(), "opt": opt.state_dict(),
                        "epoch": epoch + 1, "best_mae": best_mae, "history": history},
                       log_dir / "last.pt")
        if has_val and bad >= cfg.patience:
            break

    if best_state is not None:
        net.load_state_dict(best_state)
    model.net = net
    if tb:
        tb.close()
    if log_dir:
        _curves(history, log_dir / "learning_curves.png")
    return history


def _curves(history, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:                                    # noqa: BLE001
        return
    ep = history["epoch"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, history["train_loss"]); ax[0].set_title("train loss"); ax[0].set_xlabel("epoch")
    if any(np.isfinite(history["val_mae"])):
        ax[1].plot(ep, history["val_mae"], label="val MAE")
        ax[1].plot(ep, history["val_slider_acc"], label="slider acc")
        ax[1].legend()
    ax[1].set_title("validation"); ax[1].set_xlabel("epoch")
    fig.tight_layout(); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)
