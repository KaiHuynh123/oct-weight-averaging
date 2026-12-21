"""Training loop, prediction and BatchNorm re-estimation."""
from __future__ import annotations

import contextlib
import csv
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel

from . import metrics
from .augment import augment_batch, to_input

BN_SEED = 777  # fixed seed for the BatchNorm re-estimation pass


@dataclass
class FoldData:
    """Training/validation images of one block, already on the device as uint8."""
    x: torch.Tensor          # (n,224,224) uint8
    y: torch.Tensor          # (n,) long
    y_np: np.ndarray
    vx: torch.Tensor
    vy_np: np.ndarray
    idx_train: np.ndarray    # row numbers in kermany.csv
    idx_val: np.ndarray


def make_scaler(enabled):
    """GradScaler across torch versions (2.0.x only has torch.cuda.amp)."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def use_amp(cfg, device):
    return bool(cfg.amp) and torch.device(device).type == "cuda"


def autocast(device, enabled):
    """fp16 autocast on CUDA only (CPU autocast rejects float16 on torch 2.0)."""
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.float16)


def lr_at(step, total_steps, warmup_steps, base_lr):
    """Linear warmup, then cosine decay to 0 (stepped per iteration)."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1 + math.cos(math.pi * min(t, 1.0)))


def balanced_order(y_cpu, n, generator):
    """n draws with replacement, probability proportional to inverse class frequency."""
    counts = torch.bincount(y_cpu).clamp(min=1).float()
    w = (1.0 / counts)[y_cpu]
    return torch.multinomial(w, n, replacement=True, generator=generator)


def _epoch_gens(seed, epoch, device):
    """Explicit generators for sampling order (CPU) and augmentation (device)."""
    base = int(seed) * 100003 + epoch * 2
    gs = torch.Generator().manual_seed(base)
    ga = torch.Generator(device=device).manual_seed(base + 1)
    return gs, ga


@torch.no_grad()
def predict_logits(model, x_u8, indices, device, batch_size, amp=True):
    """float32 logits (n,4) for rows `indices` of x_u8 (ndarray or tensor), no augmentation."""
    device = torch.device(device)
    amp = amp and device.type == "cuda"
    model.eval()
    indices = np.asarray(indices)
    out = []
    for i in range(0, len(indices), batch_size):
        ib = indices[i:i + batch_size]
        if isinstance(x_u8, torch.Tensor):
            xb = x_u8[torch.as_tensor(ib, device=x_u8.device)]
        else:
            xb = torch.from_numpy(np.ascontiguousarray(x_u8[ib]))
        xb = to_input(xb.to(device, non_blocking=True))
        with autocast(device, amp):
            z = model(xb)
        out.append(z.float().cpu())
    return torch.cat(out).numpy().astype(np.float32)


def evaluate(model, data, cfg, device):
    """Validation loss / overall accuracy / macro-F1 plus the logits."""
    z = predict_logits(model, data.vx, np.arange(len(data.vy_np)), device, cfg.eval_batch_size, cfg.amp)
    return score_logits(z, data.vy_np)


def score_logits(z, y):
    p = metrics.softmax(z)
    m = metrics.classification_metrics(y, p)
    return dict(loss=metrics.nll(y, p), oa=m["oa"], macro_f1=m["macro_f1"], logits=z)


def update_bn(model, data, cfg, device):
    """Recompute BatchNorm statistics: cumulative average over one balanced, augmented pass."""
    device = torch.device(device)
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return model
    old = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None                       # None = cumulative moving average
    gs, ga = _epoch_gens(BN_SEED, 0, device)
    n, bs = len(data.y_np), cfg.batch_size
    steps = n // bs
    order = balanced_order(data.y.cpu(), steps * bs, gs).to(device)
    model.train()
    with torch.no_grad(), autocast(device, use_amp(cfg, device)):
        for i in range(steps):
            ib = order[i * bs:(i + 1) * bs]
            model(augment_batch(data.x[ib], cfg, ga))
    for m, mom in zip(bns, old):
        m.momentum = mom
    return model.eval()


def _write_history(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "lr", "train_loss", "val_loss", "val_oa", "val_macro_f1", "seconds"])
        w.writeheader()
        w.writerows(rows)


def train_model(model, data, cfg, seed, device, tag, hist_path, ckpt_path, loss_fn=None, swa=False, log=print):
    """Train and return dict(model, history, seconds). The weights of the LAST epoch are kept.

    loss_fn(logits, y, batch_row_numbers) -> scalar; default is cross-entropy.
    swa=True adds cfg.swa_epochs epochs at constant lr cfg.swa_lr, same optimizer, averaging
    the weights after each of them; BatchNorm is re-estimated at the end.
    """
    device = torch.device(device)
    amp = use_amp(cfg, device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = model.to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = make_scaler(amp)
    if loss_fn is None:
        def loss_fn(logits, y, rows):
            return F.cross_entropy(logits, y)

    bs = cfg.batch_size
    n = len(data.y_np)
    spe = n // bs                                   # steps per epoch, last incomplete batch dropped
    if spe < 1:
        raise ValueError("Tập huấn luyện nhỏ hơn một lô")
    total_main, warm = cfg.epochs * spe, cfg.warmup_epochs * spe
    n_epochs = cfg.epochs + (cfg.swa_epochs if swa else 0)
    y_cpu = data.y.cpu()
    history, start, swa_model = [], 0, None

    if ckpt_path and os.path.exists(ckpt_path):     # resume an interrupted run
        with open(ckpt_path, "rb") as f:
            ck = torch.load(f, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        history, start = ck["history"], ck["epoch"]
        if ck.get("swa") is not None:
            swa_model = AveragedModel(model)
            swa_model.load_state_dict(ck["swa"])
        log(f"[{tag}] tiếp tục từ epoch {start}")

    def lr_for(step):
        return cfg.swa_lr if step >= total_main else lr_at(step, total_main, warm, cfg.lr)

    def set_lr(v):
        for g in opt.param_groups:
            g["lr"] = v

    for epoch in range(start, n_epochs):
        t0 = time.time()
        gs, ga = _epoch_gens(seed, epoch, device)
        torch.manual_seed(int(seed) * 100003 + epoch)   # global RNG: dropout / stochastic depth of EfficientNet
        order = balanced_order(y_cpu, spe * bs, gs).to(device)
        set_lr(lr_for(epoch * spe))
        model.train()
        loss_sum = torch.zeros((), device=device)
        for i in range(spe):
            step = epoch * spe + i
            ib = order[i * bs:(i + 1) * bs]
            xb = augment_batch(data.x[ib], cfg, ga)
            yb = data.y[ib]
            opt.zero_grad(set_to_none=True)
            # 1) forward pass
            with autocast(device, amp):
                logits = model(xb)
            # 2) loss
            loss = loss_fn(logits.float(), yb, ib)
            # 3) backward pass: back-propagation computes d(loss)/d(weights)
            scaler.scale(loss).backward()
            # 4) update: AdamW moves the weights against the gradient
            scaler.step(opt)
            scaler.update()
            # 5) learning-rate step (warmup / cosine, per iteration)
            set_lr(lr_for(step + 1))
            loss_sum += loss.detach()
            if i % 50 == 0 and not torch.isfinite(loss):
                raise RuntimeError(f"[{tag}] loss = NaN/inf ở epoch {epoch + 1}, bước {i}; dừng huấn luyện")
        train_loss = float(loss_sum) / spe
        if not math.isfinite(train_loss):
            raise RuntimeError(f"[{tag}] loss = NaN/inf ở epoch {epoch + 1}; dừng huấn luyện")
        if swa and epoch >= cfg.epochs:             # weight averaging at the end of each SWA epoch
            if swa_model is None:
                swa_model = AveragedModel(model)
            swa_model.update_parameters(model)
        v = evaluate(model, data, cfg, device)      # logged only, never used for selection
        row = dict(epoch=epoch + 1, lr=lr_for((epoch + 1) * spe - 1), train_loss=train_loss, val_loss=v["loss"],
                   val_oa=v["oa"], val_macro_f1=v["macro_f1"], seconds=time.time() - t0)
        history.append(row)
        _write_history(hist_path, history)
        log(f"[{tag}] epoch {epoch + 1}/{n_epochs} lr={row['lr']:.2e} train_loss={train_loss:.4f} "
            f"val_loss={v['loss']:.4f} val_oa={v['oa']:.4f} val_F1={v['macro_f1']:.4f} ({row['seconds']:.0f}s)")
        if ckpt_path:
            tmp = ckpt_path + ".tmp"
            with open(tmp, "wb") as f:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                                epoch=epoch + 1, history=history,
                                swa=swa_model.state_dict() if swa_model is not None else None), f)
            os.replace(tmp, ckpt_path)

    final = model
    if swa:
        final = update_bn(swa_model.module, data, cfg, device)
    if ckpt_path and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return dict(model=final, history=history, seconds=sum(r["seconds"] for r in history))
