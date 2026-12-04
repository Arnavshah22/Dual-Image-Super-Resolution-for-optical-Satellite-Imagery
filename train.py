"""Train the dual-image SR model on the prepared Proba-V cache.

    python train.py --cache /content/probav_cache --out /content/drive/MyDrive/dualsr_runs/run1 --epochs 150

Saves to --out:
  best.pt     EMA weights with the best validation cPSNR (use this for inference)
  last.pt     full training state, for --resume
  log.csv     per-epoch train loss + validation PSNR / SSIM / cPSNR
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dualsr.data import DEFAULT_NORM, ProbaVPairs
from dualsr.engine import EMA, evaluate
from dualsr.metrics import SRLoss
from dualsr.model import build_model


def seed_worker(worker_id):
    np.random.seed((torch.initial_seed() + worker_id) % 2 ** 32)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=48, help="LR patch size (HR patch = 3x)")
    ap.add_argument("--repeat", type=int, default=4, help="random patches per scene per epoch")
    ap.add_argument("--pair-pool", type=int, default=4, help="train pairs drawn from the N clearest frames")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-epochs", type=float, default=3)
    ap.add_argument("--ssim-weight", type=float, default=0.1)
    ap.add_argument("--shift-border", type=int, default=3,
                    help="loss forgives HR/LR shifts up to N px and brightness offsets, like cPSNR (0 = plain loss)")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--feats", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=16)
    ap.add_argument("--no-attention", action="store_true")
    ap.add_argument("--norm", type=float, default=DEFAULT_NORM)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (PyTorch 2.x)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop each epoch after N steps")
    return ap.parse_args()


def main():
    a = get_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not a.no_amp and device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    cfg = {"feats": a.feats, "n_blocks": a.n_blocks, "scale": 3,
           "attention": not a.no_attention, "norm": a.norm}

    train_ds = ProbaVPairs(a.cache, "train", train=True, patch=a.patch,
                           pair_pool=a.pair_pool, repeat=a.repeat, norm=a.norm)
    val_ds = ProbaVPairs(a.cache, "val", train=False, norm=a.norm)
    loader_kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda",
                     persistent_workers=a.workers > 0)
    train_dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True, drop_last=True,
                          worker_init_fn=seed_worker,
                          **loader_kw)
    val_dl = DataLoader(val_ds, batch_size=4, shuffle=False, **loader_kw)

    model = build_model(cfg).to(device)
    print(f"device={device} amp={use_amp} params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M "
          f"train_scenes={len(train_ds.names)} val_scenes={len(val_ds)} steps/epoch={len(train_dl)}")
    ema = EMA(model, a.ema_decay)
    fwd = torch.compile(model) if a.compile else model

    crit = SRLoss(a.ssim_weight, a.shift_border)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.99))
    steps_per_epoch = a.max_steps or len(train_dl)
    total = a.epochs * steps_per_epoch
    warm = max(1, int(a.warmup_epochs * steps_per_epoch))
    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return (a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * t))) / a.lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best = 1, -float("inf")
    last_path, best_path = os.path.join(a.out, "last.pt"), os.path.join(a.out, "best.pt")
    if a.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); ema.model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        ema.steps = ck.get("ema_steps", 10 ** 6)
        print(f"resumed from epoch {ck['epoch']} (best cPSNR {best:.3f})")

    log_path = os.path.join(a.out, "log.csv")
    new_log = not (a.resume and os.path.exists(log_path))
    logf = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["epoch", "train_loss", "lr", "val_psnr", "val_ssim", "val_cpsnr", "sec"])

    if start_epoch == 1:
        base = evaluate(ema.model, val_dl, device, use_amp, with_baseline=True)
        print(f"[baseline] bicubic  PSNR {base['bicubic_psnr']:.2f} | SSIM {base['bicubic_ssim']:.4f} "
              f"| cPSNR {base['bicubic_cpsnr']:.2f}   (the model must beat this)")

    for epoch in range(start_epoch, a.epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for step, b in enumerate(train_dl):
            if a.max_steps and step >= a.max_steps:
                break
            lr1 = b["lr1"].to(device, non_blocking=True)
            lr2 = b["lr2"].to(device, non_blocking=True)
            hr = b["hr"].to(device, non_blocking=True)
            mask = b["mask"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                sr = fwd(lr1, lr2)
            loss = crit(sr.float(), hr, mask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            ema.update(model)
            run += loss.item(); n += 1
        train_loss = run / max(n, 1)

        row = [epoch, f"{train_loss:.5f}", f"{sched.get_last_lr()[0]:.2e}", "", "", ""]
        msg = f"[Epoch {epoch:3d}] loss {train_loss:.4f} | lr {sched.get_last_lr()[0]:.2e}"
        if epoch % a.eval_every == 0 or epoch == a.epochs or epoch == 1:
            m = evaluate(ema.model, val_dl, device, use_amp)
            row[3:6] = [f"{m['psnr']:.3f}", f"{m['ssim']:.4f}", f"{m['cpsnr']:.3f}"]
            msg += f" | val PSNR {m['psnr']:.2f} | SSIM {m['ssim']:.4f} | cPSNR {m['cpsnr']:.2f}"
            if m["cpsnr"] > best:
                best = m["cpsnr"]
                torch.save({"model": model.state_dict(), "ema": ema.model.state_dict(), "config": cfg,
                            "epoch": epoch, "metrics": m}, best_path)
                msg += "  * best"
        sec = time.time() - t0
        row.append(f"{sec:.1f}")
        log.writerow(row); logf.flush()
        print(msg + f" | {sec:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "config": cfg,
                    "epoch": epoch, "best": best, "ema_steps": ema.steps}, last_path)
    logf.close()
    print(f"done. best val cPSNR {best:.3f} -> {best_path}")


if __name__ == "__main__":
    main()
