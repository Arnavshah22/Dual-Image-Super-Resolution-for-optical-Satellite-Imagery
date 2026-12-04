"""Evaluation, EMA and checkpoint helpers shared by train / evaluate / predict."""
import copy

import torch
import torch.nn.functional as F

from .metrics import cpsnr, has_clear_pixels, psnr, ssim
from .model import build_model


class EMA:
    """Exponential moving average of the weights; evaluated instead of the raw model."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.steps = 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        # warm-up: early on the average follows the model closely
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for e, m in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


def bicubic_baseline(lr1, lr2, scale=3):
    return F.interpolate((lr1[:, :1] + lr2[:, :1]) * 0.5, scale_factor=scale,
                         mode="bicubic", align_corners=False).clamp(0, 1)


@torch.no_grad()
def evaluate(model, loader, device, amp=True, with_baseline=False, scale=3):
    model.eval()
    sums = {"psnr": 0.0, "ssim": 0.0, "cpsnr": 0.0}
    base = {"psnr": 0.0, "ssim": 0.0, "cpsnr": 0.0}
    n = 0
    for batch in loader:
        lr1, lr2 = batch["lr1"].to(device), batch["lr2"].to(device)
        hr, mask = batch["hr"].to(device), batch["mask"].to(device)
        ok = has_clear_pixels(mask)  # fully cloudy HR images would score ~120 dB: skip them
        if not ok.any():
            continue
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            sr = model(lr1, lr2)
        sr = sr.float().clamp(0, 1)
        sums["psnr"] += psnr(sr, hr, mask)[ok].sum().item()
        sums["ssim"] += ssim(sr, hr, mask)[ok].sum().item()
        sums["cpsnr"] += cpsnr(sr, hr, mask)[ok].sum().item()
        if with_baseline:
            b = bicubic_baseline(lr1, lr2, scale)
            base["psnr"] += psnr(b, hr, mask)[ok].sum().item()
            base["ssim"] += ssim(b, hr, mask)[ok].sum().item()
            base["cpsnr"] += cpsnr(b, hr, mask)[ok].sum().item()
        n += int(ok.sum())
    out = {k: v / max(n, 1) for k, v in sums.items()}
    if with_baseline:
        out.update({f"bicubic_{k}": v / max(n, 1) for k, v in base.items()})
    return out


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["ema"] if ckpt.get("ema") is not None else ckpt["model"])
    model.eval()
    return model, ckpt
