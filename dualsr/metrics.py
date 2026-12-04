"""Masked loss and metrics: PSNR, SSIM, and the Proba-V challenge cPSNR."""
import math

import torch
import torch.nn.functional as F


def _gauss_window(size=11, sigma=1.5, device=None, dtype=torch.float32):
    x = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_map(x, y, data_range=1.0, size=11, sigma=1.5):
    """Per-pixel SSIM map, same spatial size as the input (reflect padding)."""
    w = _gauss_window(size, sigma, x.device, x.dtype)
    pad = size // 2
    def blur(t):
        return F.conv2d(F.pad(t, [pad] * 4, mode="reflect"), w)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = blur(x), blur(y)
    sxx = blur(x * x) - mx * mx
    syy = blur(y * y) - my * my
    sxy = blur(x * y) - mx * my
    return ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))


def masked_mean(t, mask):
    return (t * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp_min(1.0)


class SRLoss(torch.nn.Module):
    """Masked L1 + ssim_weight * (1 - masked SSIM). Unclear HR pixels are ignored."""

    def __init__(self, ssim_weight=0.1):
        super().__init__()
        self.ssim_weight = ssim_weight

    def forward(self, sr, hr, mask):
        loss = masked_mean((sr - hr).abs(), mask).mean()
        if self.ssim_weight > 0:
            loss = loss + self.ssim_weight * (1 - masked_mean(ssim_map(sr.float(), hr.float()), mask).mean())
        return loss


@torch.no_grad()
def psnr(sr, hr, mask):
    mse = masked_mean((sr - hr) ** 2, mask).clamp_min(1e-12)
    return -10 * torch.log10(mse)  # data range 1.0, per image


@torch.no_grad()
def ssim(sr, hr, mask):
    return masked_mean(ssim_map(sr, hr), mask)


@torch.no_grad()
def cpsnr(sr, hr, mask, border=3):
    """Proba-V challenge metric: crop a 3px border, try every shift up to 3px in
    each direction, correct the mean brightness bias on clear pixels, keep the
    best (lowest) MSE. Returns per-image cPSNR in dB (data range 1.0)."""
    H, W = hr.shape[-2:]
    hr_c = hr[..., border:H - border, border:W - border]
    m_c = mask[..., border:H - border, border:W - border]
    n = m_c.sum(dim=(1, 2, 3)).clamp_min(1.0)
    best = torch.full((sr.shape[0],), float("inf"), device=sr.device)
    for u in range(2 * border + 1):
        for v in range(2 * border + 1):
            sr_c = sr[..., u:u + H - 2 * border, v:v + W - 2 * border]
            diff = (hr_c - sr_c) * m_c
            b = diff.sum(dim=(1, 2, 3)) / n
            cmse = (((hr_c - sr_c - b[:, None, None, None]) * m_c) ** 2).sum(dim=(1, 2, 3)) / n
            best = torch.minimum(best, cmse)
    return -10 * torch.log10(best.clamp_min(1e-12))


def summarize(values):
    return sum(values) / max(1, len(values)) if values else math.nan
