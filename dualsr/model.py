"""Dual-image SR network (EDSR/RCAN-style) for x3 Proba-V.

Changes vs. the original DualImageSR:
  * Global residual: the net predicts a correction on top of a bicubic upsample of
    the mean of the two LR frames, so it starts at bicubic quality and only has to
    learn the high-frequency detail. This is the single biggest PSNR win for SR.
  * Shared-weight encoder for both frames (the frames are interchangeable), with
    the cloud mask as a second input channel.
  * Deeper body (16 blocks) with residual scaling (0.1) and channel attention,
    plus a long skip connection around the body.
  * Native x3 PixelShuffle upsampler (Proba-V is 128 -> 384).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, ch, reduction=16):
        super().__init__()
        self.body = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, ch // reduction, 1), nn.ReLU(inplace=True),
            nn.Conv2d(ch // reduction, ch, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.body(x)


class ResBlock(nn.Module):
    def __init__(self, ch, res_scale=0.1, attention=True):
        super().__init__()
        layers = [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(ch, ch, 3, padding=1)]
        if attention:
            layers.append(ChannelAttention(ch))
        self.body = nn.Sequential(*layers)
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


class DualSRNet(nn.Module):
    def __init__(self, in_ch=2, feats=64, n_blocks=16, scale=3, res_scale=0.1, attention=True):
        super().__init__()
        self.scale = scale
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, feats, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(feats, feats, 3, padding=1),
        )
        self.fuse = nn.Conv2d(2 * feats, feats, 1)
        self.body = nn.Sequential(*[ResBlock(feats, res_scale, attention) for _ in range(n_blocks)])
        self.body_tail = nn.Conv2d(feats, feats, 3, padding=1)
        self.up = nn.Sequential(
            nn.Conv2d(feats, feats * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.Conv2d(feats, 1, 3, padding=1),
        )
        # Zero-init the last layer: at step 0 the output is exactly the bicubic
        # baseline, and training only ever has to add detail on top of it.
        nn.init.zeros_(self.up[-1].weight)
        nn.init.zeros_(self.up[-1].bias)

    def forward(self, lr1, lr2):
        # lr*: [B, 2, h, w] = (image, clear-mask)
        base = F.interpolate((lr1[:, :1] + lr2[:, :1]) * 0.5, scale_factor=self.scale,
                             mode="bicubic", align_corners=False)
        f = self.fuse(torch.cat([self.encoder(lr1), self.encoder(lr2)], 1))
        f = f + self.body_tail(self.body(f))
        return base + self.up(f)


def build_model(cfg: dict) -> DualSRNet:
    return DualSRNet(feats=cfg.get("feats", 64), n_blocks=cfg.get("n_blocks", 16),
                     scale=cfg.get("scale", 3), attention=cfg.get("attention", True))
