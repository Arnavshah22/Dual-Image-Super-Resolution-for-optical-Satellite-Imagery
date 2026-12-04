"""Evaluate a checkpoint on the validation split against the bicubic baseline.

    python evaluate.py --cache /content/probav_cache --ckpt runs/run1/best.pt
"""
import argparse

import torch
from torch.utils.data import DataLoader

from dualsr.data import ProbaVPairs
from dualsr.engine import evaluate, load_checkpoint

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(a.ckpt, device)
    ds = ProbaVPairs(a.cache, a.split, train=False, norm=ck["config"].get("norm"))
    m = evaluate(model, DataLoader(ds, batch_size=4), device, with_baseline=True)
    print(f"{'':8s}{'PSNR':>8s}{'SSIM':>9s}{'cPSNR':>8s}")
    print(f"{'bicubic':8s}{m['bicubic_psnr']:8.2f}{m['bicubic_ssim']:9.4f}{m['bicubic_cpsnr']:8.2f}")
    print(f"{'model':8s}{m['psnr']:8.2f}{m['ssim']:9.4f}{m['cpsnr']:8.2f}")
