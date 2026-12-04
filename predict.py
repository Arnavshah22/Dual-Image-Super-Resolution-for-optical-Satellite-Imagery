"""Super-resolve a split (default: the HR-less Proba-V test set) to 16-bit PNGs.

    python predict.py --cache /content/probav_cache --ckpt runs/run1/best.pt --out sr_test

Outputs <imgset>.png, 384x384, uint16, in the same value scale as the raw data
(ready for the Proba-V submission format). Add --preview for 8-bit
contrast-stretched copies that are easy to look at.
"""
import argparse
import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from dualsr.data import ProbaVPairs
from dualsr.engine import load_checkpoint

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(a.ckpt, device)
    norm = ck["config"].get("norm")
    ds = ProbaVPairs(a.cache, a.split, train=False, norm=norm)
    os.makedirs(a.out, exist_ok=True)
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=4):
            sr = model(b["lr1"].to(device), b["lr2"].to(device)).clamp(0, 1).cpu().numpy()[:, 0]
            for img, name in zip(sr, b["name"]):
                cv2.imwrite(os.path.join(a.out, f"{name}.png"), np.round(img * norm).astype(np.uint16))
                if a.preview:
                    v = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    cv2.imwrite(os.path.join(a.out, f"{name}_preview.png"), v)
    print(f"wrote {len(ds)} images to {a.out}")
