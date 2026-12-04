"""Build a tiny fake dataset in the raw Proba-V layout, for smoke tests.

HR = smooth random texture (uint16, 14-bit range). Each LR frame = HR shifted by
a random sub-pixel offset, 3x area-downsampled, with noise and a random cloud
blob (marked in QM). Some HR pixels are flagged unclear in SM.
"""
import os
import sys

import cv2
import numpy as np


def make(root, n_train=12, n_test=3, frames=6, seed=0):
    rng = np.random.default_rng(seed)
    idx = 0
    for split, n in (("train", n_train), ("test", n_test)):
        for band in ("NIR", "RED"):
            for _ in range(n):
                d = os.path.join(root, split, band, f"imgset{idx:04d}")
                idx += 1
                os.makedirs(d, exist_ok=True)
                base = cv2.GaussianBlur(rng.random((400, 400)).astype(np.float32), (0, 0), 4)
                base = (base - base.min()) / (np.ptp(base) + 1e-6)
                hr = base[8:392, 8:392]
                if split == "train":
                    cv2.imwrite(os.path.join(d, "HR.png"), (hr * 12000 + 1000).astype(np.uint16))
                    sm = np.ones_like(hr, np.uint8) * 255
                    sm[rng.integers(0, 300):, :rng.integers(10, 60)] = 0
                    cv2.imwrite(os.path.join(d, "SM.png"), sm)
                for f in range(frames):
                    dy, dx = rng.uniform(-1.5, 1.5, 2)
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    shifted = cv2.warpAffine(base, M, (400, 400), flags=cv2.INTER_LINEAR)[8:392, 8:392]
                    lr = cv2.resize(shifted, (128, 128), interpolation=cv2.INTER_AREA)
                    lr = lr + rng.normal(0, 0.01, lr.shape)
                    qm = np.ones((128, 128), np.uint8) * 255
                    if rng.random() < 0.6:
                        cy, cx, r = rng.integers(0, 128, 3)
                        yy, xx = np.ogrid[:128, :128]
                        cloud = (yy - cy) ** 2 + (xx - cx) ** 2 < (r // 2 + 5) ** 2
                        lr[cloud] = 1.0
                        qm[cloud] = 0
                    cv2.imwrite(os.path.join(d, f"LR{f:03d}.png"), (np.clip(lr, 0, 1.3) * 12000 + 1000).astype(np.uint16))
                    cv2.imwrite(os.path.join(d, f"QM{f:03d}.png"), qm)


if __name__ == "__main__":
    make(sys.argv[1])
