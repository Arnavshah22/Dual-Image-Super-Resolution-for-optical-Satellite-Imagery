"""Proba-V data handling.

Raw Proba-V layout (as in probav_data.zip):

    <root>/train/{NIR,RED}/imgsetXXXX/{LR000.png, QM000.png, ..., HR.png, SM.png}
    <root>/test/{NIR,RED}/imgsetXXXX/{LR000.png, QM000.png, ...}

Images are 16-bit PNGs holding 14-bit values. LR is 128x128, HR is 384x384 (x3).
QM / SM are masks where non-zero means "clear" (no cloud, shadow or missing data).

Key differences from the original notebook pipeline:
  * Images are read at full 16-bit depth and divided by ONE global constant, so
    LR and HR keep the same radiometric scale. (Per-image min-max stretching gives
    every LR and HR a different mapping, which the network cannot learn.)
  * Native resolution and scale are kept: 128 -> 384, x3. No resizing.
  * LR frames are ranked by clear-pixel fraction (QM); the clearest ones are used.
  * The HR status mask (SM) is kept so loss and metrics ignore unclear pixels.
  * Everything is decoded once into .npy files and memory-mapped during training,
    so no PNG decoding happens inside the training loop.
"""
from __future__ import annotations

import json
import os
import re
from glob import glob

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

LR_SIZE = 128
HR_SIZE = 384
SCALE = 3
DEFAULT_NORM = 2 ** 14 - 1  # Proba-V values are 14-bit


# --------------------------------------------------------------------------- #
# Preparation: raw PNG folders -> compact .npy cache
# --------------------------------------------------------------------------- #
def _read16(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = img[..., 0]
    return img.astype(np.uint16)


def _read_mask(path: str, shape) -> np.ndarray:
    if not os.path.exists(path):
        return np.ones(shape, dtype=bool)
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        m = m[..., 0]
    return m > 0


def list_scenes(root: str, split: str):
    scenes = []
    for band in ("NIR", "RED"):
        for d in sorted(glob(os.path.join(root, split, band, "imgset*"))):
            if os.path.isdir(d):
                scenes.append((band, d))
    return scenes


def find_raw_root(root: str, max_depth: int = 3) -> str:
    """Zips often add a wrapper folder; find the folder that holds train/{NIR,RED}."""
    for depth in range(max_depth + 1):
        pattern = os.path.join(root, *(["*"] * depth), "train")
        for t in sorted(glob(pattern)):
            if os.path.isdir(os.path.join(t, "NIR")) or os.path.isdir(os.path.join(t, "RED")):
                return os.path.dirname(t)
    return root


def load_scene(scene_dir: str, top_k: int):
    """Return the top_k clearest LR frames (+ masks) and HR/SM if present."""
    lr_paths = sorted(glob(os.path.join(scene_dir, "LR*.png")))
    frames, masks, clear = [], [], []
    for p in lr_paths:
        idx = re.search(r"LR(\d+)\.png$", p).group(1)
        img = _read16(p)
        qm = _read_mask(os.path.join(scene_dir, f"QM{idx}.png"), img.shape)
        frames.append(img)
        masks.append(qm)
        clear.append(float(qm.mean()) if img.max() > 0 else -1.0)
    if len(frames) == 0:
        raise ValueError(f"no LR frames in {scene_dir}")

    order = np.argsort(clear)[::-1]  # clearest first
    order = list(order[:top_k])
    while len(order) < top_k:        # pad by repeating if a scene has few frames
        order.append(order[len(order) % max(1, len(order))])
    lr = np.stack([frames[i] for i in order])
    qm = np.stack([masks[i] for i in order])
    clear_frac = np.array([clear[i] for i in order], dtype=np.float32)

    hr = sm = None
    hr_path = os.path.join(scene_dir, "HR.png")
    if os.path.exists(hr_path):
        hr = _read16(hr_path)
        sm = _read_mask(os.path.join(scene_dir, "SM.png"), hr.shape)
    return lr, qm, clear_frac, hr, sm


def prepare_cache(raw_root: str, out_dir: str, top_k: int = 8, val_frac: float = 0.1,
                  seed: int = 0, include_test: bool = True) -> dict:
    """Decode raw Proba-V into train/val(/test) .npy arrays.

    The official Proba-V test split has no HR images, so validation is carved
    out of the training split (stratified by band, fixed seed).
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    raw_root = find_raw_root(raw_root)
    train_scenes = list_scenes(raw_root, "train")
    if not train_scenes:
        raise FileNotFoundError(f"no scenes found under {raw_root}/train/{{NIR,RED}}/imgset*")

    splits = {"train": [], "val": []}
    for band in ("NIR", "RED"):
        b = [s for s in train_scenes if s[0] == band]
        idx = rng.permutation(len(b))
        n_val = int(round(len(b) * val_frac))
        splits["val"] += [b[i] for i in idx[:n_val]]
        splits["train"] += [b[i] for i in idx[n_val:]]
    if include_test:
        test_scenes = list_scenes(raw_root, "test")
        if test_scenes:
            splits["test"] = test_scenes

    info = {"top_k": top_k, "norm": DEFAULT_NORM, "splits": {}}
    max_seen = 0
    for split, scenes in splits.items():
        n = len(scenes)
        lr = np.lib.format.open_memmap(os.path.join(out_dir, f"{split}_lr.npy"), "w+", np.uint16, (n, top_k, LR_SIZE, LR_SIZE))
        qm = np.lib.format.open_memmap(os.path.join(out_dir, f"{split}_qm.npy"), "w+", np.bool_, (n, top_k, LR_SIZE, LR_SIZE))
        clear = np.zeros((n, top_k), np.float32)
        has_hr = split != "test"
        if has_hr:
            hr = np.lib.format.open_memmap(os.path.join(out_dir, f"{split}_hr.npy"), "w+", np.uint16, (n, HR_SIZE, HR_SIZE))
            sm = np.lib.format.open_memmap(os.path.join(out_dir, f"{split}_sm.npy"), "w+", np.bool_, (n, HR_SIZE, HR_SIZE))
        names = []
        for i, (band, d) in enumerate(scenes):
            l, q, c, h, s = load_scene(d, top_k)
            lr[i], qm[i], clear[i] = l, q, c
            max_seen = max(max_seen, int(l.max()))
            if has_hr:
                if h is None:
                    raise FileNotFoundError(f"HR.png missing in {d}")
                hr[i], sm[i] = h, s
                max_seen = max(max_seen, int(h.max()))
            names.append({"name": os.path.basename(d), "band": band})
            if (i + 1) % 100 == 0 or i + 1 == n:
                print(f"  {split}: {i + 1}/{n}", flush=True)
        np.save(os.path.join(out_dir, f"{split}_clear.npy"), clear)
        lr.flush(); qm.flush()
        if has_hr:
            hr.flush(); sm.flush()
        info["splits"][split] = names

    info["max_value_seen"] = max_seen
    if max_seen > DEFAULT_NORM:
        print(f"WARNING: max pixel value {max_seen} > {DEFAULT_NORM}; values above will be clipped. "
              f"Pass --norm {max_seen} to train.py to avoid clipping.")
    with open(os.path.join(out_dir, "info.json"), "w") as f:
        json.dump(info, f)
    print(f"Prepared cache in {out_dir}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items())
          + f" | max pixel value {max_seen}")
    return info


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def _fill_pair(a, ma, b, mb):
    """Fill cloudy pixels of one frame with the other frame where that one is clear."""
    a = np.where(~ma & mb, b, a)
    b = np.where(~mb & ma, a, b)
    return a, b


class ProbaVPairs(Dataset):
    """Yields (lr1, lr2, hr, hr_mask) built from two LR frames of a scene.

    lr tensors have 2 channels: [image, clear-mask].

    train: random pair from the `pair_pool` clearest frames, random LR crop of
           `patch` pixels (HR crop = patch*3), random flips / 90-degree rotations.
           `repeat` samples per scene per epoch.
    val/test: the two clearest frames, full image, no augmentation.
    """

    def __init__(self, cache_dir: str, split: str, train: bool, patch: int = 48,
                 pair_pool: int = 4, repeat: int = 1, norm: float = DEFAULT_NORM):
        self.train = train
        self.patch = patch
        self.repeat = repeat if train else 1
        self.norm = float(norm)
        self.lr = np.load(os.path.join(cache_dir, f"{split}_lr.npy"), mmap_mode="r")
        self.qm = np.load(os.path.join(cache_dir, f"{split}_qm.npy"), mmap_mode="r")
        hr_path = os.path.join(cache_dir, f"{split}_hr.npy")
        self.has_hr = os.path.exists(hr_path)
        if self.has_hr:
            self.hr = np.load(hr_path, mmap_mode="r")
            self.sm = np.load(os.path.join(cache_dir, f"{split}_sm.npy"), mmap_mode="r")
        with open(os.path.join(cache_dir, "info.json")) as f:
            self.names = json.load(f)["splits"][split]
        self.pair_pool = max(2, min(pair_pool, self.lr.shape[1]))

    def __len__(self):
        return len(self.names) * self.repeat

    def _norm(self, x):
        return np.clip(x.astype(np.float32) / self.norm, 0.0, 1.0)

    def __getitem__(self, idx):
        i = idx % len(self.names)
        if self.train:
            j1, j2 = np.random.choice(self.pair_pool, 2, replace=False)
        else:
            j1, j2 = 0, 1
        a, b = self._norm(self.lr[i, j1]), self._norm(self.lr[i, j2])
        ma, mb = np.asarray(self.qm[i, j1]), np.asarray(self.qm[i, j2])
        a, b = _fill_pair(a, ma, b, mb)
        if self.has_hr:
            hr = self._norm(self.hr[i])
            sm = np.asarray(self.sm[i])
        else:
            hr = np.zeros((a.shape[0] * SCALE, a.shape[1] * SCALE), np.float32)
            sm = np.zeros(hr.shape, bool)

        if self.train:
            p = self.patch
            y = np.random.randint(0, a.shape[0] - p + 1)
            x = np.random.randint(0, a.shape[1] - p + 1)
            a, b = a[y:y + p, x:x + p], b[y:y + p, x:x + p]
            ma, mb = ma[y:y + p, x:x + p], mb[y:y + p, x:x + p]
            Y, X, P = y * SCALE, x * SCALE, p * SCALE
            hr, sm = hr[Y:Y + P, X:X + P], sm[Y:Y + P, X:X + P]
            if np.random.rand() < 0.5:   # randomly swap frame order
                a, b, ma, mb = b, a, mb, ma
            k = np.random.randint(4)
            flip = np.random.rand() < 0.5
            def aug(t):
                t = np.rot90(t, k)
                return t[:, ::-1] if flip else t
            a, b, ma, mb, hr, sm = map(aug, (a, b, ma, mb, hr, sm))

        def t(x):
            return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None]
        lr1 = torch.cat([t(a), t(ma)], 0)
        lr2 = torch.cat([t(b), t(mb)], 0)
        return {"lr1": lr1, "lr2": lr2, "hr": t(hr), "mask": t(sm),
                "name": self.names[i]["name"]}
