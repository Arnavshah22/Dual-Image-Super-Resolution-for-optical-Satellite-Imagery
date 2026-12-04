# Dual-Image Super-Resolution using EDSR (with Concatenation Fusion)



A deep learning-based Dual-Image Super-Resolution framework built using a modified **EDSR (Enhanced Deep Super-Resolution)** architecture. The model takes **two temporally shifted low-resolution satellite images** and fuses them to generate a high-resolution output. Fusion is achieved via **channel-wise concatenation** followed by deep residual refinement.

---

## 📖 Overview

This project targets the problem of enhancing the spatial resolution of satellite images captured at different times. Since high-res satellites are costly and limited, we leverage **multiple low-resolution inputs** captured over time to reconstruct the corresponding high-resolution image.

This approach is especially useful for missions like **Proba-V**, where the trade-off between spatial and temporal resolution limits imagery quality.

---

## 📓 Notebooks

| Notebook | Status |
|----------|--------|
| `model_buildingEDSR_v2.ipynb` | **Current version.** Native ×3 scale, 16-bit data, cloud masks, cPSNR, baselines, resumable training. |
| `model_buildingEDSR (3).ipynb` | First version (×4 on resized 8-bit images). Kept for reference. |
| `model_buildingEDSR (1).ipynb` | Earlier copy of the first version. |

All notebooks are written for **Google Colab with a GPU**. Install the dependencies locally with `pip install -r requirements.txt`.

---

## 🗂️ Dataset
* [Main dataset PROBAV](https://drive.google.com/file/d/1BAGjd5ScCXNF2Y6ffBUopUnctqVhLq8J/view)

`model_buildingEDSR_v2.ipynb` reads the **raw** Proba-V data directly (upload `probav_data.zip` to `MyDrive/`):

```
probav_data/
├── train/
│   ├── NIR/imgsetXXXX/   LR000.png … LRnnn.png, QM000.png … QMnnn.png, HR.png, SM.png
│   └── RED/imgsetXXXX/
└── test/                 same, but without HR.png / SM.png
```

- `LR*.png`: 128×128 low-res frames (16-bit PNG, 14-bit values)
- `QM*.png`: quality mask per LR frame (clear pixel = 1)
- `HR.png`: 384×384 ground-truth high-res image
- `SM.png`: clear-pixel mask for `HR.png`

For each imageset the notebook keeps the **two LR frames with the most clear pixels**. The imagesets in `train/` are split 70 / 15 / 15 into train / validation / test (the split is saved to `split.json`). The official `test/` folder has no ground truth, so it is only used for blind inference.

---

## 🧠 Model Architecture

```
LR1 ─┐                                   ┌──────────── bicubic(mean(LR1, LR2)) ────────────┐
     ├─ shared conv ─ concat ─ 1×1 fuse ─┤                                                  + ─> SR
LR2 ─┘                                   └─ 16 × ResBlock ─ conv (+ skip) ─ PixelShuffle ×3 ─┘
```

### Components:
- **Shared encoder**: one 3×3 conv applied to both LR frames (the frames are interchangeable)
- **Fusion**: concatenation + 1×1 conv + ReLU
- **EDSR backbone**: 16 residual blocks (residual scaling 0.1) + conv, with a long skip connection
- **Upsampler**: conv → PixelShuffle(3) → conv to 1 channel
- **Global skip**: the network predicts only the detail that is added to a bicubic upscale of the mean LR frame

---

## ⚙️ Training Details

- **Framework**: PyTorch (mixed precision on GPU)
- **Scale**: ×3 (native Proba-V, LR 128×128 → HR 384×384)
- **Training crops**: 48×48 LR / 144×144 HR, with random flips, 90° rotations and LR frame swaps
- **Normalisation**: every image divided by the same constant (2¹⁴ − 1)
- **Loss**: shift- and brightness-corrected L1 on clear HR pixels only (`SM.png`), with the same corrections as cPSNR. Proba-V HR images are slightly shifted and brightness-offset relative to the LR frames, and with a plain L1 the model stays at bicubic quality.
- **Optimizer**: Adam, learning rate 1e-4 with cosine decay
- **Epochs**: 150 (each epoch takes 8 random crops per training imageset)
- **Batch size**: 16
- **Model selection**: best validation cPSNR, checked every epoch

Checkpoints, plots and outputs are saved to `MyDrive/dual_sr_runs/v2/`. If Colab disconnects, re-running the training cell resumes from the last finished epoch.

---

## 📊 Evaluation Metrics

- **cPSNR**: the official Proba-V metric (handles small shifts and brightness differences, and ignores cloudy pixels)
- **PSNR**
- **SSIM**

Higher values indicate better reconstruction. Results are reported on the held-out test split, for four methods:

1. Bicubic upscaling of LR1 only
2. Bicubic upscaling of the mean of the two LR frames
3. Single-image EDSR (the same network fed LR1 twice)
4. Dual-image EDSR

Comparing 3 and 4 shows how much the second image helps.

---

## ✅ Results

The results table is written to `test_results.txt`, the training curves to `*_history.png`, and example comparisons (LR1, LR2, bicubic, SR, HR) to `example_*.png`. Blind-test outputs are saved as 16-bit PNGs in `blind_sr_outputs.zip`.

---

## 📚 References

* [EDSR Paper (CVPR 2017)](https://arxiv.org/abs/1707.02921)
* [Proba-V Dataset](https://kelvins.esa.int/proba-v-super-resolution/)
* [PixelShuffle Docs](https://pytorch.org/docs/stable/generated/torch.nn.PixelShuffle.html)

---
