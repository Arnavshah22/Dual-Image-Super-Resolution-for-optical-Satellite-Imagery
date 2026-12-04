# Dual-Image Super-Resolution for Optical Satellite Imagery (Proba-V)

A deep-learning dual-image super-resolution model. It takes **two temporally shifted
low-resolution Proba-V frames**, fuses them and reconstructs the high-resolution image
(**×3, 128×128 → 384×384**) with an EDSR/RCAN-style residual network.

## Quick start (Colab)

Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Colab with a GPU runtime
and run the cells top to bottom. The notebook reads `probav_data.zip` from your Drive, builds the
cache, trains for 150 epochs (resumable, checkpoints saved to Drive), evaluates against bicubic
and writes the test-set SR images.

From a shell:

```bash
pip install -r requirements.txt
python prepare_data.py --raw /path/to/proba-v-dataset --out probav_cache   # one-time decode
python train.py   --cache probav_cache --out runs/run1 --epochs 150          # add --resume to continue
python evaluate.py --cache probav_cache --ckpt runs/run1/best.pt             # model vs bicubic
python predict.py  --cache probav_cache --ckpt runs/run1/best.pt --out sr_test --preview
```

`--raw` must point to the **raw** dataset (`train/{NIR,RED}/imgset*/LR*.png, QM*.png, HR.png, SM.png`),
not to the min-max-normalised `processed/` or `dual_sr_dataset/` folders from the original notebooks.

## Dataset

[Proba-V Super-Resolution](https://kelvins.esa.int/proba-v-super-resolution/) ([Drive copy](https://drive.google.com/file/d/1BAGjd5ScCXNF2Y6ffBUopUnctqVhLq8J/view)).
Each scene has 9–35 LR frames (128×128, 16-bit) with quality masks (QM), and an HR image (384×384)
with a status mask (SM). The official test split has no HR images, so `prepare_data.py` holds out
10% of the training scenes (stratified by NIR/RED, fixed seed) as the validation split.

## What changed and why (v2)

The first version plateaued at about 22.8 dB PSNR from epoch ~40 to 150. The main causes were in the data pipeline:

| Problem in v1 | Effect | Fix in v2 |
|---|---|---|
| Every image min-max stretched **on its own** and cut to 8-bit | LR and HR end up on different brightness scales, so the target is inconsistent and the PSNR ceiling is low | Read the 16-bit data, divide LR and HR by the **same** constant (2¹⁴−1) |
| LR resized 128→64 and HR 384→256, trained at ×4 | Half the LR detail is thrown away before the model sees it. Blind-set inference used 128×128 inputs, unlike training | Native resolution and native **×3** scale, the same at train and test time |
| First two non-black LR frames used; QM/SM ignored | Cloudy frames and cloudy HR pixels pollute training and metrics | Frames ranked by clear-pixel fraction; cloudy pixels filled from the other frame; masks fed to the model; HR mask applied in loss and metrics |
| No global skip; output layer starts random | Training starts below bicubic and spends epochs relearning the low frequencies | Network predicts a **residual on top of bicubic**; last layer zero-initialised |
| 8 plain res-blocks, separate encoders | Limited capacity | 16 blocks, residual scaling, channel attention, long skip, shared encoder |
| Full-image batches of 4, fixed LR 1e-4, no augmentation | Slow, noisy, overfits | 48×48 random LR patches, flips/rot90, random frame pairs from the 4 clearest, batch 16, warm-up + cosine LR, grad clipping, **EMA** weights |
| PNGs decoded every step, fp32 | Slow epochs | One-time `.npy` cache (memory-mapped), mixed precision (AMP), validation every 5 epochs |
| "Best" checkpoint saved after the loop | Saved the last epoch, not the best | `best.pt` = best validation cPSNR; `last.pt` for resume |
| Only PSNR reported | No SSIM, no baseline | Masked PSNR, **SSIM**, Proba-V **cPSNR**, all compared with **bicubic** |

Loss: masked L1 + 0.1·(1 − SSIM) (`--ssim-weight`).

> **PSNR numbers from v1 and v2 can't be compared directly.** v1 measured PSNR on per-image
> stretched 8-bit images at ×4. v2 measures on radiometrically consistent 16-bit data at ×3. Judge v2
> by its margin over the bicubic baseline that `train.py` / `evaluate.py` print.

## Model

```
LR1 [img, mask] ─┐                       ┌──────────── bicubic( (LR1+LR2)/2 ) ───────────┐
                 ├─ shared encoder ─ concat ─ 1×1 fuse ─ 16 × ResBlock(CA) ─ +long skip ─ ×3 PixelShuffle ─ (+) → SR
LR2 [img, mask] ─┘
```

About 1.6M parameters. Useful flags: `--n-blocks`, `--feats`, `--patch`, `--repeat`, `--pair-pool`,
`--ssim-weight`, `--lr`, `--compile`, `--no-amp`.

## Further gains

- **Use more frames.** Proba-V gives 9–35 frames per scene, and multi-frame models (HighRes-net,
  DeepSUM, RAMS) gain a lot from them. Going beyond two frames is the largest remaining lever,
  but the project would no longer be "dual-image".
- Bigger body (`--n-blocks 32 --feats 96`) or longer training if validation is still rising at epoch 150.
- Self-ensemble at test time (average predictions over the 8 flips/rotations).

## Repository layout

```
dualsr/            data.py (cache + dataset), model.py, metrics.py, engine.py
prepare_data.py    raw Proba-V -> .npy cache
train.py           training loop (AMP, EMA, cosine LR, resume)
evaluate.py        model vs bicubic on the validation split
predict.py         16-bit SR outputs for any split
notebooks/         train_colab.ipynb (v2); the original v1 notebooks are in the repo root
tests/             synthetic Proba-V generator used for smoke tests
```

## References

- [EDSR (CVPR 2017W)](https://arxiv.org/abs/1707.02921) · [RCAN (ECCV 2018)](https://arxiv.org/abs/1807.02758)
- [Proba-V SR challenge](https://kelvins.esa.int/proba-v-super-resolution/)
