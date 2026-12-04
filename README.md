# Dual-Image Super-Resolution for Optical Satellite Imagery (Proba-V)

A deep-learning dual-image super-resolution model. It takes **two temporally shifted
low-resolution Proba-V frames**, fuses them and reconstructs the high-resolution image
(**×3, 128×128 → 384×384**) with an EDSR/RCAN-style residual network.

This approach is useful for missions like **Proba-V**, where the trade-off between spatial and temporal resolution limits image quality.

## Two ways to run it

| Option | Entry point | Best for |
|--------|-------------|----------|
| **A. Scripts + Colab notebook** | [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb), or `prepare_data.py` → `train.py` → `evaluate.py` → `predict.py` | Reusable code in the `dualsr/` package: one-time `.npy` cache, EMA, channel attention, command-line flags |
| **B. Single notebook** | [`model_buildingEDSR_v2.ipynb`](model_buildingEDSR_v2.ipynb) | Everything in one Colab notebook. Shift- and brightness-corrected loss, single-image and bicubic baselines, held-out test split |

Both read the **raw** Proba-V zip, train at the native ×3 scale on 16-bit data with cloud masks, and report cPSNR / PSNR / SSIM against bicubic. Both save checkpoints to Google Drive and can resume after a Colab disconnect.

The original v1 notebooks (`model_buildingEDSR (1).ipynb`, `model_buildingEDSR (3).ipynb`) are kept for reference.

### Option A from a shell

```bash
pip install -r requirements.txt
python prepare_data.py --raw /path/to/proba-v-dataset --out probav_cache   # one-time decode
python train.py   --cache probav_cache --out runs/run1 --epochs 150          # add --resume to continue
python evaluate.py --cache probav_cache --ckpt runs/run1/best.pt             # model vs bicubic
python predict.py  --cache probav_cache --ckpt runs/run1/best.pt --out sr_test --preview
```

`--raw` must point to the **raw** dataset (`train/{NIR,RED}/imgset*/LR*.png, QM*.png, HR.png, SM.png`),
not to the min-max-normalised `processed/` or `dual_sr_dataset/` folders from the original notebooks.

### Option B in Colab

Upload `probav_data.zip` to `MyDrive/`, open `model_buildingEDSR_v2.ipynb` in Colab with a GPU runtime, and run all cells.
Outputs go to `MyDrive/dual_sr_runs/v2/`: `test_results.txt`, `*_history.png`, `example_*.png` and `blind_sr_outputs.zip`.

## Dataset

[Proba-V Super-Resolution](https://kelvins.esa.int/proba-v-super-resolution/). Download `probav_data.zip` from [Zenodo record 6327426](https://zenodo.org/records/6327426). The older Drive copy is no longer available.

```
probav_data/
├── train/
│   ├── NIR/imgsetXXXX/   LR000.png … LRnnn.png, QM000.png … QMnnn.png, HR.png, SM.png
│   └── RED/imgsetXXXX/
└── test/                 same, but without HR.png / SM.png
```

- `LR*.png`: 9–35 low-res frames per scene (128×128, 16-bit PNG, 14-bit values)
- `QM*.png`: quality mask per LR frame (clear pixel = 1)
- `HR.png`: 384×384 ground-truth high-res image
- `SM.png`: clear-pixel mask for `HR.png`

The official test split has no HR images, so validation and test data are held out from `train/`:
- Option A uses a 10% validation split (stratified by NIR/RED, fixed seed).
- Option B uses a 70/15/15 train/val/test split, saved to `split.json`.

## What changed and why (v2)

The first version plateaued at about 22.8 dB PSNR from epoch ~40 to 150. The main causes were in the data pipeline:

| Problem in v1 | Effect | Fix in v2 |
|---|---|---|
| Every image min-max stretched **on its own** and cut to 8-bit | LR and HR end up on different brightness scales, so the target is inconsistent and the PSNR ceiling is low | Read the 16-bit data, divide LR and HR by the **same** constant (2¹⁴−1) |
| LR resized 128→64 and HR 384→256, trained at ×4 | Half the LR detail is thrown away before the model sees it. Blind-set inference used 128×128 inputs, unlike training | Native resolution and native **×3** scale, the same at train and test time |
| First two non-black LR frames used; QM/SM ignored | Cloudy frames and cloudy HR pixels pollute training and metrics | Frames ranked by clear-pixel fraction; HR mask applied in loss and metrics |
| No global skip; output layer starts random | Training starts below bicubic and spends epochs relearning the low frequencies | Network predicts a **residual on top of bicubic**; last layer zero-initialised |
| 8 plain res-blocks, separate encoders | Limited capacity | 16 blocks, residual scaling, long skip, shared encoder |
| Full-image batches of 4, fixed LR 1e-4, no augmentation | Slow, noisy, overfits | 48×48 random LR patches, flips/rot90, frame swaps, batch 16, cosine LR, mixed precision |
| "Best" checkpoint saved after the loop | Saved the last epoch, not the best | Best checkpoint = best validation cPSNR; last checkpoint for resume |
| Only PSNR reported | No SSIM, no baseline | PSNR, **SSIM** and Proba-V **cPSNR**, all compared with **bicubic** |

Differences between the two options:

| | Option A (`dualsr/`) | Option B (`model_buildingEDSR_v2.ipynb`) |
|---|---|---|
| Loss | shift- and brightness-corrected masked L1 + 0.1·(1 − SSIM) on the aligned crop (`--ssim-weight`, `--shift-border`) | shift- and brightness-corrected masked L1 |
| Extras | mask channel input, channel attention, EMA, grad clipping, warm-up | single-image EDSR baseline, held-out test split |

Both losses use the same corrections as cPSNR: for every shift of up to ±3 px, the mean brightness difference is removed, and the best shift is kept. Proba-V HR images are slightly shifted and brightness-offset relative to the LR frames. With a plain pixel-wise loss, the model stayed at bicubic quality on real data. Because small shifts are no longer penalised, plain PSNR can stay flat while cPSNR rises. Judge training by cPSNR.

Images whose HR mask has no clear pixels are left out of the validation metrics, because they would otherwise score about 100–120 dB.

> **PSNR numbers from v1 and v2 can't be compared directly.** v1 measured PSNR on per-image
> stretched 8-bit images at ×4. v2 measures on radiometrically consistent 16-bit data at ×3. Judge v2
> by its margin over the bicubic baseline.

## Model

```
LR1 ─┐                                         ┌──────────── bicubic( (LR1+LR2)/2 ) ───────────┐
     ├─ shared encoder ─ concat ─ 1×1 fuse ─ 16 × ResBlock ─ +long skip ─ ×3 PixelShuffle ─ (+) → SR
LR2 ─┘
```

Option A also feeds each frame's cloud mask to the encoder and adds channel attention to the residual blocks (about 1.6M parameters). Useful flags: `--n-blocks`, `--feats`, `--patch`, `--repeat`, `--pair-pool`, `--ssim-weight`, `--shift-border`, `--lr`, `--compile`, `--no-amp`.

## Repository layout

```
dualsr/                       data.py (cache + dataset), model.py, metrics.py, engine.py
prepare_data.py               raw Proba-V -> .npy cache
train.py                      training loop (AMP, EMA, cosine LR, resume)
evaluate.py                   model vs bicubic on the validation split
predict.py                    16-bit SR outputs for any split
notebooks/train_colab.ipynb   Option A end to end in Colab
model_buildingEDSR_v2.ipynb   Option B: single self-contained Colab notebook
model_buildingEDSR (*).ipynb  original v1 notebooks
tests/                        synthetic Proba-V generator used for smoke tests
```

## Further gains

- **Use more frames.** Proba-V gives 9–35 frames per scene, and multi-frame models (HighRes-net,
  DeepSUM, RAMS) gain a lot from them. Going beyond two frames is the largest remaining lever,
  but the project would no longer be "dual-image".
- Bigger body (`--n-blocks 32 --feats 96`) or longer training if validation is still rising at epoch 150.
- Self-ensemble at test time (average predictions over the 8 flips/rotations).

## References

- [EDSR (CVPR 2017W)](https://arxiv.org/abs/1707.02921) · [RCAN (ECCV 2018)](https://arxiv.org/abs/1807.02758)
- [Proba-V SR challenge](https://kelvins.esa.int/proba-v-super-resolution/)
- [PixelShuffle](https://pytorch.org/docs/stable/generated/torch.nn.PixelShuffle.html)
