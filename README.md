# SEM Image Restoration: Denoising + 2x Super-Resolution

**KLA AI Hackathon at SEMICON India 2026 · Top 5 finalist**

Restoring noisy, low-resolution scanning electron microscope (SEM) images: one model takes a noisy 128 x 128 image and returns a clean 256 x 256 one. Built by Team ECE_Lords.

<p align="center">
  <img src="assets/sem_best_cases.png" width="62%" alt="Noisy bicubic input, model output and ground truth for five SEM images">
</p>
<p align="center"><sub>Left: noisy input (bicubic upsampled). Middle: our model. Right: ground truth. Five of the best validation cases.</sub></p>

| | |
|---|---|
| **Final quality** | PSNR **23.50 dB**, SSIM **0.632**, LPIPS **0.143** on the validation set |
| **Baselines** | Bicubic 20.21 dB, BM3D 20.4 dB, best classical filter (variance-stabilised Wiener) 22.4 dB |
| **Model** | NAFNet, 29.07M parameters, trained 600 epochs (about 5.2 hours) |
| **Speed** | fp16 + `channels_last` + `torch.compile`, batch of 8 on GPU, about 107 images per second on 1,000 images |
| **Full write-up** | [44-page technical report](report/SEM_Restoration_Combined_Report.pdf) |

---

## Why this is harder than it looks

SEM noise is not the simple, constant noise that most denoisers assume. We measured it on all 4,785 training pairs before choosing a model.

<p align="center">
  <img src="assets/noise_analysis.png" width="90%" alt="Noise residual histogram, residual variance against intensity, and radially averaged power spectrum">
</p>

- **The noise depends on brightness.** Residual variance rises from about 0.0004 in dark regions to about 0.032 in bright ones. Of five noise models we compared, a Poisson plus speckle model fit best (R squared 0.999).
- **A classical filter built from that measurement is a strong baseline.** A variance-stabilised Wiener filter reached 22.4 dB, well ahead of BM3D at 20.4 dB, so the network had to earn every extra decibel.
- **Some training targets were bad.** We found and removed 30 corrupted ground-truth images before training.
- **Degradation removes real detail.** The low-resolution inputs lost real edges (Laplacian variance was 2.9 times lower) while noise inflated gradients (Sobel up 1.43 times). Plain pixel losses reward blur, so we added a Laplacian edge loss and cut the SSIM weight from 0.84 to 0.15. That lowered LPIPS by 29% (0.265 to 0.189) at the same PSNR.

## Results against classical methods

<p align="center">
  <img src="assets/sem_vs_classical.png" width="85%" alt="Bicubic, adaptive Wiener, shipped model, noise-map variant and ground truth on four images">
</p>
<p align="center"><sub>Columns: bicubic baseline, adaptive Wiener (best classical), shipped model, an experimental noise-map variant, ground truth. PSNR and SSIM are printed above each image.</sub></p>

The model also has failure cases. On very fine, high-frequency texture it recovers less detail than on large structures:

<p align="center">
  <img src="assets/sem_hardest_cases.png" width="62%" alt="Five hardest validation cases">
</p>
<p align="center"><sub>Five of the hardest validation cases: fine texture where the model stays closer to the noisy input.</sub></p>

## What we tried

The report documents every experiment, including the ones that did not win:

- **Architecture bake-off.** Several NAFNet variants, a physics-based variance-stabilising front end with non-local attention, and a unified design that trades some quality for much higher throughput. The shipped model won on quality with the simplest, lowest-risk stack.
- **Six post-training attempts to beat it** (classical filters as pre or post processing, intensity-weighted loss, a noise-map input). None did.
- **GAN and diffusion** approaches, with the reasons we did not use them.
- **Throughput work.** fp16 and `channels_last` gave a lossless speed-up. A lighter resize-convolution decoder ran about 9 times faster for roughly 1.2 dB lower quality. fp4 was rejected at about 2.3 dB lower. TensorRT and `torch.compile` were tested on a Tesla T4.

## Run it

```bash
python run.py <input_dir> <output_dir>
```

- `<input_dir>`: directory of degraded input images, one `.npy` file per image (single-channel float32, any height and width).
- `<output_dir>`: created if missing. Each output is written as `<same filename>.npy`, float32, values in `[0, 1]`, at 2 times the input resolution.

You only need `torch` and `numpy`. The model definition (`model.py`) and trained weights (`weights/model_best.pth`) sit next to `run.py` and are found relative to it, so it runs from any working directory.

On GPU, inference uses fp16, `channels_last`, `torch.compile(mode="reduce-overhead")` and batch size 8. On CPU it falls back to fp32, batch size 1 and no compile. fp16 costs no measurable quality against fp32 on the full validation set.

### About `torch.compile`'s one-time cost

`torch.compile` pays a one-time compilation cost on the first batch, several seconds. After that every batch is faster, so compiling pays off on larger runs:

| Images processed | fp16 + channels_last, no compile | + compile | Net effect |
|---|---|---|---|
| 200 | 37.7 img/s | 38.7 img/s | about a wash |
| 1,000 | 73.7 img/s | 106.6 img/s | **1.45 times faster** |

These were measured on the same GPU, with the same batch size and model, changing only `torch.compile`. If compilation fails (older PyTorch, unsupported GPU), `run.py` falls back to the uncompiled fp16 path instead of crashing.

## Architecture

**NAFNet-full** with bias-free convolutions and an additive residual over a bicubic baseline, doing joint denoising and 2 times super-resolution:

1. The 128 x 128 noisy input is bicubic-upsampled to 256 x 256. This image is the only thing the trunk processes and the base the output is added onto.
2. A 4-level **encoder** (channel width 32, block counts 2/2/4/8) with skip connections, built from `NAFBlock`s: LayerNorm2d, 1x1 / 3x3 / 1x1 convolutions, SimpleGate, simplified channel attention, residual.
3. **12 middle blocks** at the bottleneck.
4. A matching 4-level **decoder** (block counts 2/2/2/2) that upsamples with `PixelShuffle(2)` and adds back the encoder skips.
5. Output: `clamp(bicubic_input + learned_residual, 0, 1)`.

## Repository layout

```
run.py            inference script (see "Run it")
model.py          self-contained model definition, torch only
weights/
  model_best.pth  trained checkpoint
assets/           figures used in this README
report/
  SEM_Restoration_Combined_Report.pdf   full technical report (44 pages)
```

## Credits

Built for the KLA AI Hackathon at SEMICON India 2026 by Team ECE_Lords. The architecture is NAFNet (Chen et al., "Simple Baselines for Image Restoration"), adapted for joint denoising and super-resolution.
