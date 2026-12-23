# Diffusion Model Watermarking

Does a **Tree-Ring watermark** change what Stable Diffusion pays attention to? This project embeds the watermark in the initial latent noise and compares **DAAM** cross-attention heatmaps with and without it.

## Method

1. Sample base noise with a fixed seed.
2. Take its 2D FFT and replace a ring of frequencies (radius 10 to 15) with a key, in all four latent channels.
3. Apply the inverse FFT to get the watermarked latent.
4. Generate images from the normal and watermarked latents with the same prompt and seed.
5. Hook the 15 cross-attention layers of the U-Net to build a heatmap for each prompt word.
6. Compare the heatmaps using cosine similarity, SSIM and IoU (top 30% of pixels).

Three key types are compared, following the Tree-Ring paper:

| Key | Ring contents |
|---|---|
| `rand` | FFT of random noise |
| `zeros` | Zeros |
| `ring` | One random value per integer radius (concentric rings) |

## Results

Setup: Stable Diffusion v1.4, 20 steps, seed 42, prompt *"a red dog sitting on green grass"*.

### Attention heatmaps: normal vs watermarked (`rand` key)

| Word | Cosine | SSIM | IoU |
|---|---|---|---|
| a | 0.993 | 0.738 | 0.544 |
| red | 0.998 | 0.811 | 0.736 |
| dog | 0.996 | 0.927 | 0.892 |
| sitting | 0.998 | 0.860 | 0.855 |
| on | 0.996 | 0.912 | 0.916 |
| green | 0.998 | 0.789 | 0.666 |
| grass | 0.999 | 0.904 | 0.832 |

Heatmaps for the main subjects (`dog`, `grass`) stay close. Words such as `a` and `green` shift more. Cosine similarity is high for every word, but SSIM and IoU show differences that it hides.

### Images: normal vs watermarked

| Key | SSIM | PSNR (dB) |
|---|---|---|
| `rand` | 0.507 | 15.80 |
| `zeros` | 0.414 | 16.38 |
| `ring` | 0.409 | 16.38 |

The watermarked images differ clearly, pixel for pixel, from the unwatermarked ones. This measures how much the output changes for the same seed, not whether the watermark is visible or image quality is lower.

The `rand` key here uses a different key seed from the main run, so its image is not the same one scored in the heatmap comparison.

## Running it

A CUDA GPU is required (tested in Google Colab).

```bash
git clone https://github.com/10vi-3008/Diffusion-Model-Watermarking.git
cd Diffusion-Model-Watermarking
pip install torch diffusers transformers accelerate numpy matplotlib scikit-image jupyter
jupyter notebook normal_vs_watermarked.ipynb
```

Run the cells in order. The first cell installs packages the notebook does not import (`daam`, spaCy), so you can skip it.

## Limitations and next steps

- Results come from one prompt and one seed. Repeat across many prompts, seeds and ring radii.
- Watermark **detection** (DDIM inversion and key matching) is not in this notebook yet.
- Run the heatmap comparison for `zeros` and `ring` keys too.
- Test robustness to JPEG compression, cropping, rotation and noise.

## References

- Wen et al., *Tree-Ring Watermarks: Fingerprints for Diffusion Images that are Invisible and Robust*, 2023. [Code](https://github.com/YuxinWenRick/tree-ring-watermark)
- Tang et al., *What the DAAM: Interpreting Stable Diffusion Using Cross Attention*, 2022. [Code](https://github.com/castorini/daam)
