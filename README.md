# CLIP_encoder_GAN

Computer-vision experiments from a fall 2025 class, rewritten as a Python package.

Two clusters:

1. **CLIP morphing.** Frozen OpenCLIP ViT-B-32 embeddings are decoded back to images, refined with a reconstruction GAN, used as DDPM conditions, or replaced by a VAE / VQ latent blend.
2. **Style transfer.** Interior restyling with Stable Diffusion ControlNet, three-pass SDXL img2img, and VGG19 neural style transfer.

The original notebooks are preserved unchanged in [`legacy/`](legacy/README.md). They are artifacts, not the implementation.

## Setup

Python 3.10 or newer. A CUDA GPU is strongly recommended for training and for Stable Diffusion.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

Cluster B also needs the edit extras:

```bash
pip install -e ".[dev,edit]"
```

CPU-only machines can install the same extras; ControlNet and SDXL will be slow and may run out of memory.

## Run

Activate the venv first. Datasets download into `data/` on first use. Checkpoints go to `checkpoints/`. Figures go to `outputs/`. None of those directories are committed.

```bash
# Cluster A
python scripts/train_clip_decoder.py --config configs/clip_decoder_synthetic.yaml
python scripts/train_clip_decoder.py --config configs/clip_decoder_stl10.yaml
python scripts/train_clip_gan.py --config configs/clip_gan_stl10.yaml
python scripts/train_clip_diffusion.py --config configs/clip_diffusion_stl10.yaml
python scripts/train_vae.py --config configs/vae_coco.yaml
python scripts/train_vq_ldm.py --config configs/vq_ldm_coco.yaml

# Cluster B (replace sample images if you have the original photos)
python scripts/run_vgg_style.py --config configs/vgg_style.yaml
python scripts/run_interior_controlnet.py --config configs/interior_controlnet.yaml
python scripts/run_sdxl_style.py --config configs/sdxl_style.yaml
```

Short smoke runs:

```bash
python scripts/train_clip_decoder.py --config configs/clip_decoder_synthetic.yaml --epochs 1
python scripts/run_vgg_style.py --config configs/vgg_style.yaml --steps 20
```

## Tests

These tests do not download STL-10, COCO, CLIP, or Stable Diffusion:

```bash
pytest -q
```

## Limits

- The GAN is a CLIP autoencoder with an adversarial loss, not a noise-to-image generator.
- Default STL-10 training uses the 5,000-image labeled train split, as in the notebooks.
- COCO downloads are large (val2017 plus annotations).
- SDXL at 1024px may not fit in 8 GB VRAM; the script falls back through smaller square sizes.
- Sample images in `assets/samples/` are placeholders. The original class photos were never in the repository, so pixel-level comparison to Colab outputs is not possible.
- Full numeric reproduction of notebook losses is not expected across PyTorch versions and devices. Compare trends, output layout, and metrics in `docs/reproduction.md`.

See [`docs/experiments.md`](docs/experiments.md) for the mapping from notebooks to configs.
