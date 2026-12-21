# Experiments

The maintained code is split into two clusters that never shared a training loop in the class notebooks.

## Cluster A: CLIP decoder, GAN, diffusion, VAE morphing

| Experiment | Config | Script | Original artifact |
|---|---|---|---|
| Synthetic CLIP decoder + lerp blend | `configs/clip_decoder_synthetic.yaml` | `scripts/train_clip_decoder.py` | `legacy/Untitled-1.ipynb`, `legacy/CLIP_VAE.ipynb` cells 0-1 |
| STL-10 CLIP decoder + SLERP blends | `configs/clip_decoder_stl10.yaml` | `scripts/train_clip_decoder.py --dataset stl10` | `legacy/CLIP_Encoder.ipynb`, `legacy/CLIP_VAE.ipynb` |
| STL-10 CLIP-conditioned GAN | `configs/clip_gan_stl10.yaml` | `scripts/train_clip_gan.py` | `legacy/CLIP_Encoder.ipynb` cell 7 |
| STL-10 CLIP-conditioned DDPM | `configs/clip_diffusion_stl10.yaml` | `scripts/train_clip_diffusion.py` | `legacy/Diffusion.ipynb` |
| COCO TinyVAE latent blend | `configs/vae_coco.yaml` | `scripts/train_vae.py` | `legacy/VAE_latent_addition.ipynb` |
| COCO animal VQ + latent diffusion | `configs/vq_ldm_coco.yaml` | `scripts/train_vq_ldm.py` | `legacy/CLIP_VAE.ipynb` cells 5-13 |

The GAN generator reconstructs the CLIP embedding of the same real image. The L1 term is weighted by 100, so the run is a reconstruction model with an adversarial critic.

Default epoch counts match the notebook runs that actually executed when those exist (10 / 20 / 15 / 10). `legacy/CLIP_Encoder.ipynb` used 100 epochs; pass `--epochs 100` to match that config.

## Cluster B: interior ControlNet, SDXL, VGG19

| Experiment | Config | Script | Original artifact |
|---|---|---|---|
| Depth / canny / seg ControlNet interiors | `configs/interior_controlnet.yaml` | `scripts/run_interior_controlnet.py` | `legacy/cv_project.py`, `legacy/CV_project.ipynb` |
| Three-pass SDXL img2img | `configs/sdxl_style.yaml` | `scripts/run_sdxl_style.py` | `legacy/StableDiffusion_pipeline.ipynb` final cell |
| VGG19 neural style transfer | `configs/vgg_style.yaml` | `scripts/run_vgg_style.py` | `legacy/vgg19.ipynb` |

Original Colab photo paths (`rooms_1.jpg`, `/content/cat.jpg`, and similar) were never committed. Demo inputs under `assets/samples/` are generated placeholders so the CLIs have a path to run. Replace them with the original photos to compare against class outputs.

## Implementation notes versus the notebooks

- One OpenCLIP wrapper replaces six copies with inconsistent normalization.
- Diffusion trains and samples timestep 0.
- Control maps are RGB, and segmentation uses an ADE20K palette instead of `COLORMAP_JET`.
- SDXL uses the final chained three-pass schedule.
- VGG inputs are ImageNet-normalized and the output is clamped.
- The Stable Diffusion safety checker stays enabled.
- Notebook outputs, STL-10, COCO, and checkpoints are not stored in git.
