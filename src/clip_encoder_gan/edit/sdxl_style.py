"""Three-pass SDXL img2img style transfer, matching the final class iteration."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from clip_encoder_gan.config import load_config
from clip_encoder_gan.viz import save_grid


def load_and_resize(path: str | Path, size: int) -> Image.Image:
    return Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)


def make_pipe(model_id: str, dtype: torch.dtype):
    from diffusers import StableDiffusionXLImg2ImgPipeline

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(model_id, torch_dtype=dtype)
    try:
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
    except Exception:
        pass
    try:
        pipe.enable_model_cpu_offload()
    except Exception:
        if torch.cuda.is_available():
            pipe.to("cuda")
    return pipe


def run(cfg: dict) -> list[Path]:
    content_path = Path(cfg["content_path"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    last_err = None
    for resolution in cfg.get("resolutions", [1024, 768, 640, 512]):
        print(f"Trying resolution {resolution}x{resolution}")
        try:
            content = load_and_resize(content_path, int(resolution))
            pipe = make_pipe(cfg.get("model_id", "stabilityai/stable-diffusion-xl-base-1.0"), dtype)
            generator_device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=generator_device).manual_seed(int(cfg.get("seed", 42)))
            passes = [
                (float(cfg.get("strength_pass1", 0.1)), int(cfg.get("steps_pass1", 130))),
                (float(cfg.get("strength_pass2", 0.7)), int(cfg.get("steps_pass2", 90))),
                (float(cfg.get("strength_pass3", 0.8)), int(cfg.get("steps_pass3", 50))),
            ]
            current = content
            outputs = []
            saved = []
            for i, (strength, steps) in enumerate(passes, start=1):
                current = pipe(
                    prompt=cfg["style_prompt"],
                    negative_prompt=cfg.get("negative_prompt", ""),
                    image=current,
                    strength=strength,
                    num_inference_steps=steps,
                    guidance_scale=float(cfg.get("guidance_scale", 12)),
                    generator=generator,
                ).images[0]
                path = out_dir / f"sdxl_pass{i}.png"
                current.save(path)
                outputs.append(current)
                saved.append(path)
                print(f"Saved {path}")
            save_grid([content, *outputs], out_dir / "sdxl_grid.png", titles=["content", "pass1", "pass2", "pass3"])
            return saved
        except Exception as exc:  # OOM fallback, same as the notebook loop
            last_err = exc
            print(f"Resolution {resolution} failed: {type(exc).__name__}: {exc}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError(f"All resolutions failed. Last error: {last_err}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run three-pass SDXL style transfer")
    parser.add_argument("--config", required=True)
    parser.add_argument("--content", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.content:
        cfg["content_path"] = args.content
    run(cfg)


if __name__ == "__main__":
    main()
