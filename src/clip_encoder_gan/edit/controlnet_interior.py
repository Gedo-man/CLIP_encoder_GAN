"""Interior restyling with Stable Diffusion 1.5 ControlNet."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from clip_encoder_gan.config import load_config
from clip_encoder_gan.device import get_device
from clip_encoder_gan.edit.maps import canny_map, depth_map, load_deeplab, load_rgb, segmentation_map
from clip_encoder_gan.viz import save_grid


CONTROLNET_IDS = {
    "depth": "lllyasviel/sd-controlnet-depth",
    "canny": "lllyasviel/sd-controlnet-canny",
    "seg": "lllyasviel/sd-controlnet-seg",
}


def _load_midas(device: torch.device, name: str):
    midas = torch.hub.load("intel-isl/MiDaS", name)
    midas.to(device).eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = getattr(transforms, "dpt_transform", getattr(transforms, "small_transform", transforms.default_transform))
    return midas, transform


def generate(cfg: dict) -> Path:
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

    device = get_device()
    image = load_rgb(cfg["input_image"])
    out_size = tuple(cfg.get("map_size", [512, 512]))
    keys = list(cfg.get("controls", ["depth"]))
    maps = []
    midas = transform = deeplab = None
    if "depth" in keys:
        midas, transform = _load_midas(device, cfg.get("midas_model", "DPT_Hybrid"))
        maps.append(depth_map(image, midas, transform, device, out_size))
    if "canny" in keys:
        maps.append(canny_map(image, out_size))
    if "seg" in keys:
        deeplab = load_deeplab(device, cfg.get("deeplab_variant", "resnet50"))
        maps.append(segmentation_map(image, deeplab, device, out_size))

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    controlnets = [ControlNetModel.from_pretrained(CONTROLNET_IDS[k], torch_dtype=dtype) for k in keys]
    control = controlnets[0] if len(controlnets) == 1 else controlnets
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        cfg.get("sd_model", "runwayml/stable-diffusion-v1-5"),
        controlnet=control,
        torch_dtype=dtype,
    )
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    result = pipe(
        prompt=cfg["prompt"],
        image=maps if len(maps) > 1 else maps[0],
        num_inference_steps=int(cfg.get("steps", 20)),
        guidance_scale=float(cfg.get("guidance_scale", 7.5)),
    ).images[0]
    out_path = Path(cfg["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(out_path)
    save_grid([image, *maps, result], out_path.with_name(out_path.stem + "_grid.png"), titles=["input", *keys, "generated"])
    print(f"Saved {out_path}")
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate an interior image with ControlNet")
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", default=None)
    parser.add_argument("--prompt", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.input:
        cfg["input_image"] = args.input
    if args.prompt:
        cfg["prompt"] = args.prompt
    generate(cfg)


if __name__ == "__main__":
    main()
