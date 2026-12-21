"""Gatys-style neural style transfer with VGG19."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torchvision import models, transforms

from clip_encoder_gan.config import load_config
from clip_encoder_gan.device import get_device


LAYERS = {"0": "conv1", "5": "conv2", "10": "conv3", "19": "conv4", "28": "conv5"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_image(path: str | Path, size: int, device: torch.device) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transform(image).unsqueeze(0).to(device)


def get_features(cnn: nn.Module, image: torch.Tensor) -> dict[str, torch.Tensor]:
    features = {}
    x = image
    for name, layer in cnn._modules.items():
        x = layer(x)
        if name in LAYERS:
            features[LAYERS[name]] = x
    return features


def gram_matrix(tensor: torch.Tensor) -> torch.Tensor:
    _, channels, height, width = tensor.size()
    flat = tensor.view(channels, height * width)
    return torch.mm(flat, flat.t())


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(1, 3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)


def run(cfg: dict) -> Path:
    device = get_device(prefer_cuda=bool(cfg.get("prefer_cuda", True)))
    size = int(cfg.get("img_size", 512))
    content = load_image(cfg["content_path"], size, device)
    style = load_image(cfg["style_path"], size, device)
    cnn = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(device).eval()
    generated = content.clone().requires_grad_(True)
    optimizer = optim.LBFGS([generated])
    mse = nn.MSELoss()
    content_features = get_features(cnn, content)
    style_grams = {layer: gram_matrix(feat) for layer, feat in get_features(cnn, style).items()}
    steps = int(cfg.get("steps", 400))
    content_weight = float(cfg.get("content_weight", 1.5))
    style_weight = float(cfg.get("style_weight", 1e8))
    run_steps = [0]

    while run_steps[0] < steps:
        def closure():
            optimizer.zero_grad()
            feats = get_features(cnn, generated)
            content_loss = mse(feats["conv4"], content_features["conv4"])
            style_loss = 0
            for layer, target in style_grams.items():
                style_loss = style_loss + mse(gram_matrix(feats[layer]), target)
            total = content_weight * content_loss + style_weight * style_loss
            total.backward(retain_graph=True)
            run_steps[0] += 1
            if run_steps[0] % 50 == 0:
                print(f"Step {run_steps[0]}/{steps} | Loss: {total.item():.2f}")
            return total

        optimizer.step(closure)

    out_path = Path(cfg["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    transforms.ToPILImage()(denormalize(generated.detach())[0].cpu()).save(out_path)
    print(f"Saved {out_path}")
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run VGG19 neural style transfer")
    parser.add_argument("--config", required=True)
    parser.add_argument("--content", default=None)
    parser.add_argument("--style", default=None)
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.content:
        cfg["content_path"] = args.content
    if args.style:
        cfg["style_path"] = args.style
    if args.steps is not None:
        cfg["steps"] = args.steps
    run(cfg)


if __name__ == "__main__":
    main()
