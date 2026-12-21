"""Train CLIP-conditioned STL-10 diffusion and write SLERP blends."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

from clip_encoder_gan.config import load_config
from clip_encoder_gan.device import get_device, seed_everything
from clip_encoder_gan.morph.clip_encoder import CLIPImageEncoder
from clip_encoder_gan.morph.data import stl10_loader
from clip_encoder_gan.morph.diffusion import DiffusionScheduler, SimpleUNet, sample
from clip_encoder_gan.slerp import slerp


def train(cfg: dict) -> dict:
    device = get_device()
    seed_everything(int(cfg.get("seed", 42)))
    out_dir = Path(cfg["output_dir"])
    ckpt_dir = Path(cfg["checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    loader, dataset = stl10_loader(
        Path(cfg["data_root"]),
        batch_size=int(cfg["batch_size"]),
        img_size=int(cfg["img_size"]),
        normalize="minus1_1",
        download=bool(cfg.get("download", True)),
        num_workers=int(cfg.get("num_workers", 2)),
    )
    encoder = CLIPImageEncoder(device, input_range="minus1_1")
    model = SimpleUNet(clip_emb_dim=int(cfg["embed_dim"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
    mse = nn.MSELoss()
    diffusion = DiffusionScheduler(timesteps=int(cfg["timesteps"]), device=device)
    use_amp = bool(cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)
    history = []

    ckpt_path = ckpt_dir / "unet.pt"
    start = 0
    if cfg.get("resume", True) and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = int(ck.get("epoch", 0)) + 1

    for epoch in range(start, int(cfg["epochs"])):
        model.train()
        total = 0.0
        for i, (images, _) in enumerate(loader):
            images = images.to(device)
            t = diffusion.sample_timesteps(images.shape[0])
            noisy, noise = diffusion.noise_images(images, t)
            clip_emb = encoder(images)
            opt.zero_grad()
            with autocast("cuda", enabled=use_amp):
                pred = model(noisy, t, clip_emb)
                loss = mse(noise, pred)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            if i % int(cfg.get("print_every", 50)) == 0:
                print(f"Epoch {epoch + 1} | Batch {i} | Loss: {loss.item():.4f}")
        avg = total / max(len(loader), 1)
        history.append(avg)
        torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict()}, ckpt_path)
        print(f"Epoch {epoch + 1} Avg Loss: {avg:.4f}")

    examples = {}
    for img, label in dataset:
        if int(label) not in examples:
            examples[int(label)] = img
        if len(examples) == 10:
            break
    pairs = [tuple(p) for p in cfg.get("pairs", [(0, 8), (4, 2)])]
    steps = int(cfg.get("blend_steps", 8))
    fig, axes = plt.subplots(len(pairs), steps, figsize=(2.5 * steps, 3 * len(pairs)))
    for row, (c1, c2) in enumerate(pairs):
        e1 = encoder(examples[c1].unsqueeze(0).to(device))
        e2 = encoder(examples[c2].unsqueeze(0).to(device))
        for col, alpha in enumerate(np.linspace(0, 1, steps)):
            mixed = slerp(e1, e2, float(alpha))
            gen = sample(model, diffusion, mixed, int(cfg["img_size"]), device)[0].permute(1, 2, 0).numpy()
            ax = axes[row, col] if len(pairs) > 1 else axes[col]
            ax.imshow(gen)
            ax.axis("off")
    fig.savefig(out_dir / "diffusion_blends.png", bbox_inches="tight")
    plt.close(fig)
    metrics = {"history": history, "final_loss": history[-1] if history else None, "device": str(device)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train CLIP-conditioned diffusion")
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    train(cfg)


if __name__ == "__main__":
    main()
