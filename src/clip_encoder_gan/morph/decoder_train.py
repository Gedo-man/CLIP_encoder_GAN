"""Train CLIP embedding decoders on synthetic shapes or STL-10."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from clip_encoder_gan.config import load_config
from clip_encoder_gan.device import get_device, seed_everything
from clip_encoder_gan.morph.clip_encoder import CLIPImageEncoder
from clip_encoder_gan.morph.data import STL10_STATS, SyntheticShapes, stl10_loader
from clip_encoder_gan.morph.decoder import ContextDecoder, ImageDecoder, VGGPerceptualLoss
from clip_encoder_gan.slerp import lerp, slerp


STL10_CLASSES = {
    0: "airplane",
    1: "bird",
    2: "car",
    3: "cat",
    4: "deer",
    5: "dog",
    6: "horse",
    7: "monkey",
    8: "ship",
    9: "truck",
}


def _save_blend_row(images: list[np.ndarray], path: Path, titles: list[str]) -> None:
    fig, axes = plt.subplots(1, len(images), figsize=(3 * len(images), 3))
    for ax, img, title in zip(np.atleast_1d(axes), images, titles):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title)
        ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def train_synthetic(cfg: dict) -> dict:
    device = get_device()
    seed_everything(int(cfg.get("seed", 42)))
    dataset = SyntheticShapes(size=int(cfg["img_size"]), num_samples=int(cfg["num_samples"]), seed=int(cfg.get("seed", 42)))
    loader = DataLoader(dataset, batch_size=int(cfg["batch_size"]), shuffle=True)
    encoder = CLIPImageEncoder(device, input_range="minus1_1")
    decoder = ImageDecoder(embed_dim=int(cfg["embed_dim"])).to(device)
    opt = optim.AdamW(decoder.parameters(), lr=float(cfg["lr"]))
    pixel = nn.L1Loss()
    perceptual = VGGPerceptualLoss().to(device)
    history = []
    decoder.train()
    for epoch in range(int(cfg["epochs"])):
        total = 0.0
        for images in loader:
            images = images.to(device)
            embeddings = encoder(images)
            recon = decoder(embeddings)
            loss = pixel(recon, images) + 0.5 * perceptual(recon, images)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        avg = total / max(len(loader), 1)
        history.append(avg)
        print(f"Epoch [{epoch + 1}/{cfg['epochs']}] Loss: {avg:.4f}")

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(decoder.state_dict(), out_dir / "decoder.pt")

    decoder.eval()
    vis_ds = SyntheticShapes(size=int(cfg["img_size"]), num_samples=2, seed=0)
    img1 = vis_ds[0].unsqueeze(0).to(device)
    img2 = vis_ds[1].unsqueeze(0).to(device)
    frames = []
    titles = []
    with torch.no_grad():
        e1, e2 = encoder(img1), encoder(img2)
        for alpha in np.linspace(0, 1, int(cfg.get("blend_steps", 5))):
            mixed = lerp(e1, e2, float(alpha))
            mixed = mixed / mixed.norm(dim=-1, keepdim=True)
            recon = decoder(mixed)[0]
            frames.append(((recon.cpu().permute(1, 2, 0).numpy() + 1) / 2.0))
            titles.append(f"{alpha:.1f}")
    _save_blend_row(frames, out_dir / "synthetic_blend.png", titles)
    metrics = {"final_loss": history[-1] if history else None, "history": history, "device": str(device)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def train_stl10(cfg: dict) -> dict:
    device = get_device()
    seed_everything(int(cfg.get("seed", 42)))
    loader, dataset = stl10_loader(
        Path(cfg["data_root"]),
        batch_size=int(cfg["batch_size"]),
        img_size=int(cfg["img_size"]),
        normalize="stl10",
        download=bool(cfg.get("download", True)),
        num_workers=int(cfg.get("num_workers", 2)),
    )
    encoder = CLIPImageEncoder(device, input_range="stl10", stl10_stats=STL10_STATS)
    decoder = ContextDecoder(embed_dim=int(cfg["embed_dim"])).to(device)
    opt = optim.Adam(decoder.parameters(), lr=float(cfg["lr"]))
    criterion = nn.MSELoss()
    history = []
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(int(cfg["epochs"])):
        decoder.train()
        total = 0.0
        for images, _ in loader:
            images = images.to(device)
            recon = decoder(encoder(images))
            loss = criterion(recon, images)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        avg = total / max(len(loader), 1)
        history.append(avg)
        torch.save(decoder.state_dict(), out_dir / f"decoder_epoch_{epoch + 1}.pt")
        print(f"=== Epoch {epoch + 1} Complete. Avg Loss: {avg:.4f} ===")

    decoder.eval()
    examples = {}
    for img, label in dataset:
        if int(label) not in examples:
            examples[int(label)] = img
        if len(examples) == 10:
            break
    pairs = [tuple(p) for p in cfg.get("pairs", [(0, 8), (4, 2), (1, 0), (6, 9)])]
    steps = int(cfg.get("blend_steps", 10))
    mean = torch.tensor(STL10_STATS[0]).view(1, 3, 1, 1)
    std = torch.tensor(STL10_STATS[1]).view(1, 3, 1, 1)
    fig, axes = plt.subplots(len(pairs), steps, figsize=(2 * steps, 2.5 * len(pairs)))
    with torch.no_grad():
        for row, (c1, c2) in enumerate(pairs):
            img1 = examples[c1].unsqueeze(0).to(device)
            img2 = examples[c2].unsqueeze(0).to(device)
            e1, e2 = encoder(img1), encoder(img2)
            for col, alpha in enumerate(np.linspace(0, 1, steps)):
                recon = decoder(slerp(e1, e2, float(alpha)))
                viz = (recon.cpu() * std + mean).clamp(0, 1).squeeze().permute(1, 2, 0).numpy()
                ax = axes[row, col] if len(pairs) > 1 else axes[col]
                ax.imshow(viz)
                ax.axis("off")
                if col == 0:
                    ax.set_title(STL10_CLASSES[c1])
                if col == steps - 1:
                    ax.set_title(STL10_CLASSES[c2])
    fig.savefig(out_dir / "stl10_blends.png", bbox_inches="tight")
    plt.close(fig)
    metrics = {"final_loss": history[-1] if history else None, "history": history, "device": str(device)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a CLIP embedding decoder")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", choices=["synthetic", "stl10"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.dataset:
        cfg["dataset"] = args.dataset
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    dataset = cfg.get("dataset", "synthetic")
    if dataset == "synthetic":
        train_synthetic(cfg)
    elif dataset == "stl10":
        train_stl10(cfg)
    else:
        raise ValueError(dataset)


if __name__ == "__main__":
    main()
