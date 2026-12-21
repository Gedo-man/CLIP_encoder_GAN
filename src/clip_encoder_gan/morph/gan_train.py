"""Train the CLIP-conditioned reconstruction GAN on STL-10."""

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
from clip_encoder_gan.morph.gan import Discriminator, Generator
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
    generator = Generator(embed_dim=int(cfg["embed_dim"])).to(device)
    discriminator = Discriminator().to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=float(cfg["lr_g"]), betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=float(cfg["lr_d"]), betas=(0.5, 0.999))
    adv = nn.BCEWithLogitsLoss()
    recon = nn.L1Loss()
    use_amp = bool(cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)
    recon_weight = float(cfg.get("recon_weight", 100.0))
    grad_clip = cfg.get("grad_clip", 1.0)

    start_epoch = 0
    g_path, d_path = ckpt_dir / "generator.pt", ckpt_dir / "discriminator.pt"
    if cfg.get("resume", True) and g_path.exists() and d_path.exists():
        g_ck = torch.load(g_path, map_location=device)
        d_ck = torch.load(d_path, map_location=device)
        generator.load_state_dict(g_ck["model"])
        discriminator.load_state_dict(d_ck["model"])
        opt_g.load_state_dict(g_ck["opt"])
        opt_d.load_state_dict(d_ck["opt"])
        start_epoch = int(g_ck.get("epoch", 0)) + 1
        print(f"Resumed from epoch {start_epoch}")

    history = []
    for epoch in range(start_epoch, int(cfg["epochs"])):
        generator.train()
        discriminator.train()
        last = {}
        for i, (real, _) in enumerate(loader):
            real = real.to(device)
            bs = real.size(0)
            valid = torch.ones(bs, 1, device=device)
            fake_lbl = torch.zeros(bs, 1, device=device)
            embeddings = encoder(real)

            opt_d.zero_grad()
            with autocast("cuda", enabled=use_amp):
                fake = generator(embeddings)
                d_loss = 0.5 * (
                    adv(discriminator(real), valid) + adv(discriminator(fake.detach()), fake_lbl)
                )
            scaler.scale(d_loss).backward()
            if grad_clip is not None:
                scaler.unscale_(opt_d)
                nn.utils.clip_grad_norm_(discriminator.parameters(), float(grad_clip))
            scaler.step(opt_d)
            scaler.update()

            opt_g.zero_grad()
            with autocast("cuda", enabled=use_amp):
                fake = generator(embeddings)
                g_adv = adv(discriminator(fake), valid)
                g_rec = recon(fake, real)
                g_loss = g_adv + recon_weight * g_rec
            scaler.scale(g_loss).backward()
            if grad_clip is not None:
                scaler.unscale_(opt_g)
                nn.utils.clip_grad_norm_(generator.parameters(), float(grad_clip))
            scaler.step(opt_g)
            scaler.update()
            last = {"d": float(d_loss.item()), "g_adv": float(g_adv.item()), "g_rec": float(g_rec.item())}
            if i % int(cfg.get("print_every", 50)) == 0:
                print(f"[Epoch {epoch + 1}/{cfg['epochs']}] Batch {i}/{len(loader)} D={last['d']:.4f} G_adv={last['g_adv']:.4f} G_rec={last['g_rec']:.4f}")

        torch.save({"epoch": epoch, "model": generator.state_dict(), "opt": opt_g.state_dict()}, g_path)
        torch.save({"epoch": epoch, "model": discriminator.state_dict(), "opt": opt_d.state_dict()}, d_path)
        history.append(last)
        print(f"Epoch {epoch + 1} done: {last}")

    generator.eval()
    examples = {}
    for img, label in dataset:
        if int(label) not in examples:
            examples[int(label)] = img
        if len(examples) == 10:
            break
    pairs = [tuple(p) for p in cfg.get("pairs", [(0, 8), (4, 2), (1, 0), (6, 9)])]
    steps = int(cfg.get("blend_steps", 10))
    fig, axes = plt.subplots(len(pairs), steps, figsize=(3 * steps, 3 * len(pairs)))
    with torch.no_grad():
        for r, (c1, c2) in enumerate(pairs):
            e1 = encoder(examples[c1].unsqueeze(0).to(device))
            e2 = encoder(examples[c2].unsqueeze(0).to(device))
            for col, alpha in enumerate(np.linspace(0, 1, steps)):
                out = generator(slerp(e1, e2, float(alpha)))[0]
                img = ((out.clamp(-1, 1) + 1) / 2).cpu().permute(1, 2, 0).numpy()
                ax = axes[r, col] if len(pairs) > 1 else axes[col]
                ax.imshow(img)
                ax.axis("off")
    fig.savefig(out_dir / "blends.png", bbox_inches="tight")
    plt.close(fig)
    metrics = {"history": history, "device": str(device), "final": history[-1] if history else None}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train CLIP-conditioned GAN")
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    train(cfg)


if __name__ == "__main__":
    main()
