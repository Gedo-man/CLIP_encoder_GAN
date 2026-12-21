"""Train the VQ compressor and CLIP-conditioned latent diffusion model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from clip_encoder_gan.config import load_config
from clip_encoder_gan.device import get_device, seed_everything
from clip_encoder_gan.morph.clip_encoder import CLIPImageEncoder
from clip_encoder_gan.morph.data import ImageCaptionDataset, download_coco_val, split_meta
from clip_encoder_gan.morph.vq_ldm import Decoder, Encoder, LatentUNetCond, VectorQuantizer
from clip_encoder_gan.slerp import slerp


class LatentFiles(Dataset):
    def __init__(self, index_file: Path) -> None:
        self.files = [line.strip() for line in index_file.read_text().splitlines() if line.strip()]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        payload = torch.load(self.files[idx], map_location="cpu")
        return payload["quant"].float(), self.files[idx]


def train(cfg: dict) -> dict:
    device = get_device()
    seed_everything(int(cfg.get("seed", 42)))
    root = Path(cfg["data_root"])
    ckpt_dir = Path(cfg["checkpoint_dir"])
    latent_dir = Path(cfg["latent_dir"])
    out_dir = Path(cfg["output_dir"])
    for path in (root, ckpt_dir, latent_dir, out_dir):
        path.mkdir(parents=True, exist_ok=True)

    meta = download_coco_val(root, max_items=int(cfg.get("max_items", 20000)), animals_only=True)
    train_meta, val_meta = split_meta(meta, float(cfg.get("val_split", 0.05)), int(cfg.get("seed", 42)))
    image_root = root / "data" / "val2017"
    img_size = int(cfg["img_size"])
    train_loader = DataLoader(
        ImageCaptionDataset(train_meta, image_root, size=img_size),
        batch_size=int(cfg["compressor_bs"]),
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 2)),
    )

    enc = Encoder(zdim=int(cfg["vq_dim"])).to(device)
    vq = VectorQuantizer(num_codes=int(cfg["vq_codes"]), code_dim=int(cfg["vq_dim"])).to(device)
    dec = Decoder(zdim=int(cfg["vq_dim"])).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(vq.parameters()) + list(dec.parameters()), lr=float(cfg["compressor_lr"]))
    recon_crit = nn.L1Loss()
    ckpt_comp = ckpt_dir / "compressor.pt"
    start = 0
    if cfg.get("resume", True) and ckpt_comp.exists():
        ck = torch.load(ckpt_comp, map_location=device)
        enc.load_state_dict(ck["enc"])
        vq.load_state_dict(ck["vq"])
        dec.load_state_dict(ck["dec"])
        opt.load_state_dict(ck["opt"])
        start = int(ck.get("epoch", 0)) + 1

    comp_hist = []
    for epoch in range(start, int(cfg["compressor_epochs"])):
        enc.train(); vq.train(); dec.train()
        total = 0.0
        for images, _ in tqdm(train_loader, desc=f"Comp {epoch}"):
            images = images.to(device)
            quant, vq_loss, _ = vq(enc(images))
            recon = dec(quant)
            loss = recon_crit(recon, images) + vq_loss
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        avg = total / max(len(train_loader), 1)
        torch.save({"enc": enc.state_dict(), "vq": vq.state_dict(), "dec": dec.state_dict(), "opt": opt.state_dict(), "epoch": epoch}, ckpt_comp)
        comp_hist.append(avg)
        print(f"[Compressor] epoch {epoch} avg_loss {avg:.4f}")

    enc.eval(); vq.eval(); dec.eval()
    quant_dir = latent_dir / "quant"
    quant_dir.mkdir(parents=True, exist_ok=True)
    index = []
    count = 0
    encode_loader = DataLoader(
        ImageCaptionDataset(train_meta, image_root, size=img_size),
        batch_size=int(cfg["compressor_bs"]),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 2)),
    )
    with torch.no_grad():
        for images, captions in tqdm(encode_loader, desc="Encode latents"):
            images = images.to(device)
            quant, _, idx = vq(enc(images))
            for b in range(quant.size(0)):
                path = quant_dir / f"latent_{count:07d}.pt"
                torch.save({"quant": quant[b].cpu(), "idx": idx[b].cpu(), "caption": captions[b]}, path)
                index.append(str(path))
                count += 1
    (latent_dir / "index.txt").write_text("\n".join(index))

    clip = CLIPImageEncoder(device, input_range="minus1_1")
    latent_loader = DataLoader(LatentFiles(latent_dir / "index.txt"), batch_size=min(int(cfg["ldm_bs"]), max(count, 1)), shuffle=True)
    ldm = LatentUNetCond(in_ch=int(cfg["vq_dim"])).to(device)
    opt_ldm = torch.optim.Adam(ldm.parameters(), lr=float(cfg["ldm_lr"]))
    timesteps = int(cfg["ldm_timesteps"])
    betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
    alphas = 1 - betas
    alpha_cum = torch.cumprod(alphas, dim=0)
    ckpt_ldm = ckpt_dir / "ldm.pt"
    ldm_start = 0
    if cfg.get("resume", True) and ckpt_ldm.exists():
        ck = torch.load(ckpt_ldm, map_location=device)
        ldm.load_state_dict(ck["model"])
        opt_ldm.load_state_dict(ck["opt"])
        ldm_start = int(ck.get("epoch", 0)) + 1

    ldm_hist = []
    dec.eval()
    for epoch in range(ldm_start, int(cfg["ldm_epochs"])):
        ldm.train()
        running = 0.0
        for quant, _ in tqdm(latent_loader, desc=f"LDM {epoch}"):
            quant = quant.to(device)
            with torch.no_grad():
                recon_img = dec(quant)
                cond = clip(recon_img)
            t = torch.randint(0, timesteps, (quant.size(0),), device=device)
            a = alpha_cum[t].view(-1, 1, 1, 1)
            noise = torch.randn_like(quant)
            noisy = torch.sqrt(a) * quant + torch.sqrt(1 - a) * noise
            pred = ldm(noisy, cond)
            loss = F.mse_loss(pred, noise)
            opt_ldm.zero_grad(); loss.backward(); opt_ldm.step()
            running += loss.item()
        avg = running / max(len(latent_loader), 1)
        torch.save({"model": ldm.state_dict(), "opt": opt_ldm.state_dict(), "epoch": epoch}, ckpt_ldm)
        ldm_hist.append(avg)
        print(f"[LDM] ep{epoch} loss {avg:.4f}")

    # DDPM sample with CLIP condition from the first training caption image embedding of zeros fallback
    ldm.eval()
    n = int(cfg.get("sample_n", 4))
    latent_h = img_size // int(cfg.get("latent_downsample", 8))
    x = torch.randn(n, int(cfg["vq_dim"]), latent_h, latent_h, device=device)
    cond = torch.zeros(n, 512, device=device)
    skip = max(1, timesteps // int(cfg.get("sample_steps", 50)))
    with torch.no_grad():
        for t_idx in reversed(range(0, timesteps, skip)):
            t = torch.full((n,), t_idx, device=device, dtype=torch.long)
            pred = ldm(x, cond)
            alpha = alphas[t][:, None, None, None]
            alpha_hat = alpha_cum[t][:, None, None, None]
            beta = betas[t][:, None, None, None]
            noise = torch.randn_like(x) if t_idx > 0 else torch.zeros_like(x)
            x = (1 / torch.sqrt(alpha)) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * pred) + torch.sqrt(beta) * noise
        recons = dec(x)
    from torchvision.utils import save_image
    save_image((recons.clamp(-1, 1) + 1) / 2, out_dir / "ldm_samples.png", nrow=n)

    if len(index) >= 2:
        a = torch.load(index[0], map_location=device)["quant"].float().view(1, -1)
        b = torch.load(index[1], map_location=device)["quant"].float().view(1, -1)
        mixed = slerp(a, b, 0.5).view(1, int(cfg["vq_dim"]), latent_h, latent_h)
        with torch.no_grad():
            blended = dec(mixed)
        save_image((blended.clamp(-1, 1) + 1) / 2, out_dir / "latent_blend.png")

    metrics = {"compressor": comp_hist, "ldm": ldm_hist, "n_latents": count, "device": str(device), "val_size": len(val_meta)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train VQ compressor and latent diffusion")
    parser.add_argument("--config", required=True)
    parser.add_argument("--compressor-epochs", type=int, default=None)
    parser.add_argument("--ldm-epochs", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.compressor_epochs is not None:
        cfg["compressor_epochs"] = args.compressor_epochs
    if args.ldm_epochs is not None:
        cfg["ldm_epochs"] = args.ldm_epochs
    train(cfg)


if __name__ == "__main__":
    main()
