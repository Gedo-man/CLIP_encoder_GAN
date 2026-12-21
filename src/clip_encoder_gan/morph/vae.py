"""Tiny convolutional VAE and latent blend helpers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from clip_encoder_gan.slerp import slerp


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TinyVAE(nn.Module):
    def __init__(self, latent: int = 256, base: int = 64) -> None:
        super().__init__()
        self.latent = latent
        self.enc = nn.Sequential(
            nn.Conv2d(3, base, 4, 2, 1),
            nn.SiLU(),
            ResBlock(base),
            nn.Conv2d(base, base * 2, 4, 2, 1),
            nn.SiLU(),
            ResBlock(base * 2),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1),
            nn.SiLU(),
            ResBlock(base * 4),
            nn.Conv2d(base * 4, base * 8, 4, 2, 1),
            nn.SiLU(),
            ResBlock(base * 8),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(base * 8, latent * 2, 1),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(latent, base * 8, 16, 1, 0),
            nn.SiLU(),
            ResBlock(base * 8),
            nn.ConvTranspose2d(base * 8, base * 4, 4, 2, 1),
            nn.SiLU(),
            ResBlock(base * 4),
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1),
            nn.SiLU(),
            ResBlock(base * 2),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1),
            nn.SiLU(),
            ResBlock(base),
            nn.ConvTranspose2d(base, 3, 4, 2, 1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, logvar = self.enc(x).chunk(2, dim=1)
        return mean, logvar

    def reparam(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mean + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 2:
            z = z.view(z.size(0), z.size(1), 1, 1)
        return torch.tanh(self.dec(z))

    def forward(self, x: torch.Tensor):
        mean, logvar = self.encode(x)
        z = self.reparam(mean, logvar)
        recon = self.decode(z)
        kl = 0.5 * torch.sum(torch.exp(logvar) + mean**2 - 1 - logvar, dim=[1, 2, 3])
        return recon, mean, logvar, kl


def vae_loss(recon: torch.Tensor, target: torch.Tensor, kl: torch.Tensor, beta: float = 1.0):
    recon_loss = F.mse_loss(recon, target)
    kl_loss = kl.mean()
    return recon_loss + beta * kl_loss, recon_loss, kl_loss


@torch.no_grad()
def encode_mean(vae: TinyVAE, image: torch.Tensor, device: torch.device) -> torch.Tensor:
    vae.eval()
    if image.dim() == 3:
        image = image.unsqueeze(0)
    mean, _ = vae.encode(image.to(device))
    return mean.view(mean.size(0), -1)


@torch.no_grad()
def blend(vae: TinyVAE, img_a: torch.Tensor, img_b: torch.Tensor, alpha: float, device: torch.device, use_slerp: bool = False) -> torch.Tensor:
    za = encode_mean(vae, img_a, device)
    zb = encode_mean(vae, img_b, device)
    z = slerp(za, zb, alpha) if use_slerp else (alpha * za + (1.0 - alpha) * zb)
    return vae.decode(z)
