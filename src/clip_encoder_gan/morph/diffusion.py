"""CLIP-conditioned pixel-space DDPM components."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionScheduler:
    def __init__(self, timesteps: int = 500, start: float = 0.0001, end: float = 0.02, device: str | torch.device = "cpu"):
        self.timesteps = timesteps
        self.device = device
        self.betas = torch.linspace(start, end, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_hat = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_hat = torch.sqrt(self.alpha_hat)
        self.sqrt_one_minus_alpha_hat = torch.sqrt(1.0 - self.alpha_hat)

    def noise_images(self, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sqrt_a = self.sqrt_alpha_hat[t][:, None, None, None]
        sqrt_om = self.sqrt_one_minus_alpha_hat[t][:, None, None, None]
        noise = torch.randn_like(x)
        return sqrt_a * x + sqrt_om * noise, noise

    def sample_timesteps(self, n: int) -> torch.Tensor:
        return torch.randint(0, self.timesteps, (n,), device=self.device)


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        scale = math.log(10000) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=time.device) * -scale)
        emb = time[:, None] * freqs[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Block(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int) -> None:
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.bn1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))[(...,) + (None,) * 2]
        h = h + time_emb
        h = self.bn2(self.relu(self.conv2(h)))
        return h + self.skip(x)


class SimpleUNet(nn.Module):
    def __init__(self, clip_emb_dim: int = 512, time_emb_dim: int = 128) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU(),
        )
        self.clip_proj = nn.Sequential(nn.Linear(clip_emb_dim, time_emb_dim), nn.ReLU())
        self.inc = Block(3, 64, time_emb_dim)
        self.down1 = Block(64, 128, time_emb_dim)
        self.down2 = Block(128, 256, time_emb_dim)
        self.pool = nn.MaxPool2d(2)
        self.bot1 = Block(256, 256, time_emb_dim)
        self.bot2 = Block(256, 256, time_emb_dim)
        self.up1 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.up_block1 = Block(128 + 256, 128, time_emb_dim)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.up_block2 = Block(64 + 128, 64, time_emb_dim)
        self.up3 = nn.ConvTranspose2d(64, 64, 2, 2)
        self.up_block3 = Block(64 + 64, 64, time_emb_dim)
        self.outc = nn.Conv2d(64, 3, 1)

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, clip_emb: torch.Tensor) -> torch.Tensor:
        t = self.time_mlp(timestep) + self.clip_proj(clip_emb)
        x1 = self.inc(x, t)
        x2 = self.down1(self.pool(x1), t)
        x3 = self.down2(self.pool(x2), t)
        x4 = self.pool(x3)
        x4 = self.bot2(self.bot1(x4, t), t)
        x = self.up_block1(torch.cat([self.up1(x4), x3], dim=1), t)
        x = self.up_block2(torch.cat([self.up2(x), x2], dim=1), t)
        x = self.up_block3(torch.cat([self.up3(x), x1], dim=1), t)
        return self.outc(x)


@torch.no_grad()
def sample(model: SimpleUNet, diffusion: DiffusionScheduler, clip_emb: torch.Tensor, img_size: int, device: torch.device) -> torch.Tensor:
    model.eval()
    n = clip_emb.shape[0]
    x = torch.randn((n, 3, img_size, img_size), device=device)
    for i in reversed(range(0, diffusion.timesteps)):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        predicted = model(x, t, clip_emb)
        alpha = diffusion.alphas[t][:, None, None, None]
        alpha_hat = diffusion.alpha_hat[t][:, None, None, None]
        beta = diffusion.betas[t][:, None, None, None]
        noise = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
        x = (1 / torch.sqrt(alpha)) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted) + torch.sqrt(beta) * noise
    return ((x.clamp(-1, 1) + 1) / 2).cpu()
