"""VQ compressor and CLIP-conditioned latent UNet from the unfinished morph notebook."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 128, zdim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(base, base * 2, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(base * 4, zdim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, out_ch: int = 3, base: int = 128, zdim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(zdim, base * 4, 3, 1, 1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(base * 4, base * 2, 3, 1, 1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(base * 2, base, 3, 1, 1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(base, out_ch, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class VectorQuantizer(nn.Module):
    def __init__(self, num_codes: int = 1024, code_dim: int = 256, beta: float = 0.25) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_codes, code_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / num_codes, 1.0 / num_codes)
        self.beta = beta

    def forward(self, z: torch.Tensor):
        b, c, h, w = z.shape
        flat = z.permute(0, 2, 3, 1).contiguous().view(-1, c)
        emb = self.embedding.weight
        dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ emb.t() + emb.pow(2).sum(1).unsqueeze(0)
        idx = dist.argmin(1)
        quant = emb[idx].view(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        q_loss = F.mse_loss(quant, z.detach())
        e_loss = F.mse_loss(quant.detach(), z)
        loss = q_loss + self.beta * e_loss
        quant = z + (quant - z).detach()
        return quant, loss, idx.view(b, h, w)


class SmallResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1), nn.GroupNorm(8, channels), nn.SiLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x)


class LatentUNetCond(nn.Module):
    def __init__(self, in_ch: int = 256, base: int = 128, cond_dim: int = 512) -> None:
        super().__init__()
        self.inc = nn.Conv2d(in_ch, base, 3, 1, 1)
        self.down1 = nn.Conv2d(base, base * 2, 4, 2, 1)
        self.down2 = nn.Conv2d(base * 2, base * 4, 4, 2, 1)
        self.mid = nn.Sequential(SmallResBlock(base * 4), SmallResBlock(base * 4))
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.out = nn.Conv2d(base, in_ch, 3, 1, 1)
        self.cond_proj = nn.Sequential(nn.Linear(cond_dim, base * 4 * 2), nn.SiLU())

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x1 = F.silu(self.inc(x))
        x2 = F.silu(self.down1(x1))
        x3 = F.silu(self.down2(x2))
        gamma_beta = self.cond_proj(cond)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = gamma.view(-1, x3.size(1), 1, 1)
        beta = beta.view(-1, x3.size(1), 1, 1)
        mid = self.mid(x3)
        mid = mid * (1 + gamma) + beta
        u2 = F.silu(self.up2(mid) + x2)
        u1 = F.silu(self.up1(u2) + x1)
        return self.out(u1)
