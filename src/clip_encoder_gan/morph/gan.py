"""CLIP-conditioned generator and DCGAN-style discriminator."""

from __future__ import annotations

import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, embed_dim: int = 512, init_h: int = 6, dim: int = 256) -> None:
        super().__init__()
        self.init_h = init_h
        self.dim = dim
        self.fc = nn.Linear(embed_dim, dim * init_h * init_h)
        self.blocks = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(dim, dim // 2, 3, 1, 1),
            nn.BatchNorm2d(dim // 2),
            nn.LeakyReLU(0.2, True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(dim // 2, dim // 4, 3, 1, 1),
            nn.BatchNorm2d(dim // 4),
            nn.LeakyReLU(0.2, True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(dim // 4, dim // 8, 3, 1, 1),
            nn.BatchNorm2d(dim // 8),
            nn.LeakyReLU(0.2, True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(dim // 8, dim // 16, 3, 1, 1),
            nn.BatchNorm2d(dim // 16),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(dim // 16, 3, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = x.view(x.size(0), self.dim, self.init_h, self.init_h)
        return self.blocks(x)


class Discriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        def block(in_c: int, out_c: int, bn: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(in_c, out_c, 4, 2, 1), nn.LeakyReLU(0.2, True)]
            if bn:
                layers.append(nn.BatchNorm2d(out_c))
            return layers

        self.model = nn.Sequential(
            *block(3, 32, bn=False),
            *block(32, 64),
            *block(64, 128),
            *block(128, 256),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
