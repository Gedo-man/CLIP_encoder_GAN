"""CLIP embedding decoders used by the reconstruction experiments."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))


class ImageDecoder(nn.Module):
    """512-d CLIP embedding -> 64x64 RGB in [-1, 1]."""

    def __init__(self, embed_dim: int = 512) -> None:
        super().__init__()
        self.init_size = 4
        self.dim = 256
        self.fc = nn.Linear(embed_dim, self.dim * self.init_size * self.init_size)
        self.blocks = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(self.dim, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            ResBlock(256),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            ResBlock(128),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            ResBlock(64),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            ResBlock(32),
            nn.Conv2d(32, 3, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = x.view(-1, self.dim, self.init_size, self.init_size)
        return self.blocks(x)


class ContextDecoder(nn.Module):
    """512-d CLIP embedding -> 96x96 RGB. Output is unconstrained, matching the STL-10 MSE run."""

    def __init__(self, embed_dim: int = 512) -> None:
        super().__init__()
        self.init_h = 6
        self.dim = 256
        self.fc = nn.Linear(embed_dim, self.dim * self.init_h * self.init_h)
        self.blocks = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(32, 16, 3, 1, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Conv2d(16, 3, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = x.view(-1, self.dim, self.init_h, self.init_h)
        return self.blocks(x)


class VGGPerceptualLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        self.slice1 = nn.Sequential(*[vgg[x] for x in range(4)]).eval()
        self.slice2 = nn.Sequential(*[vgg[x] for x in range(4, 9)]).eval()
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = (pred + 1) * 0.5
        target = (target + 1) * 0.5
        mean = torch.tensor([0.485, 0.456, 0.406], device=pred.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=pred.device).view(1, 3, 1, 1)
        pred = (pred - mean) / std
        target = (target - mean) / std
        pred_f1 = self.slice1(pred)
        pred_f2 = self.slice2(pred_f1)
        tgt_f1 = self.slice1(target)
        tgt_f2 = self.slice2(tgt_f1)
        return nn.functional.l1_loss(pred_f1, tgt_f1) + nn.functional.l1_loss(pred_f2, tgt_f2)
