"""Frozen OpenCLIP image encoder with explicit input-range handling."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
STL10_MEAN = (0.4467, 0.4398, 0.4066)
STL10_STD = (0.2603, 0.2566, 0.2713)


class CLIPImageEncoder(nn.Module):
    """Encode images to L2-normalized CLIP embeddings.

    ``input_range``:
      - ``minus1_1``: GAN / diffusion / VAE tensors
      - ``zero1``: tensors already in ``[0, 1]``
      - ``stl10``: STL-10 normalized tensors
    """

    def __init__(
        self,
        device: torch.device,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        input_range: str = "minus1_1",
        stl10_stats: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    ) -> None:
        super().__init__()
        try:
            import open_clip
        except ImportError as exc:
            raise ImportError("Install open_clip_torch to use CLIPImageEncoder") from exc

        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        model.eval()
        self.model = model.to(device)
        self.input_range = input_range
        self.register_buffer("clip_mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor(CLIP_STD).view(1, 3, 1, 1))
        mean, std = stl10_stats or (STL10_MEAN, STL10_STD)
        self.register_buffer("stl10_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("stl10_std", torch.tensor(std).view(1, 3, 1, 1))
        for param in self.model.parameters():
            param.requires_grad = False

    def _to_zero_one(self, images: torch.Tensor) -> torch.Tensor:
        if self.input_range == "minus1_1":
            x = (images + 1.0) * 0.5
        elif self.input_range == "stl10":
            x = images * self.stl10_std.to(images.device) + self.stl10_mean.to(images.device)
        elif self.input_range == "zero1":
            x = images
        else:
            raise ValueError(f"Unknown input_range {self.input_range}")
        return x.clamp(0.0, 1.0)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self._to_zero_one(images)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - self.clip_mean.to(x.device)) / self.clip_std.to(x.device)
        feats = self.model.encode_image(x).float()
        return feats / (feats.norm(dim=-1, keepdim=True) + 1e-6)
