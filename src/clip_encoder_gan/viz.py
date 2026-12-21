"""Image conversion and grid plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def tensor_to_unit(image: torch.Tensor, value_range: str) -> torch.Tensor:
    x = image.detach().cpu()
    if value_range == "minus1_1":
        x = (x + 1.0) / 2.0
    elif value_range == "stl10":
        raise ValueError("Pass denormalized tensors for stl10 range")
    return x.clamp(0.0, 1.0)


def save_chw_image(image: torch.Tensor, path: Path, value_range: str = "minus1_1") -> None:
    x = tensor_to_unit(image, value_range)
    arr = (x.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def save_grid(images: list[np.ndarray], path: Path, titles: list[str] | None = None, nrow: int | None = None) -> None:
    n = len(images)
    cols = nrow or n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes_list = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes_list):
        ax.axis("off")
        if i < n:
            ax.imshow(images[i])
            if titles and i < len(titles):
                ax.set_title(titles[i])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
