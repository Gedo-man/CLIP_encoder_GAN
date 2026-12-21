"""Spherical linear interpolation for embedding and latent vectors."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def slerp(a: torch.Tensor, b: torch.Tensor, t: float, eps: float = 1e-6) -> torch.Tensor:
    """SLERP between batches of vectors.

    ``a`` and ``b`` are shaped ``[B, D]`` or ``[D]``. ``t`` is in ``[0, 1]``.
    Nearly colinear pairs fall back to linear interpolation.
    """
    squeeze = False
    if a.dim() == 1:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
        squeeze = True

    a_n = F.normalize(a, dim=-1)
    b_n = F.normalize(b, dim=-1)
    dot = (a_n * b_n).sum(dim=-1).clamp(-1.0 + eps, 1.0 - eps)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    t = float(t)
    small = so.abs() < 1e-6
    coeff1 = torch.where(small, torch.full_like(so, 1.0 - t), torch.sin((1.0 - t) * omega) / so)
    coeff2 = torch.where(small, torch.full_like(so, t), torch.sin(t * omega) / so)
    mixed = coeff1.unsqueeze(-1) * a + coeff2.unsqueeze(-1) * b
    return mixed.squeeze(0) if squeeze else mixed


def lerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    return (1.0 - float(t)) * a + float(t) * b
