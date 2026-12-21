import torch

from clip_encoder_gan.slerp import lerp, slerp


def test_slerp_endpoints():
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([0.0, 1.0, 0.0])
    assert torch.allclose(slerp(a, b, 0.0), a, atol=1e-5)
    assert torch.allclose(slerp(a, b, 1.0), b, atol=1e-5)


def test_slerp_colinear_falls_back():
    a = torch.tensor([[1.0, 0.0]])
    b = torch.tensor([[2.0, 0.0]])
    mixed = slerp(a, b, 0.5)
    assert mixed.shape == a.shape
    assert torch.isfinite(mixed).all()


def test_lerp_midpoint():
    a = torch.zeros(4)
    b = torch.ones(4)
    assert torch.allclose(lerp(a, b, 0.5), torch.full((4,), 0.5))
