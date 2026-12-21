import numpy as np
import torch
from PIL import Image

from clip_encoder_gan.edit.maps import canny_map, voc_to_ade_proxy
from clip_encoder_gan.edit.vgg_style import gram_matrix
from clip_encoder_gan.morph.data import SyntheticShapes, split_meta


def test_synthetic_shapes_range():
    ds = SyntheticShapes(size=64, num_samples=4, seed=0)
    img = ds[0]
    assert img.shape == (3, 64, 64)
    assert img.min() >= -1.0 - 1e-5
    assert img.max() <= 1.0 + 1e-5


def test_split_meta_deterministic():
    meta = list(range(20))
    a = split_meta(meta, 0.1, seed=42)
    b = split_meta(meta, 0.1, seed=42)
    assert a == b
    assert len(a[0]) + len(a[1]) == 20


def test_canny_and_gram():
    image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    edges = canny_map(image, (32, 32))
    assert edges.size[0] <= 32
    gram = gram_matrix(torch.randn(1, 4, 8, 8))
    assert gram.shape == (4, 4)
    assert voc_to_ade_proxy(9) == 19
