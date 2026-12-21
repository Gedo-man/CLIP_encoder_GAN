"""Control maps for interior ControlNet generation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms as T


# ADE20K palette used by lllyasviel/sd-controlnet-seg (150 classes). Index 0 is unused/background-like.
ADE20K_PALETTE = np.array(
    [
        [120, 120, 120], [180, 120, 120], [6, 230, 230], [80, 50, 50], [4, 200, 3], [120, 120, 80],
        [140, 140, 140], [204, 5, 255], [230, 230, 230], [4, 250, 7], [224, 5, 255], [235, 255, 7],
        [150, 5, 61], [120, 120, 70], [8, 255, 51], [255, 6, 82], [143, 255, 140], [204, 255, 4],
        [255, 51, 7], [204, 70, 3], [0, 102, 200], [61, 230, 250], [255, 6, 51], [11, 102, 255],
        [255, 7, 71], [255, 9, 224], [9, 7, 230], [220, 220, 220], [255, 9, 92], [112, 9, 255],
        [8, 255, 214], [7, 255, 224], [255, 184, 6], [10, 255, 71], [255, 41, 10], [7, 255, 255],
        [224, 255, 8], [102, 8, 255], [255, 61, 6], [255, 194, 7], [255, 122, 8], [0, 255, 20],
        [255, 8, 41], [255, 5, 153], [6, 51, 255], [235, 12, 255], [160, 150, 20], [0, 163, 255],
        [140, 140, 140], [250, 10, 15], [20, 255, 0], [31, 255, 0], [255, 31, 0], [255, 224, 0],
        [153, 255, 0], [0, 0, 255], [255, 71, 0], [0, 235, 255], [0, 173, 255], [31, 0, 255],
        [11, 200, 200], [255, 82, 0], [0, 255, 245], [0, 61, 255], [0, 255, 112], [0, 255, 133],
        [255, 0, 0], [255, 163, 0], [255, 102, 0], [194, 255, 0], [0, 143, 255], [51, 255, 0],
        [0, 82, 255], [0, 255, 41], [0, 255, 173], [10, 0, 255], [173, 255, 0], [0, 255, 153],
        [255, 92, 0], [255, 0, 255], [255, 0, 245], [255, 0, 102], [255, 173, 0], [255, 0, 20],
        [255, 184, 184], [0, 31, 255], [0, 255, 61], [0, 71, 255], [255, 0, 204], [0, 255, 194],
        [0, 255, 82], [0, 10, 255], [0, 112, 255], [51, 0, 255], [0, 194, 255], [0, 122, 255],
        [0, 255, 163], [255, 153, 0], [0, 255, 10], [255, 112, 0], [143, 255, 0], [82, 0, 255],
        [163, 255, 0], [255, 235, 0], [8, 184, 170], [133, 0, 255], [0, 255, 92], [184, 0, 255],
        [255, 0, 31], [0, 184, 255], [0, 214, 255], [255, 0, 112], [92, 255, 0], [0, 224, 255],
        [112, 224, 255], [70, 184, 160], [163, 0, 255], [153, 0, 255], [71, 255, 0], [255, 0, 163],
        [255, 204, 0], [255, 0, 143], [0, 255, 235], [133, 255, 0], [255, 0, 235], [245, 0, 255],
        [255, 0, 122], [255, 245, 0], [10, 190, 212], [214, 255, 0], [0, 204, 255], [20, 0, 255],
        [255, 255, 0], [0, 153, 255], [0, 41, 255], [0, 255, 204], [41, 0, 255], [41, 255, 0],
        [173, 0, 255], [0, 245, 255], [71, 0, 255], [122, 0, 255], [0, 255, 184], [0, 92, 255],
        [184, 255, 0], [0, 133, 255], [255, 214, 0], [25, 194, 194], [102, 255, 0], [92, 0, 255],
    ],
    dtype=np.uint8,
)


def load_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def bgr_to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def fit_within(image: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, max_w / float(w), max_h / float(h))
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return image


def depth_map(image: Image.Image, midas, transform, device: torch.device, out_size: tuple[int, int]) -> Image.Image:
    arr = np.array(image)
    batch = transform(arr).to(device)
    with torch.no_grad():
        pred = midas(batch)
        pred = torch.nn.functional.interpolate(pred.unsqueeze(1), size=arr.shape[:2], mode="bicubic", align_corners=False).squeeze()
    depth = cv2.normalize(pred.cpu().numpy(), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    depth_rgb = cv2.cvtColor(depth, cv2.COLOR_GRAY2RGB)
    depth_rgb = fit_within(depth_rgb, out_size[0], out_size[1])
    return Image.fromarray(depth_rgb)


def canny_map(image: Image.Image, out_size: tuple[int, int], low: int = 100, high: int = 200) -> Image.Image:
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    rgb = fit_within(rgb, out_size[0], out_size[1])
    return Image.fromarray(rgb)


def voc_to_ade_proxy(label: int) -> int:
    """Map a few VOC classes that appear in rooms onto ADE20K ids used by ControlNet-seg."""
    mapping = {
        0: 0,    # background -> wall-ish
        5: 0,    # bottle ignore
        9: 19,   # chair -> chair
        11: 15,  # dining table -> table? ADE table is 15? keep conservative
        15: 7,   # person? skip
        16: 23,  # potted plant
        18: 7,   # sofa? VOC sofa=18? VOC: 18 sofa, 9 chair, 11 diningtable, 20 tv
        20: 22,  # tv
    }
    # VOC names: 9 chair, 11 diningtable, 16 pottedplant, 18 sofa, 20 tvmonitor
    voc = {9: 19, 11: 15, 16: 17, 18: 23, 20: 22}
    return voc.get(label, 0)


def segmentation_map(image: Image.Image, model, device: torch.device, out_size: tuple[int, int]) -> Image.Image:
    preprocess = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)["out"][0]
    labels = logits.argmax(0).byte().cpu().numpy()
    color = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for voc_id in np.unique(labels):
        ade_id = voc_to_ade_proxy(int(voc_id))
        color[labels == voc_id] = ADE20K_PALETTE[min(ade_id, len(ADE20K_PALETTE) - 1)]
    color = fit_within(color, out_size[0], out_size[1])
    return Image.fromarray(color)


def load_deeplab(device: torch.device, variant: str = "resnet50"):
    weights = (
        models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
        if variant == "resnet50"
        else models.segmentation.DeepLabV3_ResNet101_Weights.DEFAULT
    )
    model = models.segmentation.deeplabv3_resnet50(weights=weights) if variant == "resnet50" else models.segmentation.deeplabv3_resnet101(weights=weights)
    return model.eval().to(device)
