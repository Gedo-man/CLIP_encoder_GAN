"""Datasets used by the morphing experiments."""

from __future__ import annotations

import json
import random
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms as T


STL10_STATS = ((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713))
COCO_VAL_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANIMAL_KEYWORDS = {
    "dog", "cat", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "bird", "fish", "seal", "alligator", "crocodile", "lion", "tiger", "otter", "whale",
}


class SyntheticShapes(Dataset):
    """Random rectangles and ellipses, matching the original 64x64 demo."""

    def __init__(self, size: int = 64, num_samples: int = 2000, seed: int | None = None) -> None:
        self.size = size
        self.num_samples = num_samples
        self.rng = np.random.RandomState(seed)
        self.transform = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = np.random.RandomState(None if self.rng is None else (self.rng.randint(0, 2**31 - 1) + idx) % (2**31 - 1))
        img = Image.new("RGB", (self.size, self.size), color=tuple(int(v) for v in rng.randint(0, 50, 3)))
        draw = ImageDraw.Draw(img)
        for _ in range(int(rng.randint(3, 6))):
            shape_type = rng.choice(["rect", "circle"])
            color = tuple(int(v) for v in rng.randint(50, 255, 3))
            x0, y0, x1, y1 = [int(v) for v in rng.randint(0, self.size, 4)]
            xy = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
            if shape_type == "rect":
                draw.rectangle(xy, fill=color)
            else:
                draw.ellipse(xy, fill=color)
        return self.transform(img)


def stl10_loader(
    root: Path,
    batch_size: int,
    img_size: int,
    normalize: str,
    download: bool = True,
    num_workers: int = 2,
) -> tuple[DataLoader, datasets.STL10]:
    if normalize == "stl10":
        transform = T.Compose([T.Resize(img_size), T.ToTensor(), T.Normalize(*STL10_STATS)])
    elif normalize == "minus1_1":
        transform = T.Compose(
            [T.Resize(img_size), T.CenterCrop(img_size), T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
        )
    else:
        raise ValueError(normalize)
    dataset = datasets.STL10(root=str(root), split="train", download=download, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers)
    return loader, dataset


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        urllib.request.urlretrieve(url, tmp.name)
        shutil.move(tmp.name, dest)


def download_coco_val(root: Path, max_items: int = 5000, animals_only: bool = False) -> list[tuple[str, str]]:
    data_root = root / "data"
    val_zip = data_root / "val2017.zip"
    ann_zip = data_root / "annotations_trainval2017.zip"
    meta_name = "animal_meta.json" if animals_only else "metadata.json"
    meta_path = data_root / meta_name
    _download(COCO_VAL_URL, val_zip)
    _download(COCO_ANN_URL, ann_zip)
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    if not (data_root / "val2017").exists():
        with zipfile.ZipFile(val_zip) as zf:
            zf.extractall(data_root)
    if not (data_root / "annotations").exists():
        with zipfile.ZipFile(ann_zip) as zf:
            zf.extractall(data_root)
    captions = json.loads((data_root / "annotations" / "captions_val2017.json").read_text())
    id_to_filename = {img["id"]: img["file_name"] for img in captions["images"]}
    metadata: list[tuple[str, str]] = []
    used: set[int] = set()
    for ann in captions["annotations"]:
        img_id = ann["image_id"]
        caption = ann.get("caption", "")
        if img_id not in id_to_filename or img_id in used:
            continue
        if animals_only and not any(k in caption.lower() for k in ANIMAL_KEYWORDS):
            continue
        metadata.append((id_to_filename[img_id], caption))
        used.add(img_id)
        if len(metadata) >= max_items:
            break
    meta_path.write_text(json.dumps(metadata))
    return metadata


class ImageCaptionDataset(Dataset):
    def __init__(self, meta: list, image_root: Path, size: int = 256) -> None:
        self.meta = list(meta)
        self.image_root = Path(image_root)
        self.transform = T.Compose(
            [
                T.Resize(size),
                T.CenterCrop(size),
                T.ToTensor(),
                T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int):
        item = self.meta[idx]
        if isinstance(item, dict):
            fname, caption = item["path"], item.get("label", "")
        else:
            fname, caption = item[0], item[1] if len(item) > 1 else ""
        path = self.image_root / fname
        image = Image.open(path).convert("RGB")
        return self.transform(image), caption


def split_meta(meta: list, val_split: float, seed: int) -> tuple[list, list]:
    indices = list(range(len(meta)))
    random.Random(seed).shuffle(indices)
    train_len = int(len(meta) * (1.0 - val_split))
    train_idx = indices[:train_len]
    val_idx = indices[train_len:]
    return [meta[i] for i in train_idx], [meta[i] for i in val_idx]
