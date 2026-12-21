"""Train TinyVAE on COCO val2017 and write a latent blend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image
from tqdm.auto import tqdm

from clip_encoder_gan.config import load_config
from clip_encoder_gan.device import get_device, seed_everything
from clip_encoder_gan.morph.data import ImageCaptionDataset, download_coco_val, split_meta
from clip_encoder_gan.morph.vae import TinyVAE, blend, vae_loss


def _collate(batch):
    images, captions = zip(*batch)
    return torch.stack(images, dim=0), list(captions)


def train(cfg: dict) -> dict:
    device = get_device()
    seed_everything(int(cfg.get("seed", 42)))
    root = Path(cfg["data_root"])
    root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(cfg["checkpoint_dir"])
    out_dir = Path(cfg["output_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = download_coco_val(root, max_items=int(cfg.get("max_items", 5000)), animals_only=False)
    if not meta:
        raise RuntimeError("No COCO metadata found")
    train_meta, val_meta = split_meta(meta, float(cfg.get("val_split", 0.05)), int(cfg.get("seed", 42)))
    image_root = root / "data" / "val2017"
    train_loader = DataLoader(
        ImageCaptionDataset(train_meta, image_root, size=int(cfg["img_size"])),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 2)),
        collate_fn=_collate,
    )
    val_loader = DataLoader(
        ImageCaptionDataset(val_meta, image_root, size=int(cfg["img_size"])),
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 2)),
        collate_fn=_collate,
    )

    vae = TinyVAE(latent=int(cfg["latent_dim"]), base=int(cfg["base_ch"])).to(device)
    opt = torch.optim.Adam(vae.parameters(), lr=float(cfg["lr"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(cfg["epochs"]))
    latest = ckpt_dir / "vae_latest.pt"
    best = ckpt_dir / "vae_best.pt"
    final = ckpt_dir / "vae_final.pt"
    start = 0
    best_val = float("inf")
    if cfg.get("resume", True) and latest.exists():
        ck = torch.load(latest, map_location=device)
        vae.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = int(ck.get("epoch", 0)) + 1
        best_val = float(ck.get("loss", best_val))

    history = []
    for epoch in range(start, int(cfg["epochs"])):
        vae.train()
        train_total = 0.0
        for images, _ in tqdm(train_loader, desc=f"Train {epoch}", leave=False):
            images = images.to(device)
            opt.zero_grad()
            recon, _, _, kl = vae(images)
            loss, _, _ = vae_loss(recon, images, kl, beta=float(cfg.get("beta", 1.0)))
            loss.backward()
            opt.step()
            train_total += loss.item()
        sched.step()
        vae.eval()
        val_total = 0.0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(device)
                recon, _, _, kl = vae(images)
                loss, _, _ = vae_loss(recon, images, kl, beta=float(cfg.get("beta", 1.0)))
                val_total += loss.item()
        avg_train = train_total / max(len(train_loader), 1)
        avg_val = val_total / max(len(val_loader), 1)
        state = {"epoch": epoch, "model": vae.state_dict(), "opt": opt.state_dict(), "scheduler": sched.state_dict(), "loss": avg_val}
        torch.save(state, latest)
        if avg_val < best_val:
            best_val = avg_val
            torch.save(state, best)
        history.append({"train": avg_train, "val": avg_val})
        print(f"Epoch {epoch} finished. Train: {avg_train:.4f}, Val: {avg_val:.4f}")

    torch.save({"epoch": int(cfg["epochs"]) - 1, "model": vae.state_dict(), "opt": opt.state_dict(), "loss": best_val}, final)

    preprocess = transforms.Compose(
        [
            transforms.Resize(int(cfg["img_size"])),
            transforms.CenterCrop(int(cfg["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    names = cfg.get("blend_images") or [train_meta[0][0], train_meta[min(1, len(train_meta) - 1)][0]]
    tensors = []
    for name in names[:2]:
        path = image_root / name
        tensors.append(preprocess(Image.open(path).convert("RGB")))
    out = blend(vae, tensors[0], tensors[1], alpha=float(cfg.get("blend_alpha", 0.6)), device=device, use_slerp=False)
    img = out[0].cpu().add(1).div(2).clamp(0, 1)
    to_pil_image(img).save(out_dir / "blend_example.png")
    metrics = {"history": history, "best_val": best_val, "device": str(device)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train TinyVAE and blend two latents")
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    train(cfg)


if __name__ == "__main__":
    main()
