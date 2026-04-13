#!/usr/bin/env python3
"""Frozen DINOv2 features for CIFAR-100 (224×224), saved as .npy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from torch_device import get_torch_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./incremental_lrcp/embeddings")
    parser.add_argument("--dinov2", type=str, default="dinov2_vits14")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_torch_device()

    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    train_ds = datasets.CIFAR100(root=str(data_root), train=True, download=True, transform=tfm)
    test_ds = datasets.CIFAR100(root=str(data_root), train=False, download=True, transform=tfm)

    model = torch.hub.load("facebookresearch/dinov2", args.dinov2)
    model = model.to(device).eval()

    def run_loader(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        feats: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        with torch.no_grad():
            for x, y in tqdm(loader, desc="DINO"):
                x = x.to(device)
                z = model(x)
                feats.append(z.float().cpu().numpy())
                ys.append(y.numpy())
        return np.concatenate(feats), np.concatenate(ys)

    nw = 4 if device.type == "cuda" else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=device.type == "cuda",
    )

    Ztr, ytr = run_loader(train_loader)
    Zte, yte = run_loader(test_loader)

    np.save(out_dir / "cifar100_train_features.npy", Ztr.astype(np.float32))
    np.save(out_dir / "cifar100_train_labels.npy", ytr.astype(np.int64))
    np.save(out_dir / "cifar100_test_features.npy", Zte.astype(np.float32))
    np.save(out_dir / "cifar100_test_labels.npy", yte.astype(np.int64))
    print(f"Saved to {out_dir} shapes train {Ztr.shape} test {Zte.shape}")


if __name__ == "__main__":
    main()
