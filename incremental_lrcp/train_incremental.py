#!/usr/bin/env python3
"""
CIFAR-100 (or subset): start with 2 classes, add 1 class at a time (supervised).

Loss (per iSL-LRCP):
  total = SupCon_incremental + lambda_preserve * MMD_cluster_preservation + lambda_push * push_away

SupCon uses previous main prototypes as extra negatives when the batch has only the new class.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from torch_device import get_torch_device

from incremental_lrcp.isl_core import (
    cluster_preservation_loss_mmd,
    contrastive_push_away_loss,
    supervised_contrastive_incremental,
)
from incremental_lrcp.memory_isl import build_entries_for_classes


class LinearModel(torch.nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def subset_indices(y: np.ndarray, classes: list[int]) -> list[int]:
    s = set(classes)
    return [i for i in range(len(y)) if int(y[i]) in s]


@torch.no_grad()
def eval_nearest_prototype(
    model: LinearModel,
    Z: torch.Tensor,
    y: torch.Tensor,
    prototypes_input: dict[int, torch.Tensor],
    seen: list[int],
    device: torch.device,
) -> float:
    model.eval()
    mask = torch.zeros_like(y, dtype=torch.bool)
    for c in seen:
        mask |= y == c
    if not mask.any():
        return 0.0
    zt = Z[mask].to(device)
    yt = y[mask].to(device)
    h = model(zt)
    keys = sorted(prototypes_input.keys())
    P = torch.stack([model(prototypes_input[k].unsqueeze(0).to(device)).squeeze(0) for k in keys])
    plab = torch.tensor(keys, device=device, dtype=yt.dtype)
    d = torch.cdist(h, P)
    pred = plab[d.argmin(dim=1)]
    return (pred == yt).float().mean().item() * 100.0


def train_stage(
    model: LinearModel,
    opt: torch.optim.Optimizer,
    loader: DataLoader,
    device: torch.device,
    *,
    prototypes_input: dict[int, torch.Tensor],
    prototypes_latent: dict[int, torch.Tensor],
    support_prototypes_input: dict[int, list],
    support_prototypes_latent: dict[int, list],
    cluster_means: dict[int, torch.Tensor],
    cluster_stds: dict[int, torch.Tensor],
    previous_classes: list[int],
    lambda_preserve: float,
    lambda_push: float,
    temperature: float,
    num_epochs: int,
) -> None:
    proto_prev = {c: prototypes_input[c] for c in previous_classes}
    sup_in_prev = {c: support_prototypes_input[c] for c in previous_classes if c in support_prototypes_input}
    sup_lat_prev = {c: support_prototypes_latent[c] for c in previous_classes if c in support_prototypes_latent}
    main_in_prev = {c: prototypes_input[c] for c in previous_classes}
    main_lat_prev = {c: prototypes_latent[c] for c in previous_classes}
    prev_means = {c: cluster_means[c] for c in previous_classes}
    prev_stds = {c: cluster_stds[c] for c in previous_classes}

    for _ in range(num_epochs):
        model.train()
        for batch_z, batch_y in loader:
            batch_z = batch_z.to(device)
            batch_y = batch_y.to(device)
            h = model(batch_z)

            task_loss = supervised_contrastive_incremental(
                h, batch_y, model, proto_prev, temperature=temperature
            )

            if previous_classes:
                preserve = cluster_preservation_loss_mmd(
                    model,
                    sup_in_prev,
                    sup_lat_prev,
                    main_in_prev,
                    main_lat_prev,
                )
                push = contrastive_push_away_loss(
                    h,
                    main_in_prev,
                    main_lat_prev,
                    prev_means,
                    prev_stds,
                    model,
                )
            else:
                preserve = torch.tensor(0.0, device=device)
                push = torch.tensor(0.0, device=device)

            loss = task_loss + lambda_preserve * preserve + lambda_push * push
            opt.zero_grad()
            loss.backward()
            opt.step()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train_features", type=str, required=True)
    p.add_argument("--train_labels", type=str, required=True)
    p.add_argument("--test_features", type=str, required=True)
    p.add_argument("--test_labels", type=str, required=True)
    p.add_argument("--num_classes", type=int, default=100, help="Use labels 0..num_classes-1 only")
    p.add_argument("--initial_classes", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lambda_preserve", type=float, default=0.5)
    p.add_argument("--lambda_push", type=float, default=2.0)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--num_selected_dims", type=int, default=5)
    p.add_argument("--threshold_correlation", type=float, default=0.3)
    p.add_argument("--sigma_bands", type=str, default="1,2,3")
    p.add_argument("--log_json", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    sigma_bands = [int(x) for x in args.sigma_bands.split(",") if x.strip()]
    device = get_torch_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    Ztr = np.load(args.train_features)
    ytr = np.load(args.train_labels)
    Zte = np.load(args.test_features)
    yte = np.load(args.test_labels)
    in_dim = Ztr.shape[1]
    out_dim = 512
    # Match iSL-LRCP latent dim when using 1024→512; for DINO 384 we still map to 512.

    m_tr = (ytr < args.num_classes) & (ytr >= 0)
    m_te = (yte < args.num_classes) & (yte >= 0)
    Ztr, ytr = Ztr[m_tr], ytr[m_tr]
    Zte, yte = Zte[m_te], yte[m_te]

    Z_train = torch.from_numpy(Ztr).float()
    y_train = torch.from_numpy(ytr).long()
    Z_test = torch.from_numpy(Zte).float()
    y_test = torch.from_numpy(yte).long()

    model = LinearModel(in_dim, out_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    prototypes_input: dict[int, torch.Tensor] = {}
    prototypes_latent: dict[int, torch.Tensor] = {}
    support_prototypes_input: dict[int, list] = {}
    support_prototypes_latent: dict[int, list] = {}
    cluster_means: dict[int, torch.Tensor] = {}
    cluster_stds: dict[int, torch.Tensor] = {}

    all_classes = list(range(args.num_classes))
    seen = all_classes[: args.initial_classes]
    log_rows: list[dict] = []

    def snapshot(tag: str, wall: float) -> None:
        acc = eval_nearest_prototype(model, Z_test, y_test, prototypes_input, seen, device)
        row = {
            "stage": tag,
            "seen_count": len(seen),
            "overall_acc_seen": acc,
            "wall_clock_s": wall,
        }
        log_rows.append(row)
        print(json.dumps(row, indent=2))

    # --- initial ---
    idx = subset_indices(ytr, seen)
    loader = DataLoader(
        Subset(TensorDataset(Z_train, y_train), idx),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )
    t0 = time.perf_counter()
    train_stage(
        model,
        opt,
        loader,
        device,
        prototypes_input=prototypes_input,
        prototypes_latent=prototypes_latent,
        support_prototypes_input=support_prototypes_input,
        support_prototypes_latent=support_prototypes_latent,
        cluster_means=cluster_means,
        cluster_stds=cluster_stds,
        previous_classes=[],
        lambda_preserve=args.lambda_preserve,
        lambda_push=args.lambda_push,
        temperature=args.temperature,
        num_epochs=args.epochs,
    )
    pi, pl, si, sl, cm, cs = build_entries_for_classes(
        model,
        Z_train[idx],
        y_train[idx],
        seen,
        sigma_bands=sigma_bands,
        num_selected_dims=args.num_selected_dims,
        threshold_correlation=args.threshold_correlation,
        device=device,
    )
    prototypes_input.update(pi)
    prototypes_latent.update(pl)
    support_prototypes_input.update(si)
    support_prototypes_latent.update(sl)
    cluster_means.update(cm)
    cluster_stds.update(cs)
    snapshot("initial_two_classes", time.perf_counter() - t0)

    for new_c in all_classes[args.initial_classes :]:
        previous_classes = list(seen)
        idx_new = subset_indices(ytr, [new_c])
        loader_new = DataLoader(
            Subset(TensorDataset(Z_train, y_train), idx_new),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
        )
        t0 = time.perf_counter()
        train_stage(
            model,
            opt,
            loader_new,
            device,
            prototypes_input=prototypes_input,
            prototypes_latent=prototypes_latent,
            support_prototypes_input=support_prototypes_input,
            support_prototypes_latent=support_prototypes_latent,
            cluster_means=cluster_means,
            cluster_stds=cluster_stds,
            previous_classes=previous_classes,
            lambda_preserve=args.lambda_preserve,
            lambda_push=args.lambda_push,
            temperature=args.temperature,
            num_epochs=args.epochs,
        )
        seen = seen + [new_c]
        idx_only = subset_indices(ytr, [new_c])
        pi, pl, si, sl, cm, cs = build_entries_for_classes(
            model,
            Z_train[idx_only],
            y_train[idx_only],
            [new_c],
            sigma_bands=sigma_bands,
            num_selected_dims=args.num_selected_dims,
            threshold_correlation=args.threshold_correlation,
            device=device,
        )
        prototypes_input.update(pi)
        prototypes_latent.update(pl)
        support_prototypes_input.update(si)
        support_prototypes_latent.update(sl)
        cluster_means.update(cm)
        cluster_stds.update(cs)
        snapshot(f"after_add_{new_c}", time.perf_counter() - t0)

    out = Path(args.log_json or "incremental_lrcp/log_cifar100_incremental.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(log_rows, indent=2))
    torch.save(model.state_dict(), out.parent / "linear_head_incremental.pt")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
