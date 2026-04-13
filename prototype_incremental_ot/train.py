#!/usr/bin/env python3
"""
Incremental CIFAR-10 (2 → … → 10 classes).

Modes: ours | joint | finetune
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from config import Config
from evaluate import memory_size_summary, nearest_prototype_accuracy
from losses import prototype_drift_mse, supervised_contrastive_loss
from memory_manager import build_class_memory, memory_dict_to_tensors, prototype_matrix
from models.head import IncrementalOTLHead
from utils import get_class_indices, get_torch_device, set_seed


def rebuild_full_memory(
    Z: np.ndarray,
    y: np.ndarray,
    seen: list[int],
    cfg: Config,
    rng: np.random.Generator,
) -> dict[int, dict]:
    mem: dict[int, dict] = {}
    for c in seen:
        mem[c] = build_class_memory(
            Z,
            y,
            c,
            num_support=cfg.num_support_samples,
            pca_max_components=cfg.pca_max_components,
            sigma_bands=cfg.sigma_bands,
            rng=rng,
        )
    return mem


def train_stage_ours(
    head: IncrementalOTLHead,
    optimizer: torch.optim.Optimizer,
    Z_train: torch.Tensor,
    y_train: torch.Tensor,
    new_classes_this_stage: list[int],
    seen_prev: list[int],
    memory_prev: dict[int, dict],
    cfg: Config,
    device: torch.device,
    *,
    use_replay: bool,
    use_ot: bool,
) -> None:
    """
    Train on batches covering all labels in `new_classes_this_stage` (concatenated loader).
    When use_replay, append memory tensors + prototypes to each batch for contrastive.
    """
    head.train()
    idx: list[int] = []
    for c in new_classes_this_stage:
        idx.extend(i for i in range(len(y_train)) if int(y_train[i]) == c)
    idx = sorted(set(idx))
    ds = Subset(TensorDataset(Z_train, y_train), idx)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    z_proto = None
    last_proto_head = None
    if use_ot and seen_prev and memory_prev:
        Zp = np.stack([memory_prev[c]["prototype"] for c in sorted(memory_prev.keys())], axis=0)
        z_proto = torch.from_numpy(Zp).float().to(device)
        last_proto_head = head(z_proto).detach().clone()

    for _ in range(cfg.epochs_per_stage):
        for batch_z, batch_y in loader:
            batch_z = batch_z.to(device)
            batch_y = batch_y.to(device)

            if use_replay and memory_prev:
                rz, ry = memory_dict_to_tensors(memory_prev, device)
                proto_z: list[torch.Tensor] = []
                proto_y: list[torch.Tensor] = []
                for c in sorted(memory_prev.keys()):
                    p = torch.from_numpy(memory_prev[c]["prototype"]).float().to(device).unsqueeze(0)
                    proto_z.append(p)
                    proto_y.append(torch.tensor([c], device=device, dtype=torch.long))
                mem_z = torch.cat([rz] + proto_z, dim=0) if rz.shape[0] else torch.cat(proto_z, dim=0)
                mem_y = torch.cat([ry] + proto_y, dim=0) if ry.shape[0] else torch.cat(proto_y, dim=0)
                cat_z = torch.cat([batch_z, mem_z], dim=0)
                cat_y = torch.cat([batch_y, mem_y], dim=0)
            else:
                cat_z, cat_y = batch_z, batch_y

            emb = head(cat_z)
            l_cont = supervised_contrastive_loss(emb, cat_y, temperature=cfg.temperature)

            if use_ot and z_proto is not None and z_proto.shape[0] > 0 and last_proto_head is not None:
                after = head(z_proto)
                # Differentiable drift (identity coupling); exact W_2 on prototypes via POT in `wasserstein_distance_monitor` for logging only.
                l_ot = prototype_drift_mse(after, last_proto_head)
                loss = l_cont + cfg.lambda_ot * l_ot
                last_proto_head = after.detach().clone()
            else:
                loss = l_cont

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def train_stage_joint(
    head: IncrementalOTLHead,
    optimizer: torch.optim.Optimizer,
    Z_train: torch.Tensor,
    y_train: torch.Tensor,
    seen: list[int],
    cfg: Config,
    device: torch.device,
) -> None:
    head.train()
    idx = get_class_indices(y_train.cpu().numpy(), seen)
    ds = Subset(TensorDataset(Z_train, y_train), idx)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    for _ in range(cfg.epochs_per_stage):
        for batch_z, batch_y in loader:
            batch_z = batch_z.to(device)
            batch_y = batch_y.to(device)
            loss = supervised_contrastive_loss(
                head(batch_z), batch_y, temperature=cfg.temperature
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def eval_snapshot(
    head: IncrementalOTLHead,
    memory: dict[int, dict],
    Z_test: torch.Tensor,
    y_test: torch.Tensor,
    seen: list[int],
    t_wall: float,
    stage_tag: str,
    mode: str,
) -> dict:
    Zp, yp = prototype_matrix(memory, Z_test.device)
    acc, per_cls, _ = nearest_prototype_accuracy(head, Z_test, y_test, Zp, yp, seen)
    row = {
        "stage": stage_tag,
        "seen": list(seen),
        "overall_acc": acc,
        "per_class_acc": {str(k): v for k, v in per_cls.items()},
        **memory_size_summary(memory),
        "wall_clock_s": t_wall,
        "mode": mode,
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("ours", "joint", "finetune"), default="ours")
    parser.add_argument("--emb_dir", type=str, default=None)
    parser.add_argument("--log_json", type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    cfg.ensure_dirs()
    if args.emb_dir:
        cfg.emb_dir = Path(args.emb_dir)
    set_seed(cfg.seed)
    device = get_torch_device()

    Ztr = np.load(cfg.emb_dir / "cifar10_train_features.npy")
    ytr = np.load(cfg.emb_dir / "cifar10_train_labels.npy")
    Zte = np.load(cfg.emb_dir / "cifar10_test_features.npy")
    yte = np.load(cfg.emb_dir / "cifar10_test_labels.npy")
    cfg.backbone_dim = Ztr.shape[1]

    Z_train = torch.from_numpy(Ztr).float()
    y_train = torch.from_numpy(ytr).long()
    Z_test = torch.from_numpy(Zte).float().to(device)
    y_test = torch.from_numpy(yte).long().to(device)

    all_classes = list(range(cfg.num_classes_total))
    seen = all_classes[: cfg.initial_num_classes]
    rng = np.random.default_rng(cfg.seed)

    head = IncrementalOTLHead(cfg.backbone_dim, cfg.proj_dim).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=cfg.lr)
    log_rows: list[dict] = []

    def make_row(tag: str, wall: float, cur_seen: list[int], cur_mem: dict) -> dict:
        return eval_snapshot(head, cur_mem, Z_test, y_test, cur_seen, wall, tag, args.mode)

    # Initial fit on first two classes
    t0 = time.perf_counter()
    if args.mode == "ours":
        train_stage_ours(
            head,
            opt,
            Z_train,
            y_train,
            seen,
            [],
            {},
            cfg,
            device,
            use_replay=False,
            use_ot=False,
        )
    elif args.mode == "joint":
        train_stage_joint(head, opt, Z_train, y_train, seen, cfg, device)
    else:  # finetune
        train_stage_joint(head, opt, Z_train, y_train, seen, cfg, device)

    memory = rebuild_full_memory(Ztr, ytr, seen, cfg, rng)
    log_rows.append(make_row("initial_2_classes", time.perf_counter() - t0, seen, memory))
    print(json.dumps(log_rows[-1], indent=2))

    rest = all_classes[cfg.initial_num_classes :]
    for new_c in rest:
        t0 = time.perf_counter()
        seen_prev = list(seen)

        if args.mode == "ours":
            mem_prev = rebuild_full_memory(Ztr, ytr, seen_prev, cfg, rng)
            train_stage_ours(
                head,
                opt,
                Z_train,
                y_train,
                [new_c],
                seen_prev,
                mem_prev,
                cfg,
                device,
                use_replay=True,
                use_ot=True,
            )
            seen = seen + [new_c]
            memory = rebuild_full_memory(Ztr, ytr, seen, cfg, rng)
            log_rows.append(make_row(f"after_add_{new_c}", time.perf_counter() - t0, seen, memory))
        elif args.mode == "joint":
            seen = seen + [new_c]
            train_stage_joint(head, opt, Z_train, y_train, seen, cfg, device)
            memory = rebuild_full_memory(Ztr, ytr, seen, cfg, rng)
            log_rows.append(make_row(f"after_add_{new_c}", time.perf_counter() - t0, seen, memory))
        else:
            train_stage_joint(head, opt, Z_train, y_train, [new_c], cfg, device)
            seen = seen + [new_c]
            memory = rebuild_full_memory(Ztr, ytr, seen, cfg, rng)
            log_rows.append(make_row(f"after_add_{new_c}", time.perf_counter() - t0, seen, memory))

        print(json.dumps(log_rows[-1], indent=2))

    out_path = Path(args.log_json or cfg.model_dir / f"log_{args.mode}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(log_rows, indent=2))
    torch.save(head.state_dict(), cfg.model_dir / f"head_{args.mode}.pt")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
