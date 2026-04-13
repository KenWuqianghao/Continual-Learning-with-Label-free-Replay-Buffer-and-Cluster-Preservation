"""Prototype + multi-σ support selection (supervised class stats), adapted from iSL-LRCP.py."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def select_dimensions_unsupervised(
    features: torch.Tensor,
    features_transformed: torch.Tensor,
    num_selected_dims: int,
    threshold_correlation: float = 0.9,
) -> list[int]:
    features_np = features_transformed.cpu().numpy()
    variances = np.var(features_np, axis=0)
    sorted_dims = np.argsort(-variances)
    selected: list[int] = []
    corr_matrix = np.corrcoef(features_np, rowvar=False)
    for dim in sorted_dims:
        dim = int(dim)
        if not selected:
            selected.append(dim)
        else:
            max_corr = max(abs(corr_matrix[dim, d]) for d in selected)
            if max_corr < threshold_correlation:
                selected.append(dim)
        if len(selected) >= num_selected_dims:
            break
    return selected


def build_entries_for_classes(
    model: nn.Module,
    Z: torch.Tensor,
    y: torch.Tensor,
    class_ids: list[int],
    *,
    sigma_bands: list[int],
    num_selected_dims: int,
    threshold_correlation: float,
    device: torch.device,
) -> tuple[
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    dict[int, list],
    dict[int, list],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
]:
    """
    For each class id, compute mean/std in latent space, main prototype, supports.
    Z,y on device; returns detached CPU-friendly tensors in dicts (clone .detach()).
    """
    model.eval()
    Z = Z.to(device)
    y = y.to(device)
    with torch.no_grad():
        z_all = model(Z)

    prototypes_input: dict[int, torch.Tensor] = {}
    prototypes_latent: dict[int, torch.Tensor] = {}
    support_input: dict[int, list] = {}
    support_latent: dict[int, list] = {}
    cluster_means: dict[int, torch.Tensor] = {}
    cluster_stds: dict[int, torch.Tensor] = {}

    for c in class_ids:
        m = y == c
        if not m.any():
            continue
        z_c = z_all[m]
        Z_c = Z[m]
        mean = z_c.mean(0)
        std = z_c.std(0)
        std = std.clone()
        std[std == 0] = 1e-6
        cluster_means[c] = mean.detach().clone()
        cluster_stds[c] = std.detach().clone()

        dist = torch.norm(z_c - mean, dim=1)
        idx_local = int(dist.argmin().item())
        idx_global = int(torch.nonzero(m, as_tuple=False)[idx_local].item())
        prototypes_input[c] = Z[idx_global].detach().clone()
        prototypes_latent[c] = z_all[idx_global].detach().clone()

        sel = select_dimensions_unsupervised(
            Z_c, z_c, num_selected_dims, threshold_correlation
        )
        s_in, s_lat = [], []
        for dim in sel:
            for k in sigma_bands:
                for direction in (-1, 1):
                    target = mean.clone()
                    target[dim] = target[dim] + direction * k * std[dim]
                    d2 = torch.norm(z_c - target, dim=1)
                    j = int(d2.argmin().item())
                    gj = int(torch.nonzero(m, as_tuple=False)[j].item())
                    s_in.append(Z[gj].detach().clone())
                    s_lat.append(z_all[gj].detach().clone())
        if not s_in:
            j = int(dist.argmin().item())
            gj = int(torch.nonzero(m, as_tuple=False)[j].item())
            s_in.append(Z[gj].detach().clone())
            s_lat.append(z_all[gj].detach().clone())
        support_input[c] = s_in
        support_latent[c] = s_lat

    return (
        prototypes_input,
        prototypes_latent,
        support_input,
        support_latent,
        cluster_means,
        cluster_stds,
    )
