"""
Losses aligned with iSL-LRCP.py:

- Supervised contrastive (same math as the paper).
- cluster_preservation_loss_mmd (unchanged).
- contrastive_push_away_loss (unchanged).

Single-class batches: when only one label is present, contrastive positives cover the
whole batch (degenerate). We extend SupCon by concatenating *previous-class* main
prototypes (input space → model) so negatives exist, matching Plamen's request for a
SupCon that still applies when adding one class at a time.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def rbf_kernel(x: torch.Tensor, y: torch.Tensor, sigma: float) -> torch.Tensor:
    x_norm = (x**2).sum(dim=1).view(-1, 1)
    y_norm = (y**2).sum(dim=1).view(1, -1)
    dist = x_norm + y_norm - 2.0 * torch.mm(x, y.t())
    return torch.exp(-dist / (2 * sigma**2))


def compute_mmd(x: torch.Tensor, y: torch.Tensor, kernel: str = "rbf", sigma: float = 1.0) -> torch.Tensor:
    if kernel == "linear":
        xx = torch.mm(x, x.t())
        yy = torch.mm(y, y.t())
        xy = torch.mm(x, y.t())
    elif kernel == "rbf":
        xx = rbf_kernel(x, x, sigma)
        yy = rbf_kernel(y, y, sigma)
        xy = rbf_kernel(x, y, sigma)
    else:
        raise ValueError(kernel)
    return xx.mean() - 2 * xy.mean() + yy.mean()


def cluster_preservation_loss_mmd(
    model: nn.Module,
    support_prototypes_input: dict,
    support_prototypes_latent: dict,
    main_prototypes_input: dict,
    main_prototypes_latent: dict,
    sigma: float = 1.0,
) -> torch.Tensor:
    device = next(model.parameters()).device
    total = torch.tensor(0.0, device=device)
    for cls in support_prototypes_input:
        z_old = torch.stack(support_prototypes_latent[cls]).to(device)
        z_old_main = main_prototypes_latent[cls].unsqueeze(0).to(device)
        z_old_all = torch.cat([z_old_main, z_old], dim=0)

        x_support = torch.stack(support_prototypes_input[cls]).to(device)
        x_main = main_prototypes_input[cls].unsqueeze(0).to(device)
        x_all = torch.cat([x_main, x_support], dim=0)
        z_new_all = model(x_all)
        total = total + compute_mmd(z_old_all, z_new_all, kernel="rbf", sigma=sigma)
    return total


def contrastive_push_away_loss(
    new_features: torch.Tensor,
    prototypes_input: dict,
    prototypes_latent: dict,
    previous_means: dict,
    previous_stds: dict,
    model: nn.Module,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    device = new_features.device
    if not previous_means:
        return torch.tensor(0.0, device=device)

    new_features = F.normalize(new_features, dim=1)
    loss_terms = []
    for cls in prototypes_input:
        prototype_latent = prototypes_latent[cls].unsqueeze(0).T.to(device)
        std = previous_stds[cls].to(device)
        sigma = std + epsilon
        prototype_latent = F.normalize(prototype_latent, dim=0)
        sim = torch.matmul(new_features, prototype_latent)
        scaled_sim = sim / ((1 - sigma) * 7)
        loss_terms.append(scaled_sim)
    loss_terms = torch.stack(loss_terms, dim=1)
    return torch.mean(loss_terms)


def supervised_contrastive_loss_paper(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Same computation as iSL-LRCP.SupervisedContrastiveLoss.forward (vectorized)."""
    device = features.device
    labels = labels.contiguous().view(-1, 1)
    features = F.normalize(features, dim=1)
    b = features.shape[0]
    if b < 2:
        return torch.zeros((), device=device, requires_grad=True)

    mask = torch.eq(labels, labels.T).float().to(device)
    anchor_dot_contrast = torch.matmul(features, features.T) / temperature
    logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
    logits = anchor_dot_contrast - logits_max.detach()

    logits_mask = torch.scatter(
        torch.ones_like(mask),
        1,
        torch.arange(b, device=device).view(-1, 1),
        0,
    )
    mask = mask * logits_mask

    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
    mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-12)
    loss = -mean_log_prob_pos
    return loss.mean()


def supervised_contrastive_incremental(
    features: torch.Tensor,
    labels: torch.Tensor,
    model: nn.Module,
    prototypes_input_prev: dict[int, torch.Tensor],
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    If the batch contains at least two distinct labels, use paper SupCon only on the batch.

    If exactly one label (new-class-only batch), concatenate *previous* main prototypes
    (forward through model) with their class ids so the standard SupCon denominator has
    negatives (other classes), as required for one-class-at-a-time training.
    """
    if prototypes_input_prev:
        u = torch.unique(labels)
        if u.numel() < 2:
            cls_list = sorted(prototypes_input_prev.keys())
            extras = torch.stack([prototypes_input_prev[c] for c in cls_list], dim=0)
            lab_extra = torch.tensor(cls_list, device=labels.device, dtype=labels.dtype)
            z_extra = model(extras)
            z = torch.cat([features, z_extra], dim=0)
            y = torch.cat([labels, lab_extra], dim=0)
            return supervised_contrastive_loss_paper(z, y, temperature)

    return supervised_contrastive_loss_paper(features, labels, temperature)
