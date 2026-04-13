"""
Supervised contrastive loss + optimal-transport regularization on prototypes.

L_total = L_contrastive + λ * L_ot

OT compares prototype representations in *head space* before vs after an optimizer step.
"""

from __future__ import annotations

import numpy as np
import ot
import torch
import torch.nn.functional as F


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    SupCon on a single concatenated batch [B, D] with integer labels.
    Standard multi-positive formulation.
    """
    device = features.device
    features = F.normalize(features, dim=1)
    b = features.shape[0]
    if b < 2:
        return torch.zeros((), device=device, requires_grad=True)

    sim = torch.matmul(features, features.T) / temperature
    logits_max, _ = sim.max(dim=1, keepdim=True)
    logits = sim - logits_max.detach()

    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(device)
    logits_mask = torch.scatter(
        torch.ones_like(mask),
        1,
        torch.arange(b, device=device).view(-1, 1),
        0,
    )
    mask = mask * logits_mask

    exp_logits = torch.exp(logits) * logits_mask
    denom = exp_logits.sum(1, keepdim=True).clamp_min(1e-12)
    log_prob = logits - torch.log(denom)
    pos = mask.sum(1)
    mean_log_prob_pos = (mask * log_prob).sum(1) / pos.clamp_min(1.0)
    loss = -mean_log_prob_pos
    valid = pos > 0
    if not valid.any():
        return torch.zeros((), device=device, requires_grad=True)
    return loss[valid].mean()


def prototype_drift_mse(
    head_outputs: torch.Tensor,
    anchor: torch.Tensor,
) -> torch.Tensor:
    """Differentiable surrogate: matched L2 drift (identity coupling). Use for backprop."""
    return F.mse_loss(head_outputs, anchor)


@torch.no_grad()
def wasserstein_distance_monitor(
    proto_head_before: torch.Tensor,
    proto_head_after: torch.Tensor,
    *,
    metric: str = "sqeuclidean",
    reg: float = 0.0,
) -> float:
    """
    Discrete Wasserstein distance between empirical measures on prototype sets.

    `proto_*` are [K, D] — same class order — uniform masses 1/K.
    If reg > 0, uses Sinkhorn; else exact EMD^2 (for sqeuclidean) / EMD (for euclidean).
    """
    xa = proto_head_before.detach().float().cpu().numpy()
    xb = proto_head_after.float().cpu().numpy()
    k = xa.shape[0]
    if k == 0:
        return 0.0
    a = np.ones(k, dtype=np.float64) / k
    b = np.ones(k, dtype=np.float64) / k
    M = ot.dist(xa, xb, metric=metric)
    if reg and reg > 0:
        cost = ot.sinkhorn2(a, b, M, reg)
    else:
        cost = ot.emd2(a, b, M)
    return float(cost)


def wasserstein_prototype_loss(
    proto_head_before: torch.Tensor,
    proto_head_after: torch.Tensor,
    *,
    metric: str = "sqeuclidean",
    reg: float = 0.0,
) -> torch.Tensor:
    """Same as monitor but returns tensor on `proto_head_after.device` (detached)."""
    v = wasserstein_distance_monitor(proto_head_before, proto_head_after, metric=metric, reg=reg)
    return torch.tensor(v, device=proto_head_after.device, dtype=proto_head_after.dtype)
