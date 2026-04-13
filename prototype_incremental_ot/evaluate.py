"""Evaluation: nearest prototype in head space + reporting helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from models.head import IncrementalOTLHead


@torch.no_grad()
def nearest_prototype_accuracy(
    head: IncrementalOTLHead,
    Z_test: torch.Tensor,
    y_test: torch.Tensor,
    proto_hidden: torch.Tensor,
    proto_labels: torch.Tensor,
    seen_classes: Sequence[int],
) -> tuple[float, dict[int, float], int]:
    """
    Classify each test point by nearest stored prototype in head space.
    Only evaluates samples with y in seen_classes.
    """
    head.eval()
    device = Z_test.device
    mask = torch.zeros_like(y_test, dtype=torch.bool)
    for c in seen_classes:
        mask |= y_test == c
    Zt = Z_test[mask]
    yt = y_test[mask]
    if Zt.shape[0] == 0:
        return 0.0, {}, 0

    emb = head(Zt)
    P = head(proto_hidden)
    # pairwise L2
    d = torch.cdist(emb, P)
    pred = proto_labels[d.argmin(dim=1)]
    correct = (pred == yt).float().mean().item() * 100.0

    per_class: dict[int, float] = {}
    for c in seen_classes:
        m = yt == c
        if m.any():
            per_class[int(c)] = (pred[m] == yt[m]).float().mean().item() * 100.0
    return correct, per_class, int(Zt.shape[0])


def memory_size_summary(memory: dict[int, dict[str, Any]]) -> dict[str, int]:
    n_sup = sum(int(m["support_features"].shape[0]) for m in memory.values())
    n_cls = len(memory)
    return {"num_classes": n_cls, "total_support_vectors": n_sup, "prototypes": n_cls}
