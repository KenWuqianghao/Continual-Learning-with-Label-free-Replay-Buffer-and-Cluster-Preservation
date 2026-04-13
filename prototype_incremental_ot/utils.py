"""Dataset helpers and device utilities."""

from __future__ import annotations

import random
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_class_indices(labels: np.ndarray | torch.Tensor, class_ids: Sequence[int]) -> list[int]:
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    class_ids_set = set(int(c) for c in class_ids)
    return [i for i, y in enumerate(labels) if int(y) in class_ids_set]


def get_class_subset(dataset: Dataset, class_ids: Sequence[int]) -> Subset:
    """Return a Subset of `dataset` containing only samples whose label is in `class_ids`."""
    if hasattr(dataset, "targets"):
        targets = np.array(dataset.targets)
    elif hasattr(dataset, "labels"):
        targets = np.array(dataset.labels)
    else:
        raise ValueError("dataset must have .targets or .labels")
    idx = get_class_indices(targets, class_ids)
    return Subset(dataset, idx)


def get_class_mask(labels: torch.Tensor, class_ids: Sequence[int]) -> torch.Tensor:
    m = torch.zeros(labels.shape[0], dtype=torch.bool, device=labels.device)
    for c in class_ids:
        m |= labels == int(c)
    return m
