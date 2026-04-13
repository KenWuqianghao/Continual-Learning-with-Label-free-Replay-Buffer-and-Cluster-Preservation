"""
Prototype + support sample selection in PCA space (multi-σ along principal axes).

Builds per-class memory:
  {class_id: {"prototype": (D,), "support_features": (Ns, D)}}
in backbone (DINO) feature space.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA


def _dedupe_indices(idxs: list[int], n: int) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for i in idxs:
        if i in seen:
            continue
        seen.add(i)
        out.append(i)
        if len(out) >= n:
            break
    return out


def select_support_indices_pca_sigma(
    embeddings: np.ndarray,
    *,
    n_support: int,
    max_pca_components: int,
    sigma_bands: tuple[int, ...],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    indices into `embeddings` for ~n_support exemplars spanning ±1σ, ±2σ, ±3σ
    along leading PCA axes in score space.
    """
    n, d = embeddings.shape
    if n < 2:
        return np.arange(n, dtype=np.int64)

    k = min(max_pca_components, n - 1, d)
    if k < 1:
        return np.zeros(min(n_support, n), dtype=np.int64)

    X = embeddings.astype(np.float64, copy=False)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    pca = PCA(n_components=k, random_state=0)
    T = pca.fit_transform(Xc)

    candidates: list[int] = []
    for j in range(k):
        col = T[:, j]
        sd = float(np.std(col)) + 1e-8
        for sig in sigma_bands:
            for sign in (-1.0, 1.0):
                target_score = sign * float(sig) * sd
                dist = np.abs(col - target_score)
                candidates.append(int(np.argmin(dist)))

    # Also include points near centroid in score space (spread coverage)
    centroid_scores = T.mean(axis=0)
    dist0 = np.linalg.norm(T - centroid_scores[None, :], axis=1)
    candidates.append(int(np.argmin(dist0)))

    uniq = _dedupe_indices(candidates, n_support)

    if len(uniq) < n_support and rng is not None:
        rest = [i for i in range(n) if i not in set(uniq)]
        rng.shuffle(rest)
        for i in rest:
            uniq.append(i)
            if len(uniq) >= n_support:
                break

    return np.array(uniq[:n_support], dtype=np.int64)


def build_class_memory(
    features: np.ndarray,
    labels: np.ndarray,
    class_id: int,
    *,
    num_support: int,
    pca_max_components: int,
    sigma_bands: tuple[int, ...],
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Single class: centroid prototype + support set in feature space."""
    idx = np.where(labels == class_id)[0]
    if len(idx) == 0:
        raise ValueError(f"No samples for class {class_id}")
    Z = features[idx]
    prototype = Z.mean(axis=0)
    sup_idx_local = select_support_indices_pca_sigma(
        Z,
        n_support=min(num_support, len(Z)),
        max_pca_components=pca_max_components,
        sigma_bands=sigma_bands,
        rng=rng,
    )
    support = Z[sup_idx_local]
    return {
        "class_id": int(class_id),
        "prototype": prototype.astype(np.float32),
        "support_features": support.astype(np.float32),
    }


def memory_dict_to_tensors(
    memory: dict[int, dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack all support features and labels for replay in loss (one block per class order)."""
    feats: list[torch.Tensor] = []
    labs: list[torch.Tensor] = []
    for cid in sorted(memory.keys()):
        m = memory[cid]
        sf = torch.from_numpy(m["support_features"]).to(device)
        feats.append(sf)
        labs.append(torch.full((sf.shape[0],), cid, device=device, dtype=torch.long))
    if not feats:
        return (
            torch.empty(0, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )
    return torch.cat(feats, dim=0), torch.cat(labs, dim=0)


def prototype_matrix(
    memory: dict[int, dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
        Z: (num_classes, D) backbone prototypes
        y: (num_classes,) class ids
    """
    ids = sorted(memory.keys())
    Z = torch.stack([torch.from_numpy(memory[c]["prototype"]).to(device) for c in ids], dim=0)
    y = torch.tensor(ids, device=device, dtype=torch.long)
    return Z, y
