"""Hyperparameters for incremental prototype + OT experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # Paths (relative to repo root or absolute)
    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    data_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "data")
    emb_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "embeddings")
    memory_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "memory")
    model_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "models")

    # Backbone (frozen) — ViT-S/14 → 384-dim tokens pooled
    dinov2_name: str = "dinov2_vits14"
    backbone_dim: int = 384

    # Head
    proj_dim: int = 128

    # Incremental schedule
    num_classes_total: int = 10
    initial_num_classes: int = 2  # start with classes 0,1 then add 2,3,...

    # Memory
    num_support_samples: int = 30
    pca_max_components: int = 10
    sigma_bands: tuple[int, ...] = (1, 2, 3)

    # Training
    lr: float = 1e-3
    batch_size: int = 128
    epochs_per_stage: int = 25
    temperature: float = 0.07
    lambda_ot: float = 1.0

    # OT (POT)
    ot_metric: str = "sqeuclidean"  # for Wasserstein-2; use 'euclidean' for W1-style
    ot_reg: float = 0.01  # Sinkhorn entropic reg (0 = exact EMD for discrete)

    seed: int = 42

    def ensure_dirs(self) -> None:
        for p in (self.data_root, self.emb_dir, self.memory_dir, self.model_dir):
            p.mkdir(parents=True, exist_ok=True)
