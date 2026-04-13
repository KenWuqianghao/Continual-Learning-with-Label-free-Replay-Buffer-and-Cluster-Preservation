from __future__ import annotations

import torch.nn as nn


class IncrementalOTLHead(nn.Module):
    """Trainable linear head on frozen DINO features."""

    def __init__(self, backbone_dim: int, proj_dim: int):
        super().__init__()
        self.net = nn.Linear(backbone_dim, proj_dim, bias=True)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)
