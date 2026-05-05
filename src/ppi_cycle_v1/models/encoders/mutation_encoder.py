from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class MutationEncoderOutput:
    mutation_embedding: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


class MutationEncoder(nn.Module):
    def __init__(self, *, input_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, mutation_feat: torch.Tensor) -> MutationEncoderOutput:
        if mutation_feat.ndim == 1:
            mutation_feat = mutation_feat.unsqueeze(0)#如果输入的mutation_feat是一维张量（即单个样本的特征），则使用unsqueeze(0)将其转换为二维张量，添加一个批次维度，使其形状变为[1, feature_dim]。这样可以确保后续的线性层和归一化层能够正确处理输入，无论是单个样本还是批量样本。    
        embedding = self.output_norm(self.projection(mutation_feat))
        return MutationEncoderOutput(
            mutation_embedding=embedding,
            metadata={"projection_rule": "MLP mutation conditioning projection to hidden_dim"},
        )
