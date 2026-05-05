from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class SequenceEncoderOutput:
    node_sequence_embeddings: torch.Tensor
    partner_a_embeddings: torch.Tensor
    partner_b_embeddings: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


class SequenceEncoder(nn.Module):
    def __init__(self, *, input_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.node_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.partner_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        *,
        node_sequence_features: torch.Tensor,
        partner_a_features: torch.Tensor,
        partner_b_features: torch.Tensor,
    ) -> SequenceEncoderOutput:
        node_embeddings = self.output_norm(self.node_projection(node_sequence_features))
        partner_a_embeddings = self.output_norm(self.partner_projection(partner_a_features))
        partner_b_embeddings = self.output_norm(self.partner_projection(partner_b_features))
        return SequenceEncoderOutput(
            node_sequence_embeddings=node_embeddings,
            partner_a_embeddings=partner_a_embeddings,
            partner_b_embeddings=partner_b_embeddings,
            metadata={"projection_rule": "shared lightweight MLP projection to hidden_dim"},
        )
