from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class SingleEdgeHeadOutput:
    single_edge_representation: torch.Tensor
    ddg_prediction: torch.Tensor
    uncertainty_log_scale: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


class SingleEdgeHead(nn.Module):
    def __init__(self, *, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.prediction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, single_edge_representation: torch.Tensor) -> SingleEdgeHeadOutput:
        ddg_prediction = self.prediction_head(single_edge_representation).squeeze(-1)
        uncertainty_log_scale = self.uncertainty_head(single_edge_representation).squeeze(-1)
        return SingleEdgeHeadOutput(
            single_edge_representation=single_edge_representation,
            ddg_prediction=ddg_prediction,
            uncertainty_log_scale=uncertainty_log_scale,
            metadata={
                "prediction_contract": "{h_e, y_e, s_e}",
                "uncertainty_semantics": "s_e is a lightweight log-scale uncertainty signal",
            },
        )
