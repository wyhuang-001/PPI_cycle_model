from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class Stage1LossOutput:
    total_loss: torch.Tensor
    supervised_loss: torch.Tensor
    uncertainty_regularizer: torch.Tensor
    per_sample_base_loss: torch.Tensor
    weighted_per_sample_loss: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


class Stage1SupervisionLoss(nn.Module):
    def __init__(
        self,
        *,
        base_loss: str = "huber",
        huber_delta: float = 1.0,
        use_uncertainty_weighting: bool = False,
        uncertainty_lambda: float = 0.05,
    ) -> None:
        super().__init__()
        if base_loss not in {"huber", "mse"}:
            raise ValueError("base_loss must be either 'huber' or 'mse'")
        self.base_loss = base_loss
        self.huber_delta = huber_delta
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.uncertainty_lambda = uncertainty_lambda
        self._huber = nn.HuberLoss(delta=huber_delta, reduction="none")
        self._mse = nn.MSELoss(reduction="none")

    def _compute_base_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.base_loss == "huber":
            return self._huber(prediction, target)
        return self._mse(prediction, target)

    def forward(
        self,
        *,
        prediction: torch.Tensor,
        target: torch.Tensor,
        uncertainty_log_scale: torch.Tensor,
    ) -> Stage1LossOutput:
        target = target.to(dtype=prediction.dtype)
        base_loss = self._compute_base_loss(prediction, target)

        if self.use_uncertainty_weighting:
            precision = torch.exp(-uncertainty_log_scale)
            regularizer = self.uncertainty_lambda * uncertainty_log_scale
            total_per_sample = precision * base_loss + regularizer
        else:
            regularizer = torch.zeros_like(base_loss)
            total_per_sample = base_loss
        total_loss = total_per_sample.mean()

        return Stage1LossOutput(
            total_loss=total_loss,
            supervised_loss=base_loss.mean(),
            uncertainty_regularizer=regularizer.mean(),
            per_sample_base_loss=base_loss,
            weighted_per_sample_loss=total_per_sample,
            metadata={
                "base_loss": self.base_loss,
                "uncertainty_rule": (
                    "exp(-s_e) * base_loss + lambda * s_e"
                    if self.use_uncertainty_weighting
                    else "disabled; total_loss is mean base_loss"
                ),
                "use_uncertainty_weighting": self.use_uncertainty_weighting,
                "uncertainty_lambda": self.uncertainty_lambda,
            },
        )
