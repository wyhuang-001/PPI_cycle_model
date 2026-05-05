from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from ppi_cycle_v1.models.losses import Stage1SupervisionLoss
from training.metrics import compute_regression_metrics


@dataclass(frozen=True)
class EvaluationOutput:
    metrics: dict[str, Any]
    predictions: torch.Tensor
    targets: torch.Tensor
    representations: torch.Tensor
    uncertainty_log_scale: torch.Tensor
    sample_ids: list[str]


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    def move(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, dict):
            return {key: move(inner) for key, inner in value.items()}
        return value

    return {key: move(value) for key, value in batch.items()}


@torch.no_grad()
def evaluate_stage1(
    *,
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: Stage1SupervisionLoss,
    device: torch.device,
) -> EvaluationOutput:
    model.eval()
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    representations: list[torch.Tensor] = []
    uncertainties: list[torch.Tensor] = []
    sample_ids: list[str] = []
    weighted_loss_sum = 0.0
    count = 0

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        output = model(batch)
        loss_output = loss_fn(
            prediction=output.ddg_prediction,
            target=batch["target_ddg"],
            uncertainty_log_scale=output.uncertainty_log_scale,
        )

        batch_count = int(batch["target_ddg"].numel())
        weighted_loss_sum += float(loss_output.total_loss.detach().cpu()) * batch_count
        count += batch_count
        predictions.append(output.ddg_prediction.detach().cpu())
        targets.append(batch["target_ddg"].detach().cpu())
        representations.append(output.single_edge_representation.detach().cpu())
        uncertainties.append(output.uncertainty_log_scale.detach().cpu())
        sample_ids.extend(str(item) for item in batch.get("sample_id", []))

    prediction_tensor = torch.cat(predictions, dim=0) if predictions else torch.empty(0)
    target_tensor = torch.cat(targets, dim=0) if targets else torch.empty(0)
    metrics = compute_regression_metrics(
        prediction_tensor,
        target_tensor,
        loss=weighted_loss_sum / max(count, 1),
    )

    return EvaluationOutput(
        metrics=metrics,
        predictions=prediction_tensor,
        targets=target_tensor,
        representations=torch.cat(representations, dim=0) if representations else torch.empty(0),
        uncertainty_log_scale=torch.cat(uncertainties, dim=0) if uncertainties else torch.empty(0),
        sample_ids=sample_ids,
    )
