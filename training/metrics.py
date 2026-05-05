from __future__ import annotations

from typing import Any

import torch


def _as_float_vector(value: torch.Tensor) -> torch.Tensor:
    return value.detach().flatten().to(dtype=torch.float32, device="cpu")


def _pearson(prediction: torch.Tensor, target: torch.Tensor) -> float:
    if prediction.numel() < 2:
        return float("nan")
    pred_centered = prediction - prediction.mean()
    target_centered = target - target.mean()
    denominator = torch.linalg.vector_norm(pred_centered) * torch.linalg.vector_norm(target_centered)
    if float(denominator) == 0.0:
        return float("nan")
    return float(torch.dot(pred_centered, target_centered) / denominator)


def _rankdata(value: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(value)
    ranks = torch.empty_like(value)
    ranks[order] = torch.arange(value.numel(), dtype=value.dtype)
    return ranks


def _r2_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    if prediction.numel() == 0:
        return float("nan")
    residual_sum = torch.sum((prediction - target).square())
    total_sum = torch.sum((target - target.mean()).square())
    if float(total_sum) == 0.0:
        return float("nan")
    return float(1.0 - residual_sum / total_sum)


def compute_regression_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    loss: float | None = None,
) -> dict[str, Any]:
    prediction = _as_float_vector(prediction)
    target = _as_float_vector(target)
    error = prediction - target

    metrics: dict[str, Any] = {
        "count": int(prediction.numel()),
        "mae": float(error.abs().mean()) if prediction.numel() else float("nan"),
        "rmse": float(torch.sqrt(torch.mean(error.square()))) if prediction.numel() else float("nan"),
        "mse": float(torch.mean(error.square())) if prediction.numel() else float("nan"),
        "r2": _r2_score(prediction, target),
        "pearson": _pearson(prediction, target),
        "spearman": _pearson(_rankdata(prediction), _rankdata(target)) if prediction.numel() >= 2 else float("nan"),
        "prediction_mean": float(prediction.mean()) if prediction.numel() else float("nan"),
        "prediction_std": float(prediction.std(unbiased=False)) if prediction.numel() else float("nan"),
        "target_mean": float(target.mean()) if target.numel() else float("nan"),
        "target_std": float(target.std(unbiased=False)) if target.numel() else float("nan"),
    }
    if loss is not None:
        metrics["loss"] = float(loss)
    return metrics


def merge_metric_sums(metric_sums: dict[str, float], batch_metrics: dict[str, Any]) -> None:
    count = int(batch_metrics.get("count", 0))
    for key in ("mae", "mse"):
        value = batch_metrics.get(key)
        if value == value:
            metric_sums[key] = metric_sums.get(key, 0.0) + float(value) * count
    metric_sums["count"] = metric_sums.get("count", 0.0) + count


def finalize_metric_sums(metric_sums: dict[str, float], prediction: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
    count = int(metric_sums.get("count", 0.0))
    metrics = compute_regression_metrics(prediction, target)
    if count:
        metrics["mae"] = metric_sums.get("mae", 0.0) / count
        mse = metric_sums.get("mse", 0.0) / count
        metrics["mse"] = mse
        metrics["rmse"] = mse**0.5
    return metrics
