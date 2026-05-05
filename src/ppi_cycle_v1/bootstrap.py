from __future__ import annotations

from pathlib import Path

from ppi_cycle_v1.config import StageConfigBundle
from ppi_cycle_v1.runtime import RuntimeLayout


def _relativize(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def build_bootstrap_summary(
    stage: int,
    bundle: StageConfigBundle,
    run_name: str | None,
    layout: RuntimeLayout | None = None,
) -> str:
    effective_run_name = run_name or (layout.run_name if layout is not None else f"stage{stage}-bootstrap")
    train_cfg = bundle.payload["train"]
    data_cfg = bundle.payload["data"]
    model_cfg = bundle.payload["model"]

    summary_lines = [
        f"ppi_cycle_v1 stage-{stage} bootstrap summary",
        f"run_name: {effective_run_name}",
        f"repo_root: {bundle.repo_root}",
        f"train_config: {_relativize(bundle.train_config_path, bundle.repo_root)}",
        f"data_config: {_relativize(bundle.data_config_path, bundle.repo_root)}",
        f"model_config: {_relativize(bundle.model_config_path, bundle.repo_root)}",
        f"dataset_root: {data_cfg.get('dataset_root', 'unset')}",
        f"model_route: {model_cfg.get('model', {}).get('route', 'unset')}",
        f"hidden_dim: {model_cfg.get('model', {}).get('hidden_dim', 'unset')}",
        f"batch_size: {train_cfg.get('train', {}).get('batch_size', 'unset')}",
        f"epochs: {train_cfg.get('train', {}).get('epochs', 'unset')}",
        f"learning_rate: {train_cfg.get('train', {}).get('lr', 'unset')}",
    ]

    if layout is not None:
        summary_lines.extend(
            [
                f"run_dir: {_relativize(layout.run_dir, bundle.repo_root)}",
                f"log_dir: {_relativize(layout.log_dir, bundle.repo_root)}",
                f"checkpoint_dir: {_relativize(layout.checkpoint_dir, bundle.repo_root)}",
                f"metrics_dir: {_relativize(layout.metrics_dir, bundle.repo_root)}",
            ]
        )

    if stage == 2:
        summary_lines.extend(
            [
                f"lambda_cycle: {train_cfg.get('train', {}).get('lambda_cycle', 'unset')}",
                f"lambda_anchor: {train_cfg.get('train', {}).get('lambda_anchor', 'unset')}",
            ]
        )

    return "\n".join(summary_lines)
