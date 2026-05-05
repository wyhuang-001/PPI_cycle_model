from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ppi_cycle_v1.config import StageConfigBundle, resolve_repo_path


@dataclass(frozen=True)
class RuntimeLayout:
    stage: int
    run_name: str
    timestamp: str
    run_dir: Path
    log_dir: Path
    checkpoint_dir: Path
    metrics_dir: Path
    config_snapshot_path: Path
    run_metadata_path: Path


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "-" for char in value)


def prepare_runtime_layout(bundle: StageConfigBundle, run_name: str | None = None) -> RuntimeLayout:
    train_cfg = bundle.payload["train"]
    runtime_cfg = train_cfg.get("runtime", {})
    logging_cfg = train_cfg.get("logging", {})

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_name = run_name or runtime_cfg.get("experiment_name") or f"stage{bundle.stage}"
    effective_name = _safe_name(str(base_name))

    output_root = resolve_repo_path(runtime_cfg.get("output_root", "outputs"))
    run_dir = output_root / f"{effective_name}-{timestamp}"
    log_dir = run_dir / logging_cfg.get("log_dirname", "logs")
    checkpoint_dir = run_dir / logging_cfg.get("checkpoint_dirname", "checkpoints")
    metrics_dir = run_dir / logging_cfg.get("metrics_dirname", "metrics")

    for path in (run_dir, log_dir, checkpoint_dir, metrics_dir):
        path.mkdir(parents=True, exist_ok=True)

    return RuntimeLayout(
        stage=bundle.stage,
        run_name=effective_name,
        timestamp=timestamp,
        run_dir=run_dir,
        log_dir=log_dir,
        checkpoint_dir=checkpoint_dir,
        metrics_dir=metrics_dir,
        config_snapshot_path=run_dir / "config_snapshot.json",
        run_metadata_path=run_dir / "run_metadata.json",
    )


def write_config_snapshot(bundle: StageConfigBundle, layout: RuntimeLayout) -> None:
    with layout.config_snapshot_path.open("w", encoding="utf-8") as handle:
        json.dump(bundle.payload, handle, indent=2, ensure_ascii=False)


def write_run_metadata(bundle: StageConfigBundle, layout: RuntimeLayout) -> None:
    train_cfg = bundle.payload["train"]
    logging_cfg = train_cfg.get("logging", {})

    metadata: dict[str, Any] = {
        "stage": bundle.stage,
        "run_name": layout.run_name,
        "timestamp": layout.timestamp,
        "repo_root": str(bundle.repo_root),
        "train_config_path": str(bundle.train_config_path),
        "data_config_path": str(bundle.data_config_path),
        "model_config_path": str(bundle.model_config_path),
        "run_dir": str(layout.run_dir),
        "log_dir": str(layout.log_dir),
        "checkpoint_dir": str(layout.checkpoint_dir),
        "metrics_dir": str(layout.metrics_dir),
        "log_level": logging_cfg.get("log_level", "INFO"),
        "status": "bootstrap_only",
    }

    with layout.run_metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
