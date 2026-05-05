from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StageConfigBundle:
    stage: int
    repo_root: Path
    train_config_path: Path
    data_config_path: Path
    model_config_path: Path
    payload: dict[str, Any]


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    return (get_repo_root() / path).resolve()


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PyYAML is required to load config files. Install project dependencies first."
        ) from exc

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in config: {path}")

    return data


def load_stage_bundle(
    stage: int,
    train_config: str | Path,
    data_config: str | Path,
    model_config: str | Path,
) -> StageConfigBundle:
    train_path = resolve_repo_path(train_config)
    data_path = resolve_repo_path(data_config)
    model_path = resolve_repo_path(model_config)

    for path in (train_path, data_path, model_path):
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

    payload = {
        "stage": stage,
        "train": _load_yaml(train_path),
        "data": _load_yaml(data_path),
        "model": _load_yaml(model_path),
    }

    return StageConfigBundle(
        stage=stage,
        repo_root=get_repo_root(),
        train_config_path=train_path,
        data_config_path=data_path,
        model_config_path=model_path,
        payload=payload,
    )
