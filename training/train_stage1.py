from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, random_split

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ppi_cycle_v1.config import load_stage_bundle, resolve_repo_path
from ppi_cycle_v1.datasets import (
    GraphData,
    SKEPMISingleEdgeDataset,
    SKEMPI2SingleEdgeTableDataset,
    SequencePair,
    SingleEdgeSample,
    collate_single_edge,
)
from ppi_cycle_v1.models import Stage1Model, Stage1SupervisionLoss
from ppi_cycle_v1.runtime import prepare_runtime_layout, write_config_snapshot, write_run_metadata
from training.evaluator import evaluate_stage1, move_batch_to_device
from training.metrics import compute_regression_metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run stage-1 single-edge training.")
    parser.add_argument("--config", default="configs/train_stage1.yaml", help="Path to stage-1 train config YAML.")
    parser.add_argument("--data-config", default="configs/data.yaml", help="Path to shared data config YAML.")
    parser.add_argument("--model-config", default="configs/model_v1.yaml", help="Path to model config YAML.")
    parser.add_argument("--run-name", default=None, help="Optional run name.")
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda.")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.epochs from config.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train.batch_size from config.")
    parser.add_argument(
        "--accumulation-steps",
        type=int,
        default=None,
        help="Accumulate gradients across this many mini-batches before optimizer.step().",
    )
    parser.add_argument("--synthetic-samples", type=int, default=64, help="Synthetic samples used when no table is configured.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Limit real train samples for smoke runs.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Limit real validation samples for smoke runs.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Limit real test samples for smoke runs.")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Validation split fraction.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--loss", choices=("huber", "mse"), default=None, help="Stage-1 supervised loss.")
    parser.add_argument("--huber-delta", type=float, default=None, help="Huber loss delta.")
    parser.set_defaults(use_uncertainty_loss=None)
    parser.add_argument("--use-uncertainty-loss", action="store_true", help="Enable uncertainty-weighted loss.")
    parser.add_argument("--no-uncertainty-loss", dest="use_uncertainty_loss", action="store_false")
    parser.add_argument("--uncertainty-lambda", type=float, default=None, help="Uncertainty regularizer weight.")
    parser.add_argument("--early-stop-patience", type=int, default=None, help="Stop after this many non-improving epochs.")
    parser.add_argument("--export-stage2-cache", action="store_true", default=True, help="Export h_e/y_e/s_e cache.")
    parser.add_argument("--no-export-stage2-cache", dest="export_stage2_cache", action="store_false")
    return parser


def _synthetic_sample(index: int, *, node_dim: int, edge_dim: int, mutation_dim: int) -> SingleEdgeSample:
    num_nodes = 8 + (index % 5)
    node_feat = torch.randn(num_nodes, node_dim, dtype=torch.float32)
    residue_index = index % min(20, node_dim)
    node_feat[:, : min(20, node_dim)] = 0.0
    for node_idx in range(num_nodes):
        node_feat[node_idx, (residue_index + node_idx) % min(20, node_dim)] = 1.0

    edge_pairs = [(src, dst) for src in range(num_nodes) for dst in range(num_nodes) if src != dst and abs(src - dst) <= 2]
    if not edge_pairs:
        edge_pairs = [(0, 0)]
    edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
    edge_feat = torch.randn(edge_index.shape[1], edge_dim, dtype=torch.float32)
    mutation_mask = torch.zeros(num_nodes, dtype=torch.bool)
    mutation_mask[index % num_nodes] = True
    interface_mask = torch.zeros(num_nodes, dtype=torch.bool)
    interface_mask[: max(2, num_nodes // 3)] = True

    partner_a = torch.randn(max(4, num_nodes // 2), 21, dtype=torch.float32)
    partner_b = torch.randn(max(4, num_nodes - num_nodes // 2), 21, dtype=torch.float32)
    mutation_feat = torch.randn(mutation_dim, dtype=torch.float32)
    target = 0.15 * node_feat[:, :20].sum() + 0.05 * mutation_feat[:10].sum() + torch.randn((), dtype=torch.float32) * 0.1

    return SingleEdgeSample(
        graph_data=GraphData(
            node_feat=node_feat,
            edge_index=edge_index,
            edge_feat=edge_feat,
            mutation_mask=mutation_mask,
            interface_mask=interface_mask,
        ),
        seq_pair=SequencePair(partner_a=partner_a, partner_b=partner_b),
        mutation_feat=mutation_feat,
        target_ddg=target.reshape(()),
        sample_id=f"synthetic-{index:05d}",
    )


def _build_synthetic_dataset(bundle_payload: dict[str, Any], synthetic_samples: int) -> SKEPMISingleEdgeDataset:
    data_cfg = bundle_payload["data"]
    model_cfg = bundle_payload["model"]["model"]
    samples = [
        _synthetic_sample(
            index,
            node_dim=27,
            edge_dim=20,
            mutation_dim=int(model_cfg.get("mutation_dim", 69)),
        )
        for index in range(synthetic_samples)
    ]
    return SKEPMISingleEdgeDataset(samples)


def _build_datasets(
    bundle: Any,
    *,
    synthetic_samples: int,
    val_fraction: float,
    seed: int,
    max_train_samples: int | None,
    max_val_samples: int | None,
    max_test_samples: int | None,
) -> tuple[Dataset[SingleEdgeSample], Dataset[SingleEdgeSample], Dataset[SingleEdgeSample], Dataset[SingleEdgeSample]]:
    data_cfg = bundle.payload["data"]
    train_table = data_cfg.get("single_edge_train_table")
    val_table = data_cfg.get("single_edge_val_table")
    test_table = data_cfg.get("single_edge_test_table")

    if train_table and val_table:
        train_dataset = SKEMPI2SingleEdgeTableDataset(
            resolve_repo_path(train_table),
            repo_root=bundle.repo_root,
            max_samples=max_train_samples,
        )
        val_dataset = SKEMPI2SingleEdgeTableDataset(
            resolve_repo_path(val_table),
            repo_root=bundle.repo_root,
            max_samples=max_val_samples,
        )
        test_dataset = SKEMPI2SingleEdgeTableDataset(
            resolve_repo_path(test_table or val_table),
            repo_root=bundle.repo_root,
            max_samples=max_test_samples,
        )
        return train_dataset, val_dataset, test_dataset, train_dataset

    dataset = _build_synthetic_dataset(bundle.payload, synthetic_samples=max(synthetic_samples, 4))
    val_size = max(1, int(len(dataset) * val_fraction))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    return train_dataset, val_dataset, val_dataset, dataset


def _infer_dims(dataset: Dataset[SingleEdgeSample]) -> dict[str, int]:
    sample = dataset[0]
    if sample.graph_data.edge_feat is None:
        raise ValueError("Stage-1 training requires edge features")
    return {
        "node_dim": int(sample.graph_data.node_feat.shape[-1]),
        "edge_dim": int(sample.graph_data.edge_feat.shape[-1]),
        "sequence_input_dim": int(sample.seq_pair.partner_a.shape[-1]) if sample.seq_pair.partner_a.ndim == 2 else 21,
        "mutation_dim": int(sample.mutation_feat.shape[-1]),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, ensure_ascii=False, allow_nan=False)


def _save_stage2_cache(path: Path, output: Any) -> None:
    torch.save(
        {
            "sample_id": output.sample_ids,
            "h_e": output.representations,
            "y_e": output.predictions,
            "s_e": output.uncertainty_log_scale,
            "target_ddg": output.targets,
        },
        path,
    )


def _save_prediction_csv(path: Path, output: Any) -> None:
    frame = pd.DataFrame(
        {
            "sample_id": output.sample_ids,
            "target_ddg": output.targets.flatten().tolist(),
            "prediction": output.predictions.flatten().tolist(),
            "error": (output.predictions.flatten() - output.targets.flatten()).tolist(),
            "uncertainty_log_scale": output.uncertainty_log_scale.flatten().tolist(),
        }
    )
    frame.to_csv(path, index=False)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)

    bundle = load_stage_bundle(
        stage=1,
        train_config=args.config,
        data_config=args.data_config,
        model_config=args.model_config,
    )
    layout = prepare_runtime_layout(bundle, run_name=args.run_name)
    write_config_snapshot(bundle, layout)
    write_run_metadata(bundle, layout)

    train_cfg = bundle.payload["train"]["train"]
    model_cfg = bundle.payload["model"]["model"]
    train_dataset, val_dataset, test_dataset, dim_dataset = _build_datasets(
        bundle,
        synthetic_samples=args.synthetic_samples,
        val_fraction=args.val_fraction,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
    )

    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 16))
    accumulation_steps = int(
        args.accumulation_steps if args.accumulation_steps is not None else train_cfg.get("accumulation_steps", 1)
    )
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be >= 1")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_single_edge,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_single_edge,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_single_edge,
    )

    dims = _infer_dims(dim_dataset)
    device = torch.device(args.device)
    model = Stage1Model(
        node_dim=dims["node_dim"],
        edge_dim=dims["edge_dim"],
        sequence_input_dim=dims["sequence_input_dim"],
        mutation_dim=dims["mutation_dim"],
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)
    loss_cfg = train_cfg.get("loss", {})
    loss_name = args.loss if args.loss is not None else loss_cfg.get("base_loss", "huber")
    huber_delta = float(args.huber_delta if args.huber_delta is not None else loss_cfg.get("huber_delta", 1.0))
    use_uncertainty_loss = (
        bool(args.use_uncertainty_loss)
        if args.use_uncertainty_loss is not None
        else bool(loss_cfg.get("use_uncertainty_weighting", False))
    )
    uncertainty_lambda = float(
        args.uncertainty_lambda if args.uncertainty_lambda is not None else loss_cfg.get("uncertainty_lambda", 0.05)
    )
    loss_fn = Stage1SupervisionLoss(
        base_loss=loss_name,
        huber_delta=huber_delta,
        use_uncertainty_weighting=use_uncertainty_loss,
        uncertainty_lambda=uncertainty_lambda,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg.get("lr", 1.0e-4)))

    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []
    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 50))
    early_stop_patience = int(
        args.early_stop_patience if args.early_stop_patience is not None else train_cfg.get("early_stop_patience", 0)
    )
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_predictions: list[torch.Tensor] = []
        epoch_targets: list[torch.Tensor] = []
        epoch_loss_sum = 0.0
        epoch_count = 0
        optimizer.zero_grad(set_to_none=True)

        for step_index, batch in enumerate(train_loader, start=1):
            batch = move_batch_to_device(batch, device)
            output = model(batch)
            loss_output = loss_fn(
                prediction=output.ddg_prediction,
                target=batch["target_ddg"],
                uncertainty_log_scale=output.uncertainty_log_scale,
            )
            (loss_output.total_loss / accumulation_steps).backward()
            if step_index % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            batch_count = int(batch["target_ddg"].numel())
            epoch_loss_sum += float(loss_output.total_loss.detach().cpu()) * batch_count
            epoch_count += batch_count
            epoch_predictions.append(output.ddg_prediction.detach().cpu())
            epoch_targets.append(batch["target_ddg"].detach().cpu())

        if len(train_loader) % accumulation_steps != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        train_metrics = compute_regression_metrics(
            torch.cat(epoch_predictions, dim=0),
            torch.cat(epoch_targets, dim=0),
            loss=epoch_loss_sum / max(epoch_count, 1),
        )
        val_output = evaluate_stage1(model=model, dataloader=val_loader, loss_fn=loss_fn, device=device)
        record = {"epoch": epoch, "train": train_metrics, "val": val_output.metrics}
        history.append(record)

        checkpoint_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_dims": dims,
            "config": bundle.payload,
            "metrics": record,
        }
        torch.save(checkpoint_payload, layout.checkpoint_dir / "last.pt")
        val_loss = float(val_output.metrics["loss"])
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(checkpoint_payload, layout.checkpoint_dir / "best.pt")
        else:
            epochs_without_improvement += 1

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_metrics['loss']:.4f} train_mae={train_metrics['mae']:.4f} "
            f"val_loss={val_output.metrics['loss']:.4f} val_mae={val_output.metrics['mae']:.4f}"
        )
        if early_stop_patience > 0 and epochs_without_improvement >= early_stop_patience:
            print(f"early_stop epoch={epoch:03d} best_epoch={best_epoch:03d} best_val_loss={best_val_loss:.4f}")
            break

    final_eval = evaluate_stage1(model=model, dataloader=val_loader, loss_fn=loss_fn, device=device)
    test_eval = evaluate_stage1(model=model, dataloader=test_loader, loss_fn=loss_fn, device=device)
    best_eval = None
    best_test_eval = None
    best_checkpoint_path = layout.checkpoint_dir / "best.pt"
    if best_checkpoint_path.exists():
        best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(best_checkpoint["model_state_dict"])
        best_eval = evaluate_stage1(model=model, dataloader=val_loader, loss_fn=loss_fn, device=device)
        best_test_eval = evaluate_stage1(model=model, dataloader=test_loader, loss_fn=loss_fn, device=device)

    _save_json(layout.metrics_dir / "history.json", {"history": history})
    final_metrics_payload = {
        "val": final_eval.metrics,
        "test": test_eval.metrics,
        "best_val": best_eval.metrics if best_eval is not None else None,
        "best_test": best_test_eval.metrics if best_test_eval is not None else None,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
    }
    _save_json(layout.metrics_dir / "final_metrics.json", final_metrics_payload)
    _save_prediction_csv(layout.metrics_dir / "predictions_val_last.csv", final_eval)
    _save_prediction_csv(layout.metrics_dir / "predictions_test_last.csv", test_eval)
    if best_eval is not None:
        _save_prediction_csv(layout.metrics_dir / "predictions_val_best.csv", best_eval)
    if best_test_eval is not None:
        _save_prediction_csv(layout.metrics_dir / "predictions_test_best.csv", best_test_eval)
    if args.export_stage2_cache:
        _save_stage2_cache(layout.metrics_dir / "stage2_cache_val.pt", best_eval if best_eval is not None else final_eval)
    _save_json(
        layout.run_metadata_path,
        {
            "stage": 1,
            "run_name": layout.run_name,
            "timestamp": layout.timestamp,
            "repo_root": str(bundle.repo_root),
            "run_dir": str(layout.run_dir),
            "checkpoint_dir": str(layout.checkpoint_dir),
            "metrics_dir": str(layout.metrics_dir),
            "status": "training_completed",
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "final_val_metrics": final_eval.metrics,
            "final_test_metrics": test_eval.metrics,
            "best_val_metrics": best_eval.metrics if best_eval is not None else None,
            "best_test_metrics": best_test_eval.metrics if best_test_eval is not None else None,
        },
    )

    print(f"Run directory: {layout.run_dir}")
    print(f"Best checkpoint: {layout.checkpoint_dir / 'best.pt'}")
    print(f"Final metrics: {layout.metrics_dir / 'final_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
