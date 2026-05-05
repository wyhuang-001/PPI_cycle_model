from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ppi_cycle_v1.datasets import SKEMPI2SingleEdgeTableDataset


DEFAULT_TABLES = {
    "train": "../data/skempi2_single_edge/single_mutation_edges_train.csv",
    "val": "../data/skempi2_single_edge/single_mutation_edges_val.csv",
    "test": "../data/skempi2_single_edge/single_mutation_edges_test.csv",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scan prepared SKEMPI2 single-edge rows for constructability.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=sorted(DEFAULT_TABLES))
    parser.add_argument("--max-samples", type=int, default=None, help="Limit rows per split for smoke scans.")
    parser.add_argument("--output-dir", default="../data/skempi2_single_edge", help="Output directory for reports.")
    parser.add_argument("--write-usable", action="store_true", help="Write *_usable.csv files excluding failed rows.")
    return parser


def _repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _row_context(frame: pd.DataFrame, index: int) -> dict[str, Any]:
    row = frame.iloc[index]
    return {
        "source_index": int(index),
        "sample_id": row.get("sample_id"),
        "source_table": row.get("source_table"),
        "pdb_complex_id": row.get("pdb_complex_id"),
        "base_pdb_id": row.get("base_pdb_id"),
        "mutation": row.get("mutation"),
        "edge_role": row.get("edge_role"),
        "edge_family": row.get("edge_family"),
        "template_pdb_path": row.get("template_pdb_path"),
        "label_kcal_mol": row.get("label_kcal_mol"),
        "split": row.get("split"),
    }


def scan_split(split: str, *, max_samples: int | None, output_dir: Path, write_usable: bool) -> dict[str, Any]:
    table_path = _repo_path(DEFAULT_TABLES[split])
    frame = pd.read_csv(table_path)
    limit = min(max_samples, len(frame)) if max_samples is not None else len(frame)
    dataset = SKEMPI2SingleEdgeTableDataset(table_path, repo_root=REPO_ROOT, max_samples=limit)

    successes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    started = time.time()

    for index in range(limit):
        context = _row_context(frame, index)
        try:
            sample = dataset[index]
            successes.append(
                {
                    **context,
                    "node_count": int(sample.graph_data.node_feat.shape[0]),
                    "edge_count": int(sample.graph_data.edge_index.shape[1]),
                    "node_dim": int(sample.graph_data.node_feat.shape[1]),
                    "edge_dim": int(sample.graph_data.edge_feat.shape[1]) if sample.graph_data.edge_feat is not None else None,
                    "mutation_dim": int(sample.mutation_feat.shape[0]),
                    "target_ddg": float(sample.target_ddg),
                }
            )
        except Exception as exc:  # noqa: BLE001 - scanner must record all row-level failures.
            failures.append(
                {
                    **context,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    success_path = output_dir / f"scan_report_{split}.csv"
    failure_path = output_dir / f"scan_failures_{split}.csv"
    pd.DataFrame(successes).to_csv(success_path, index=False)
    pd.DataFrame(failures).to_csv(failure_path, index=False)

    usable_path = None
    if write_usable:
        failed_indices = {item["source_index"] for item in failures}
        usable = frame.iloc[[idx for idx in range(limit) if idx not in failed_indices]].copy()
        if limit < len(frame):
            usable = pd.concat([usable, frame.iloc[limit:]], ignore_index=True)
        usable_path = output_dir / f"single_mutation_edges_{split}_usable.csv"
        usable.to_csv(usable_path, index=False)

    elapsed = time.time() - started
    return {
        "split": split,
        "table_path": str(table_path),
        "scanned_rows": int(limit),
        "total_rows": int(len(frame)),
        "success_count": len(successes),
        "failure_count": len(failures),
        "failure_rate": len(failures) / max(limit, 1),
        "elapsed_seconds": elapsed,
        "success_report": str(success_path),
        "failure_report": str(failure_path),
        "usable_table": str(usable_path) if usable_path else None,
        "failure_types": pd.Series([item["error_type"] for item in failures]).value_counts().to_dict()
        if failures
        else {},
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = _repo_path(args.output_dir)
    summaries = [
        scan_split(split, max_samples=args.max_samples, output_dir=output_dir, write_usable=args.write_usable)
        for split in args.splits
    ]
    summary = {
        "max_samples_per_split": args.max_samples,
        "splits": summaries,
        "total_scanned_rows": sum(item["scanned_rows"] for item in summaries),
        "total_success_count": sum(item["success_count"] for item in summaries),
        "total_failure_count": sum(item["failure_count"] for item in summaries),
    }
    summary["total_failure_rate"] = summary["total_failure_count"] / max(summary["total_scanned_rows"], 1)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "scan_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
