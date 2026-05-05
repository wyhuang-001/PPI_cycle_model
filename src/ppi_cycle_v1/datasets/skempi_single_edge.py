from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class GraphData:
    """Residue-level structural graph contract for one single-edge sample.

    Expected tensor shapes:
    - node_feat: [num_nodes, node_dim]
    - edge_index: [2, num_edges]
    - edge_feat: [num_edges, edge_dim] or None
    - mutation_mask: [num_nodes]
    - interface_mask: [num_nodes]
    """

    node_feat: torch.Tensor
    edge_index: torch.Tensor
    edge_feat: torch.Tensor | None = None
    mutation_mask: torch.Tensor | None = None
    interface_mask: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SequencePair:
    """Partner sequence features aligned to one sample.

    Expected tensor shapes:
    - partner_a: [len_a] or [len_a, seq_dim]
    - partner_b: [len_b] or [len_b, seq_dim]
    """

    partner_a: torch.Tensor
    partner_b: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SingleEdgeSample:
    """Canonical stage-1 sample contract.

    Required fields:
    - graph_data
    - seq_pair
    - mutation_feat
    - target_ddg
    - sample_id

    Optional fields:
    - reverse_pair_id
    - metadata
    """

    graph_data: GraphData
    seq_pair: SequencePair
    mutation_feat: torch.Tensor
    target_ddg: torch.Tensor
    sample_id: str
    reverse_pair_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _ensure_tensor(name: str, value: torch.Tensor | None) -> torch.Tensor:
    if value is None or not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    return value


def _validate_graph_data(graph_data: GraphData) -> None:
    node_feat = _ensure_tensor("graph_data.node_feat", graph_data.node_feat)
    edge_index = _ensure_tensor("graph_data.edge_index", graph_data.edge_index)

    if node_feat.ndim != 2:
        raise ValueError("graph_data.node_feat must have shape [num_nodes, node_dim]")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("graph_data.edge_index must have shape [2, num_edges]")
    if edge_index.dtype not in (torch.int32, torch.int64):
        raise TypeError("graph_data.edge_index must use an integer dtype")

    num_nodes = node_feat.shape[0]

    if graph_data.edge_feat is not None:
        edge_feat = _ensure_tensor("graph_data.edge_feat", graph_data.edge_feat)
        if edge_feat.ndim != 2:
            raise ValueError("graph_data.edge_feat must have shape [num_edges, edge_dim]")
        if edge_feat.shape[0] != edge_index.shape[1]:
            raise ValueError("graph_data.edge_feat must align with edge_index columns")

    for mask_name, mask_value in (
        ("graph_data.mutation_mask", graph_data.mutation_mask),
        ("graph_data.interface_mask", graph_data.interface_mask),
    ):
        if mask_value is None:
            continue
        mask = _ensure_tensor(mask_name, mask_value)
        if mask.ndim != 1 or mask.shape[0] != num_nodes:
            raise ValueError(f"{mask_name} must have shape [num_nodes]")


def _validate_sequence_pair(seq_pair: SequencePair) -> None:
    for name, tensor in (
        ("seq_pair.partner_a", seq_pair.partner_a),
        ("seq_pair.partner_b", seq_pair.partner_b),
    ):
        value = _ensure_tensor(name, tensor)
        if value.ndim not in (1, 2):
            raise ValueError(f"{name} must have shape [length] or [length, seq_dim]")

    if seq_pair.partner_a.ndim != seq_pair.partner_b.ndim:
        raise ValueError("seq_pair.partner_a and seq_pair.partner_b must have matching ranks")
    if seq_pair.partner_a.ndim == 2 and seq_pair.partner_a.shape[1] != seq_pair.partner_b.shape[1]:
        raise ValueError("seq_pair partner feature dims must match")


def validate_single_edge_sample(sample: SingleEdgeSample) -> SingleEdgeSample:
    if not isinstance(sample, SingleEdgeSample):
        raise TypeError("sample must be a SingleEdgeSample instance")
    if not sample.sample_id:
        raise ValueError("sample.sample_id must be a non-empty string")

    _validate_graph_data(sample.graph_data)
    _validate_sequence_pair(sample.seq_pair)

    mutation_feat = _ensure_tensor("sample.mutation_feat", sample.mutation_feat)
    if mutation_feat.ndim != 1:
        raise ValueError("sample.mutation_feat must have shape [mutation_dim]")

    target_ddg = _ensure_tensor("sample.target_ddg", sample.target_ddg)
    if target_ddg.numel() != 1:
        raise ValueError("sample.target_ddg must be a scalar tensor or one-element tensor")

    return sample


class SKEPMISingleEdgeDataset(Dataset[SingleEdgeSample]):
    """Minimal dataset wrapper for validated single-edge samples.

    This bootstrap dataset intentionally stays agnostic to WT parsing details.
    Later stories can replace the sample construction logic while keeping the
    output contract unchanged.
    """

    def __init__(self, samples: Iterable[SingleEdgeSample]) -> None:
        self._samples = [validate_single_edge_sample(sample) for sample in samples]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> SingleEdgeSample:
        return self._samples[index]
