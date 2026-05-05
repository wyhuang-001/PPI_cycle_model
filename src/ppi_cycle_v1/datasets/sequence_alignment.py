from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from ppi_cycle_v1.datasets.interface_builder import (
    InterfaceExtractionResult,
    LocalResidueGraph,
    RESIDUE_ORDER,
    RESIDUE_TO_INDEX,
)
from ppi_cycle_v1.datasets.skempi_single_edge import SequencePair


THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


@dataclass(frozen=True)
class PartnerSequenceContext:
    partner_a_sequence: str
    partner_b_sequence: str
    partner_a_residue_ids: tuple[tuple[str, int, str], ...]
    partner_b_residue_ids: tuple[tuple[str, int, str], ...]
    partner_a_features: torch.Tensor
    partner_b_features: torch.Tensor
    residue_to_sequence_index: dict[tuple[str, int, str], tuple[str, int]]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SequenceAlignmentResult:
    sequence_pair: SequencePair
    node_sequence_features: torch.Tensor
    node_partner_ids: torch.Tensor
    node_sequence_indices: torch.Tensor
    node_residue_ids: tuple[tuple[str, int, str], ...]
    metadata: dict[str, Any] = field(default_factory=dict)


def _encode_partner_residues(
    residue_ids: tuple[tuple[str, int, str], ...],
    residue_names: tuple[str, ...],
) -> torch.Tensor:
    num_residues = len(residue_ids)
    feature_rows: list[list[float]] = []
    for idx, residue_name in enumerate(residue_names):
        residue_one_hot = [0.0] * len(RESIDUE_ORDER)
        residue_idx = RESIDUE_TO_INDEX.get(residue_name)
        if residue_idx is not None:
            residue_one_hot[residue_idx] = 1.0
        relative_position = idx / max(num_residues - 1, 1)
        feature_rows.append(residue_one_hot + [float(relative_position)])
    if not feature_rows:
        return torch.zeros((0, len(RESIDUE_ORDER) + 1), dtype=torch.float32)
    return torch.tensor(feature_rows, dtype=torch.float32)


def build_partner_sequence_context(interface_result: InterfaceExtractionResult) -> PartnerSequenceContext:
    residue_lookup = {residue.residue_id: residue for residue in interface_result.residues}

    partner_a_names = tuple(residue_lookup[residue_id].residue_name for residue_id in interface_result.partner_a_residue_ids)
    partner_b_names = tuple(residue_lookup[residue_id].residue_name for residue_id in interface_result.partner_b_residue_ids)

    partner_a_sequence = "".join(THREE_TO_ONE.get(name, "X") for name in partner_a_names)
    partner_b_sequence = "".join(THREE_TO_ONE.get(name, "X") for name in partner_b_names)

    residue_to_sequence_index: dict[tuple[str, int, str], tuple[str, int]] = {}
    for index, residue_id in enumerate(interface_result.partner_a_residue_ids):
        residue_to_sequence_index[residue_id] = ("partner_a", index)
    for index, residue_id in enumerate(interface_result.partner_b_residue_ids):
        residue_to_sequence_index[residue_id] = ("partner_b", index)

    partner_a_features = _encode_partner_residues(interface_result.partner_a_residue_ids, partner_a_names)
    partner_b_features = _encode_partner_residues(interface_result.partner_b_residue_ids, partner_b_names)

    return PartnerSequenceContext(
        partner_a_sequence=partner_a_sequence,
        partner_b_sequence=partner_b_sequence,
        partner_a_residue_ids=interface_result.partner_a_residue_ids,
        partner_b_residue_ids=interface_result.partner_b_residue_ids,
        partner_a_features=partner_a_features,
        partner_b_features=partner_b_features,
        residue_to_sequence_index=residue_to_sequence_index,
        metadata={
            "feature_schema": "[20 residue one-hot] + [relative_position]",
            "partner_a_length": len(interface_result.partner_a_residue_ids),
            "partner_b_length": len(interface_result.partner_b_residue_ids),
        },
    )


def align_sequence_features_to_graph(
    local_graph: LocalResidueGraph,
    sequence_context: PartnerSequenceContext,
) -> SequenceAlignmentResult:
    node_feature_rows: list[torch.Tensor] = []
    node_partner_ids: list[int] = []
    node_sequence_indices: list[int] = []
    mapping_summary: list[dict[str, Any]] = []

    for residue_id, partner_id in zip(local_graph.node_ids, local_graph.partner_ids.tolist()):
        if residue_id not in sequence_context.residue_to_sequence_index:
            raise ValueError(f"Graph node residue not present in sequence context: {residue_id}")

        partner_name, sequence_index = sequence_context.residue_to_sequence_index[residue_id]
        if partner_id == 0 and partner_name != "partner_a":
            raise ValueError(f"Partner mismatch for residue {residue_id}: graph expects partner_a, got {partner_name}")
        if partner_id == 1 and partner_name != "partner_b":
            raise ValueError(f"Partner mismatch for residue {residue_id}: graph expects partner_b, got {partner_name}")

        source_features = (
            sequence_context.partner_a_features if partner_name == "partner_a" else sequence_context.partner_b_features
        )
        node_feature_rows.append(source_features[sequence_index])
        node_partner_ids.append(partner_id)
        node_sequence_indices.append(sequence_index)
        mapping_summary.append(
            {
                "residue_id": residue_id,
                "partner_name": partner_name,
                "sequence_index": sequence_index,
            }
        )

    node_sequence_features = torch.stack(node_feature_rows, dim=0) if node_feature_rows else torch.zeros(
        (0, sequence_context.partner_a_features.shape[1] if sequence_context.partner_a_features.numel() else len(RESIDUE_ORDER) + 1),
        dtype=torch.float32,
    )

    return SequenceAlignmentResult(
        sequence_pair=SequencePair(
            partner_a=sequence_context.partner_a_features,
            partner_b=sequence_context.partner_b_features,
            metadata={
                "partner_a_sequence": sequence_context.partner_a_sequence,
                "partner_b_sequence": sequence_context.partner_b_sequence,
                "residue_to_sequence_index": sequence_context.residue_to_sequence_index,
            },
        ),
        node_sequence_features=node_sequence_features,
        node_partner_ids=torch.tensor(node_partner_ids, dtype=torch.long),
        node_sequence_indices=torch.tensor(node_sequence_indices, dtype=torch.long),
        node_residue_ids=local_graph.node_ids,
        metadata={
            "mapping_summary": mapping_summary,
            "feature_schema": sequence_context.metadata.get("feature_schema"),
        },
    )
