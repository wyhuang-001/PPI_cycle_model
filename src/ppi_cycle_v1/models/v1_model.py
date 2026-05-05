from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from ppi_cycle_v1.models.encoders import FusionEncoder, MutationEncoder, SequenceEncoder, WTGraphEncoder
from ppi_cycle_v1.models.heads import SingleEdgeHead


@dataclass(frozen=True)
class Stage1ModelOutput:
    single_edge_representation: torch.Tensor
    ddg_prediction: torch.Tensor
    uncertainty_log_scale: torch.Tensor
    node_embeddings: torch.Tensor
    fused_node_embeddings: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


class Stage1Model(nn.Module):
    """Stage-1 single-edge model for v1.

    This module keeps the existing encoders independent while providing one
    forward contract for training and evaluation.
    """

    def __init__(
        self,
        *,
        node_dim: int,
        edge_dim: int,
        sequence_input_dim: int,
        mutation_dim: int,
        hidden_dim: int,
        graph_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.sequence_input_dim = sequence_input_dim
        self.graph_encoder = WTGraphEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=graph_layers,
            dropout=dropout,
        )
        self.sequence_encoder = SequenceEncoder(input_dim=sequence_input_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.mutation_encoder = MutationEncoder(input_dim=mutation_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.fusion_encoder = FusionEncoder(hidden_dim=hidden_dim, dropout=dropout)
        self.single_edge_head = SingleEdgeHead(hidden_dim=hidden_dim, dropout=dropout)

    def _default_node_sequence_features(self, graph_data: dict[str, Any]) -> torch.Tensor:
        node_feat = graph_data["node_feat"]
        residue_one_hot = node_feat[:, : min(20, node_feat.shape[-1])]
        if residue_one_hot.shape[-1] < 20:
            padding = torch.zeros(
                (node_feat.shape[0], 20 - residue_one_hot.shape[-1]),
                dtype=node_feat.dtype,
                device=node_feat.device,
            )
            residue_one_hot = torch.cat([residue_one_hot, padding], dim=-1)

        graph_ptr = graph_data.get("graph_ptr")
        relative_positions = torch.zeros((node_feat.shape[0], 1), dtype=node_feat.dtype, device=node_feat.device)
        if graph_ptr is not None:
            graph_ptr = graph_ptr.to(device=node_feat.device)
            for start, end in zip(graph_ptr[:-1].tolist(), graph_ptr[1:].tolist()):
                length = max(end - start, 1)
                if length > 1:
                    relative_positions[start:end, 0] = torch.linspace(
                        0.0,
                        1.0,
                        steps=length,
                        dtype=node_feat.dtype,
                        device=node_feat.device,
                    )

        return torch.cat([residue_one_hot, relative_positions], dim=-1)

    def _node_sequence_features(self, batch: dict[str, Any]) -> torch.Tensor:
        graph_data = batch["graph_data"]
        value = batch.get("node_sequence_features")
        if value is None:
            value = graph_data.get("node_sequence_features")
        if value is None:
            value = self._default_node_sequence_features(graph_data)

        if value.shape[-1] != self.sequence_input_dim:
            raise ValueError(
                f"node_sequence_features dim mismatch: expected {self.sequence_input_dim}, got {value.shape[-1]}"
            )
        return value

    def forward(self, batch: dict[str, Any]) -> Stage1ModelOutput:
        graph_data = batch["graph_data"]
        seq_pair = batch["seq_pair"]

        graph_output = self.graph_encoder(graph_data)
        node_sequence_features = self._node_sequence_features(batch)
        sequence_output = self.sequence_encoder(
            node_sequence_features=node_sequence_features,
            partner_a_features=seq_pair["partner_a"],
            partner_b_features=seq_pair["partner_b"],
        )
        mutation_output = self.mutation_encoder(batch["mutation_feat"])

        fusion_output = self.fusion_encoder(
            structural_node_embeddings=graph_output.node_embeddings,
            sequence_node_embeddings=sequence_output.node_sequence_embeddings,
            mutation_embedding=mutation_output.mutation_embedding,
            batch_index=graph_output.batch_index,
            mutation_mask=graph_data["mutation_mask"],
            interface_mask=graph_data.get("interface_mask"),
        )
        head_output = self.single_edge_head(fusion_output.single_edge_representation)

        return Stage1ModelOutput(
            single_edge_representation=fusion_output.single_edge_representation,
            ddg_prediction=head_output.ddg_prediction,
            uncertainty_log_scale=head_output.uncertainty_log_scale,
            node_embeddings=graph_output.node_embeddings,
            fused_node_embeddings=fusion_output.fused_node_embeddings,
            metadata={
                "model_route": "v1_stage1",
                "sequence_feature_source": "batch/default_from_graph_node_features",
            },
        )
