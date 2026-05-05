from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class FusionEncoderOutput:
    fused_node_embeddings: torch.Tensor
    single_edge_representation: torch.Tensor
    mutation_conditioned_nodes: torch.Tensor
    pooling_mask: torch.Tensor
    batch_index: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


class FusionEncoder(nn.Module):
    def __init__(self, *, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fuse_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _pool_nodes(node_embeddings: torch.Tensor, batch_index: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        num_graphs = int(batch_index.max().item()) + 1 if batch_index.numel() > 0 else 0
        hidden_dim = node_embeddings.shape[-1]
        pooled = torch.zeros((num_graphs, hidden_dim), dtype=node_embeddings.dtype, device=node_embeddings.device)
        for graph_id in range(num_graphs):
            graph_nodes = batch_index == graph_id
            selected = graph_nodes & mask
            if not bool(selected.any()):
                selected = graph_nodes
            pooled[graph_id] = node_embeddings[selected].mean(dim=0)
        return pooled

    def forward(
        self,
        *,
        structural_node_embeddings: torch.Tensor,
        sequence_node_embeddings: torch.Tensor,
        mutation_embedding: torch.Tensor,
        batch_index: torch.Tensor,
        mutation_mask: torch.Tensor,
        interface_mask: torch.Tensor | None = None,
    ) -> FusionEncoderOutput:
        if structural_node_embeddings.shape != sequence_node_embeddings.shape:
            raise ValueError("Structural and sequence node embeddings must have the same shape")
        if mutation_embedding.ndim != 2:
            raise ValueError("mutation_embedding must have shape [batch_size, hidden_dim]")

        expanded_mutation = mutation_embedding[batch_index]
        fused = self.fuse_mlp(
            torch.cat([structural_node_embeddings, sequence_node_embeddings, expanded_mutation], dim=-1)
        )
        fused = self.output_norm(fused)

        pooling_mask = mutation_mask.to(dtype=torch.bool)
        if interface_mask is not None:
            pooling_mask = pooling_mask | interface_mask.to(dtype=torch.bool)

        h_e = self._pool_nodes(fused, batch_index, pooling_mask)
        return FusionEncoderOutput(
            fused_node_embeddings=fused,#每个节点的融合嵌入，形状为[num_nodes, hidden_dim]，包含了结构、序列和突变信息的融合表示。
            single_edge_representation=h_e,#每个图的单一边表示，形状为[num_graphs, hidden_dim]，通过对节点嵌入进行池化得到，主要用于捕捉图级别的交互信息。
            mutation_conditioned_nodes=expanded_mutation,#每个节点的突变条件嵌入，形状为[num_nodes, hidden_dim]，是通过将突变嵌入根据batch_index扩展到每个节点得到的，用于在后续层中进行突变条件的特征融合。
            pooling_mask=pooling_mask,
            batch_index=batch_index,
            metadata={
                "fusion_rule": "z_i = MLP([h_struct_i; h_seq_i; m_e])",
                "pooling_rule": "mean pool on mutation|interface mask; fallback to all nodes per graph",
            },
        )
