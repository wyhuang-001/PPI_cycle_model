from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from ppi_cycle_v1.datasets.skempi_single_edge import GraphData


@dataclass(frozen=True)
class WTGraphEncoderOutput:
    node_embeddings: torch.Tensor
    pooled_graph_embeddings: torch.Tensor
    graph_embeddings_from_interface: torch.Tensor
    graph_embeddings_from_global: torch.Tensor
    pooling_mask: torch.Tensor
    batch_index: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


class GraphMessagePassingBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_state: torch.Tensor, edge_index: torch.Tensor, edge_state: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        messages = self.message_mlp(torch.cat([node_state[src], edge_state], dim=-1))

        aggregated = torch.zeros_like(node_state)
        aggregated.index_add_(0, dst, messages)#index_add_函数用于将消息聚合到目标节点上，dst指定了每条边的目标节点索引，messages是每条边的消息张量。函数会将相同目标节点的消息相加，得到每个节点的聚合消息。

        degree = torch.zeros((node_state.shape[0], 1), dtype=node_state.dtype, device=node_state.device)#计算每个节点的度数（即连接到该节点的边的数量），以便后续进行平均聚合。degree张量的形状为[num_nodes, 1]，初始值为0。     
        degree.index_add_(0, dst, torch.ones((dst.shape[0], 1), dtype=node_state.dtype, device=node_state.device))#index_add_函数用于计算每个节点的度数，dst指定了每条边的目标节点索引，torch.ones((dst.shape[0], 1))表示每条边贡献1到目标节点的度数。函数会将相同目标节点的贡献相加，得到每个节点的度数。
        aggregated = aggregated / degree.clamp_min(1.0)#为了避免除以零的情况，使用clamp_min(1.0)将度数最小值限制为1.0。这样，如果一个节点没有连接的边（度数为0），它的聚合消息将保持为0，而不会引发除以零的错误。

        updated = self.update_mlp(torch.cat([node_state, aggregated], dim=-1))#将原始节点状态和聚合消息连接起来，输入到update_mlp中，得到更新后的节点状态。最后，通过残差连接（node_state + updated）和层归一化（self.norm）来得到最终的输出节点状态。这种设计有助于稳定训练并促进信息流动。
        return self.norm(node_state + updated)


class WTGraphEncoder(nn.Module):
    def __init__(
        self,
        *,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        self.node_input = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_input = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [GraphMessagePassingBlock(hidden_dim=hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def _normalize_input(self, graph: GraphData | dict[str, Any]) -> dict[str, torch.Tensor]:
        if isinstance(graph, GraphData):
            node_feat = graph.node_feat
            edge_index = graph.edge_index
            edge_feat = graph.edge_feat
            mutation_mask = graph.mutation_mask
            interface_mask = graph.interface_mask
            batch_index = torch.zeros(node_feat.shape[0], dtype=torch.long, device=node_feat.device)
        elif isinstance(graph, dict):
            node_feat = graph["node_feat"]
            edge_index = graph["edge_index"]
            edge_feat = graph.get("edge_feat")
            mutation_mask = graph.get("mutation_mask")
            interface_mask = graph.get("interface_mask")
            batch_index = graph.get("batch_index")
            if batch_index is None:
                batch_index = torch.zeros(node_feat.shape[0], dtype=torch.long, device=node_feat.device)
        else:
            raise TypeError("graph must be GraphData or a collated graph_data dict")

        if edge_feat is None:
            raise ValueError("WTGraphEncoder requires edge_feat to be present")
        if mutation_mask is None:
            mutation_mask = torch.zeros(node_feat.shape[0], dtype=torch.bool, device=node_feat.device)
        if interface_mask is None:
            interface_mask = torch.zeros(node_feat.shape[0], dtype=torch.bool, device=node_feat.device)

        return {
            "node_feat": node_feat,
            "edge_index": edge_index.to(dtype=torch.long),
            "edge_feat": edge_feat,
            "mutation_mask": mutation_mask.to(dtype=torch.bool),
            "interface_mask": interface_mask.to(dtype=torch.bool),
            "batch_index": batch_index.to(dtype=torch.long),
        }

    @staticmethod
    def _pool_by_mask(node_embeddings: torch.Tensor, batch_index: torch.Tensor, mask: torch.Tensor)                                                                                                                                                                                                                             -> torch.Tensor:
        num_graphs = int(batch_index.max().item()) + 1 if batch_index.numel() > 0 else 0#计算图的数量，方法是找到batch_index中的最大值并加1（因为batch_index是从0开始的）。如果batch_index为空，则num_graphs为0。
        hidden_dim = node_embeddings.shape[-1]#获取节点嵌入的维度，即每个节点的特征维度。
        pooled = torch.zeros((num_graphs, hidden_dim), dtype=node_embeddings.dtype, device=node_embeddings.device)#初始化一个张量pooled，用于存储每个图的池化结果。它的形状为[num_graphs, hidden_dim]，初始值为0。

        for graph_id in range(num_graphs):
            graph_nodes = batch_index == graph_id
            selected = graph_nodes & mask
            if not bool(selected.any()):
                selected = graph_nodes
            pooled[graph_id] = node_embeddings[selected].mean(dim=0)
        return pooled

    def forward(self, graph: GraphData | dict[str, Any]) -> WTGraphEncoderOutput:
        normalized = self._normalize_input(graph)
        node_state = self.node_input(normalized["node_feat"])
        edge_state = self.edge_input(normalized["edge_feat"])

        for layer in self.layers:
            node_state = layer(node_state, normalized["edge_index"], edge_state)

        node_state = self.output_norm(node_state)
        mutation_pool = self._pool_by_mask(node_state, normalized["batch_index"], normalized["mutation_mask"])
        interface_pool = self._pool_by_mask(node_state, normalized["batch_index"], normalized["interface_mask"])
        global_pool = self._pool_by_mask(
            node_state,
            normalized["batch_index"],
            torch.ones_like(normalized["mutation_mask"], dtype=torch.bool),
        )

        return WTGraphEncoderOutput(
            node_embeddings=node_state,
            pooled_graph_embeddings=mutation_pool,
            graph_embeddings_from_interface=interface_pool,
            graph_embeddings_from_global=global_pool,
            pooling_mask=normalized["mutation_mask"],
            batch_index=normalized["batch_index"],
            metadata={
                "pooling_rule": "mean pool on mutation mask; fallback to all nodes per graph",
                "interface_pooling_rule": "mean pool on interface mask; fallback to all nodes per graph",
            },
        )
