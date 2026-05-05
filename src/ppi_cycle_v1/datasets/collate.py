from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from ppi_cycle_v1.datasets.skempi_single_edge import GraphData, SingleEdgeSample, validate_single_edge_sample


def _pad_partner_features(tensors: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([tensor.shape[0] for tensor in tensors], dtype=torch.long)
    padded = pad_sequence(tensors, batch_first=True)
    mask = torch.arange(padded.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    return padded, mask, lengths


def _collate_graphs(graphs: Sequence[GraphData]) -> dict[str, torch.Tensor | int | None]:
    node_feat_list: list[torch.Tensor] = []
    edge_index_list: list[torch.Tensor] = []
    edge_feat_list: list[torch.Tensor] = []
    mutation_mask_list: list[torch.Tensor] = []
    interface_mask_list: list[torch.Tensor] = []
    batch_index_list: list[torch.Tensor] = []
    graph_ptr = [0]
    node_offset = 0
    has_edge_feat = all(graph.edge_feat is not None for graph in graphs)
    has_mutation_mask = all(graph.mutation_mask is not None for graph in graphs)
    has_interface_mask = all(graph.interface_mask is not None for graph in graphs)

    for graph_idx, graph in enumerate(graphs):
        num_nodes = graph.node_feat.shape[0]
        node_feat_list.append(graph.node_feat)
        edge_index_list.append(graph.edge_index.to(dtype=torch.long) + node_offset)
        batch_index_list.append(torch.full((num_nodes,), graph_idx, dtype=torch.long))

        if has_edge_feat and graph.edge_feat is not None:
            edge_feat_list.append(graph.edge_feat)
        if has_mutation_mask and graph.mutation_mask is not None:
            mutation_mask_list.append(graph.mutation_mask.to(dtype=torch.bool))
        if has_interface_mask and graph.interface_mask is not None:
            interface_mask_list.append(graph.interface_mask.to(dtype=torch.bool))

        node_offset += num_nodes
        graph_ptr.append(node_offset)

    return {
        "node_feat": torch.cat(node_feat_list, dim=0),
        "edge_index": torch.cat(edge_index_list, dim=1),
        "edge_feat": torch.cat(edge_feat_list, dim=0) if has_edge_feat else None,
        "mutation_mask": torch.cat(mutation_mask_list, dim=0) if has_mutation_mask else None,
        "interface_mask": torch.cat(interface_mask_list, dim=0) if has_interface_mask else None,
        "batch_index": torch.cat(batch_index_list, dim=0),
        "graph_ptr": torch.tensor(graph_ptr, dtype=torch.long),
        "num_graphs": len(graphs),
    }


def collate_single_edge(samples: Sequence[SingleEdgeSample]) -> dict[str, object]:
    """Collate validated stage-1 single-edge samples into a stable batch dict.

    Returned fields:
    - graph_data:
      - node_feat: [total_nodes, node_dim]
      - edge_index: [2, total_edges]
      - edge_feat: [total_edges, edge_dim] or None
      - mutation_mask: [total_nodes] or None
      - interface_mask: [total_nodes] or None
      - batch_index: [total_nodes]
      - graph_ptr: [batch_size + 1]
    - seq_pair:
      - partner_a: [batch_size, max_len_a, ...]
      - partner_a_mask: [batch_size, max_len_a]
      - partner_a_lengths: [batch_size]
      - partner_b: [batch_size, max_len_b, ...]
      - partner_b_mask: [batch_size, max_len_b]
      - partner_b_lengths: [batch_size]
    - mutation_feat: [batch_size, mutation_dim]
    - target_ddg: [batch_size]
    - sample_id: list[str]
    - reverse_pair_id: list[str | None]
    """

    if not samples:
        raise ValueError("collate_single_edge requires at least one sample")

    validated_samples = [validate_single_edge_sample(sample) for sample in samples]
    graphs = [sample.graph_data for sample in validated_samples]
    partner_a_tensors = [sample.seq_pair.partner_a for sample in validated_samples]
    partner_b_tensors = [sample.seq_pair.partner_b for sample in validated_samples]

    partner_a, partner_a_mask, partner_a_lengths = _pad_partner_features(partner_a_tensors)
    partner_b, partner_b_mask, partner_b_lengths = _pad_partner_features(partner_b_tensors)

    mutation_feat = torch.stack([sample.mutation_feat for sample in validated_samples], dim=0)
    target_ddg = torch.stack(
        [sample.target_ddg.reshape(1).to(dtype=torch.float32) for sample in validated_samples],
        dim=0,
    ).reshape(-1)

    return {
        "graph_data": _collate_graphs(graphs),
        "seq_pair": {
            "partner_a": partner_a,
            "partner_a_mask": partner_a_mask,
            "partner_a_lengths": partner_a_lengths,
            "partner_b": partner_b,
            "partner_b_mask": partner_b_mask,
            "partner_b_lengths": partner_b_lengths,
        },
        "mutation_feat": mutation_feat,
        "target_ddg": target_ddg,
        "sample_id": [sample.sample_id for sample in validated_samples],
        "reverse_pair_id": [sample.reverse_pair_id for sample in validated_samples],
    }
