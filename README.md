# ppi_cycle_v1

PPI mutation effect prediction project for the `v1` route:

- WT-only backbone
- mutation-aware conditioning
- single-edge `ddG` prediction
- cycle-consistency correction on 4-edge thermodynamic loops

## Project Scope

This repository stores the actual implementation code.

Project-level planning and BMad/OpenClaw orchestration live one level up in:

- `/mnt/f/doctoral_period_huangwy/博士课题/RBFE_pro_mutan_AI/PPI_model_hwy`

## Initial Layout

```text
ppi_cycle_v1/
├── configs/
├── datasets/
├── models/
├── training/
├── utils/
└── src/ppi_cycle_v1/
```

## Environment

- Python `>=3.10`
- PyTorch `>=2.3`
- Core config/data utilities: `numpy`, `pandas`, `pyyaml`, `tqdm`

Suggested local setup:

```bash
cd /mnt/f/doctoral_period_huangwy/博士课题/RBFE_pro_mutan_AI/PPI_model_hwy/ppi_cycle_v1
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

This bootstrap only defines the runtime surface. Real model training will be implemented in later stories.

## Current CLI Entrypoints

Top-level package CLI:

```bash
python -m ppi_cycle_v1 --help
python -m ppi_cycle_v1 train-stage1 --help
python -m ppi_cycle_v1 train-stage2 --help
```

Direct training wrappers that work from the repository root without installation:

```bash
python training/train_stage1.py --help
python training/train_stage2.py --help
```

Console scripts after `pip install -e .`:

```bash
ppi-cycle-v1 --help
ppi-cycle-train-stage1 --help
ppi-cycle-train-stage2 --help
```

Stage-1 now has a runnable train/validation loop. Stage-2 is still a bootstrap entrypoint.

By default, stage bootstrap commands also create a run directory under `outputs/` with:

- `logs/`
- `checkpoints/`
- `metrics/`
- `config_snapshot.json`
- `run_metadata.json`

## Config Surface

- `configs/data.yaml`: dataset root and table paths
- `configs/model_v1.yaml`: current `v1` model hyperparameters
- `configs/train_stage1.yaml`: stage-1 training defaults
- `configs/train_stage2.yaml`: stage-2 training defaults

## Stage-1 Sample Contract

`Story 1.2` fixes the canonical single-edge sample schema in `src/ppi_cycle_v1/datasets/skempi_single_edge.py`.

Required sample fields:

- `graph_data`
- `seq_pair`
- `mutation_feat`
- `target_ddg`
- `sample_id`

Optional sample fields:

- `reverse_pair_id`
- `metadata`

Expected graph fields:

- `node_feat`: `[num_nodes, node_dim]`
- `edge_index`: `[2, num_edges]`
- `edge_feat`: `[num_edges, edge_dim]` or `None`
- `mutation_mask`: `[num_nodes]` or `None`
- `interface_mask`: `[num_nodes]` or `None`

Expected sequence fields:

- `partner_a`: `[len_a]` or `[len_a, seq_dim]`
- `partner_b`: `[len_b]` or `[len_b, seq_dim]`

Batch collation is implemented in `src/ppi_cycle_v1/datasets/collate.py` via `collate_single_edge`, which returns:

- merged graph tensors with `batch_index` and `graph_ptr`
- padded partner A/B sequence features with masks and lengths
- stacked `mutation_feat`
- vectorized `target_ddg`
- `sample_id` and `reverse_pair_id` lists

## Runtime Output Convention

`Story 1.3` defines a shared output layout for stage-1 and stage-2 bootstrap runs:

```text
outputs/
└── <experiment-name>-<timestamp>/
    ├── logs/
    ├── checkpoints/
    ├── metrics/
    ├── config_snapshot.json
    └── run_metadata.json
```

Relevant config sections:

- `runtime.output_root`
- `runtime.experiment_name`
- `runtime.save_config_snapshot`
- `runtime.save_run_metadata`
- `logging.log_dirname`
- `logging.checkpoint_dirname`
- `logging.metrics_dirname`
- `logging.log_level`

## WT Interface Parsing

`Story 2.1` adds a residue-level WT complex parser and interface extractor in `src/ppi_cycle_v1/datasets/interface_builder.py`.

Current responsibilities:

- parse a WT PDB file into residue records
- split residues into partner A / partner B chain groups
- identify interface residues by minimum heavy-atom distance cutoff
- report mutation hits and missing-residue warnings

Current main API:

- `parse_wt_complex(...)`
- `extract_interface_residues(...)`

Main output object:

- `InterfaceExtractionResult`
  - `residues`
  - `partner_a_residue_ids`
  - `partner_b_residue_ids`
  - `interface_residue_ids`
  - `interface_mask`
  - `mutation_hits`
  - `warnings`

## Mutation-Centered Local Graph

`Story 2.2` extends `src/ppi_cycle_v1/datasets/interface_builder.py` with mutation-centered local graph construction.

Current main API:

- `build_local_graph_features(...)`
- `build_interface_graph(...)`
- `to_graph_data(...)`

Selection rule:

- always include mutation residues
- include residues within `local_radius` of any mutation residue
- include interface residues within `interface_expansion_radius` of any mutation residue

Current local-graph outputs:

- `node_features`
- `edge_index`
- `edge_features`
- `mutation_site_mask`
- `interface_mask`
- `partner_ids`
- `node_ids`
- `chain_ids`
- `node_positions`

Current feature convention:

- node features:
  - `20` residue-type one-hot
  - `2` partner one-hot
  - `interface flag`
  - `mutation flag`
  - `anchor xyz`
- edge features:
  - `distance`
  - `sequence_gap`
  - `same_chain`
  - `cross_chain`
  - `RBF(distance)`

## Sequence Alignment To Graph Nodes

`Story 2.3` adds a dedicated alignment helper in `src/ppi_cycle_v1/datasets/sequence_alignment.py`.

Current main API:

- `build_partner_sequence_context(...)`
- `align_sequence_features_to_graph(...)`

Current responsibilities:

- build partner A / partner B residue sequences from WT residue records
- build explicit `residue_id -> (partner_name, sequence_index)` mapping
- generate lightweight residue-level sequence features
- align graph `node_ids` to sequence indices with explicit mismatch checks

Current feature convention:

- partner sequence feature: `[20 residue one-hot] + [relative_position]`
- aligned node sequence feature: same feature copied from the matched partner residue index

Current main outputs:

- `PartnerSequenceContext`
- `SequenceAlignmentResult`
- `SequencePair`

## Mutation Condition Encoding

`Story 2.4` adds explicit mutation conditioning in `src/ppi_cycle_v1/datasets/mutation_encoder_inputs.py`.

Current main API:

- `build_mutation_features(...)`

Current responsibilities:

- encode `wt_aa` and `mt_aa`
- encode `mt - wt` categorical delta
- encode chain identity from partner mapping
- encode mutation position and relative position
- encode interface flag
- encode lightweight physicochemical deltas

Current mutation feature convention:

- `wt_one_hot(20)`
- `mt_one_hot(20)`
- `delta_one_hot(20)`
- `chain_one_hot(2)`
- `[position_index, relative_position, is_interface]`
- `physchem_delta(4)`

Current total mutation feature size:

- `69`

Main output object:

- `MutationFeatureResult`

## WT Structure Encoder

`Story 3.1` adds a lightweight residue-graph backbone in `src/ppi_cycle_v1/models/encoders/wt_graph_encoder.py`.

Current main API:

- `WTGraphEncoder`
- `WTGraphEncoderOutput`

Current responsibilities:

- project node features to hidden space
- project edge features to hidden space
- run lightweight edge-aware message passing
- return node-level hidden states `H`
- return mutation-centered pooled graph embedding `g`
- also return interface pooled and global pooled embeddings for later fusion/ablation use

Current output contract:

- `node_embeddings: [num_nodes, hidden_dim]`
- `pooled_graph_embeddings: [num_graphs, hidden_dim]`
- `graph_embeddings_from_interface: [num_graphs, hidden_dim]`
- `graph_embeddings_from_global: [num_graphs, hidden_dim]`
- `batch_index: [num_nodes]`

Current pooling rule:

- first pool on `mutation_mask`
- if a graph has no mutation-marked node, fall back to all nodes in that graph

## Structure-Sequence-Mutation Fusion

`Story 3.2` adds three encoder modules:

- `src/ppi_cycle_v1/models/encoders/seq_encoder.py`
- `src/ppi_cycle_v1/models/encoders/mutation_encoder.py`
- `src/ppi_cycle_v1/models/encoders/fusion_encoder.py`

Current responsibilities:

- project residue-level sequence features to hidden space
- project sample-level mutation features to hidden space
- fuse `h_struct`, `h_seq`, and `m_e` into node-level fused states `z_i`
- pool fused node states into sample-level single-edge representation `h_e`

Current fusion rule:

- `z_i = MLP([h_struct_i; h_seq_i; m_e])`

Current output contract:

- sequence encoder:
  - `node_sequence_embeddings: [num_nodes, hidden_dim]`
- mutation encoder:
  - `mutation_embedding: [num_graphs, hidden_dim]`
- fusion encoder:
  - `fused_node_embeddings: [num_nodes, hidden_dim]`
  - `single_edge_representation: [num_graphs, hidden_dim]`

Current pooling rule:

- pool on `mutation_mask OR interface_mask`
- if a graph has no selected node, fall back to all nodes in that graph

## Single-Edge Head And Stage-1 Loss

`Story 3.3` adds:

- `src/ppi_cycle_v1/models/heads/single_edge_head.py`
- `src/ppi_cycle_v1/models/losses/stage1_losses.py`

Current prediction contract:

- input:
  - `h_e: [num_graphs, hidden_dim]`
- outputs:
  - `y_e: [num_graphs]`
  - `s_e: [num_graphs]`

Current `s_e` meaning:

- `s_e` is a lightweight log-scale uncertainty signal
- it is not a separate prediction target

Current stage-1 loss:

- base loss:
  - `Huber` or `MSE`
- lightweight uncertainty-aware weighting:
  - `exp(-s_e) * base_loss + lambda * s_e`

Current design choice:

- keep uncertainty handling simple and interpretable in v1
- avoid heavy probabilistic objectives before the stage-1 training loop is stable

## Stage-1 Training And Validation Loop

`Story 3.4` adds a runnable stage-1 training path:

- `src/ppi_cycle_v1/models/v1_model.py`
- `training/train_stage1.py`
- `training/evaluator.py`
- `training/metrics.py`

Current responsibilities:

- assemble graph, sequence, mutation, fusion, and single-edge head modules
- run train/validation epochs
- save `checkpoints/best.pt` and `checkpoints/last.pt`
- save `metrics/history.json` and `metrics/final_metrics.json`
- export `metrics/stage2_cache_val.pt` with `sample_id`, `h_e`, `y_e`, `s_e`, and `target_ddg`

Current data behavior:

- if `configs/data.yaml` has no `single_edge_table`, training uses a synthetic smoke dataset
- real single-edge table loading is intentionally not implemented yet and will fail loudly if configured

Quick smoke command:

```bash
python training/train_stage1.py --epochs 1 --synthetic-samples 8 --run-name stage1-smoke
```

## Status

Stage-1 module assembly and smoke training are implemented. Real dataset table loading and stage-2 cycle training remain pending.

## Next Steps

1. Finalize environment and dependency versions.
2. Implement dataset schema for single-edge samples.
3. Implement WT encoder + mutation conditioning.
4. Add real single-edge table loading.
5. Add cycle dataset and stage-2 correction.
