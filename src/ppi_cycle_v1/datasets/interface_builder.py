from __future__ import annotations

from dataclasses import dataclass, field
from math import dist, exp
from pathlib import Path
from typing import Any

import torch

from ppi_cycle_v1.datasets.skempi_single_edge import GraphData


STANDARD_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
RESIDUE_ORDER = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
)
RESIDUE_TO_INDEX = {name: idx for idx, name in enumerate(RESIDUE_ORDER)}


@dataclass(frozen=True)
class PartnerChains:
    partner_a: tuple[str, ...]
    partner_b: tuple[str, ...]

    def validate(self) -> None:
        if not self.partner_a or not self.partner_b:
            raise ValueError("Both partner_a and partner_b must contain at least one chain")
        overlap = set(self.partner_a).intersection(self.partner_b)
        if overlap:
            raise ValueError(f"Partner chain groups overlap: {sorted(overlap)}")


@dataclass(frozen=True)
class MutationAnnotation:
    chain_id: str
    residue_number: int
    insertion_code: str = ""
    wt_aa: str | None = None
    mt_aa: str | None = None


@dataclass(frozen=True)
class AtomRecord:
    atom_name: str
    coord: tuple[float, float, float]
    element: str


@dataclass(frozen=True)
class ResidueRecord:
    chain_id: str
    residue_number: int
    insertion_code: str
    residue_name: str
    atoms: tuple[AtomRecord, ...]
    atom_coords: tuple[tuple[float, float, float], ...]
    is_standard: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def residue_id(self) -> tuple[str, int, str]:
        return (self.chain_id, self.residue_number, self.insertion_code)


@dataclass(frozen=True)
class InterfaceExtractionResult:
    pdb_path: Path
    partner_chains: PartnerChains
    residues: tuple[ResidueRecord, ...]
    partner_a_residue_ids: tuple[tuple[str, int, str], ...]
    partner_b_residue_ids: tuple[tuple[str, int, str], ...]
    interface_residue_ids: tuple[tuple[str, int, str], ...]
    interface_mask: tuple[bool, ...]
    mutation_hits: tuple[tuple[str, int, str], ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class LocalResidueGraph:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    mutation_site_mask: torch.Tensor
    interface_mask: torch.Tensor
    partner_ids: torch.Tensor
    node_ids: tuple[tuple[str, int, str], ...]
    chain_ids: tuple[str, ...]
    residue_names: tuple[str, ...]
    node_positions: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


def _parse_atom_line(line: str) -> dict[str, Any]:
    return {
        "record_type": line[0:6].strip(),
        "atom_name": line[12:16].strip(),
        "alt_loc": line[16].strip(),
        "residue_name": line[17:20].strip(),
        "chain_id": line[21].strip(),
        "residue_number": int(line[22:26].strip()),
        "insertion_code": line[26].strip(),
        "x": float(line[30:38].strip()),
        "y": float(line[38:46].strip()),
        "z": float(line[46:54].strip()),
        "element": line[76:78].strip() or line[12:16].strip()[0],
    }


def _is_supported_atom(record_type: str, atom_name: str) -> bool:
    if record_type != "ATOM":
        return False
    if atom_name.startswith("H"):
        return False
    return True


def parse_wt_complex(
    pdb_path: str | Path,
    *,
    keep_non_standard: bool = False,
) -> tuple[ResidueRecord, ...]:
    path = Path(pdb_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDB file not found: {path}")

    residues: dict[tuple[str, int, str], dict[str, Any]] = {}

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            if not raw_line.startswith(("ATOM", "HETATM")):
                continue

            parsed = _parse_atom_line(raw_line)
            if parsed["alt_loc"] not in ("", "A"):
                continue
            if not parsed["chain_id"]:
                continue
            if not _is_supported_atom(parsed["record_type"], parsed["atom_name"]):
                continue

            residue_name = parsed["residue_name"]
            is_standard = residue_name in STANDARD_RESIDUES
            if not keep_non_standard and not is_standard:
                continue

            residue_id = (parsed["chain_id"], parsed["residue_number"], parsed["insertion_code"])
            bucket = residues.setdefault(
                residue_id,
                {
                    "chain_id": parsed["chain_id"],
                    "residue_number": parsed["residue_number"],
                    "insertion_code": parsed["insertion_code"],
                    "residue_name": residue_name,
                    "atoms": [],
                    "metadata": {"filtered_altloc": parsed["alt_loc"]},
                    "is_standard": is_standard,
                },
            )
            bucket["atoms"].append(
                AtomRecord(
                    atom_name=parsed["atom_name"],
                    coord=(parsed["x"], parsed["y"], parsed["z"]),
                    element=parsed["element"],
                )
            )

    result: list[ResidueRecord] = []
    for key in sorted(residues.keys(), key=lambda item: (item[0], item[1], item[2])):
        item = residues[key]
        atoms = tuple(item["atoms"])
        result.append(
            ResidueRecord(
                chain_id=item["chain_id"],
                residue_number=item["residue_number"],
                insertion_code=item["insertion_code"],
                residue_name=item["residue_name"],
                atoms=atoms,
                atom_coords=tuple(atom.coord for atom in atoms),
                is_standard=item["is_standard"],
                metadata=item["metadata"],
            )
        )
    return tuple(result)


def _min_inter_residue_distance(left: ResidueRecord, right: ResidueRecord) -> float:
    return min(dist(coord_a, coord_b) for coord_a in left.atom_coords for coord_b in right.atom_coords)


def _residue_anchor_coord(residue: ResidueRecord) -> tuple[float, float, float]:
    for atom in residue.atoms:
        if atom.atom_name == "CA":
            return atom.coord
    if not residue.atom_coords:
        raise ValueError(f"Residue has no coordinates: {residue.residue_id}")
    x = sum(coord[0] for coord in residue.atom_coords) / len(residue.atom_coords)
    y = sum(coord[1] for coord in residue.atom_coords) / len(residue.atom_coords)
    z = sum(coord[2] for coord in residue.atom_coords) / len(residue.atom_coords)
    return (x, y, z)


def _rbf_encode(distance_value: float, *, centers: int = 16, start: float = 0.0, stop: float = 20.0) -> list[float]:
    if centers <= 1:
        return [distance_value]
    step = (stop - start) / (centers - 1)
    sigma = step if step > 0 else 1.0
    output: list[float] = []
    for idx in range(centers):
        center = start + idx * step
        output.append(float(exp(-((distance_value - center) ** 2) / (2 * sigma * sigma))))
    return output


def _normalize_partners(partner_chains: PartnerChains | dict[str, Any] | tuple[Any, Any] | list[Any]) -> PartnerChains:
    if isinstance(partner_chains, PartnerChains):
        partner_chains.validate()
        return partner_chains

    if isinstance(partner_chains, dict):
        partner_a = tuple(partner_chains.get("partner_a", ()))
        partner_b = tuple(partner_chains.get("partner_b", ()))
    elif isinstance(partner_chains, (tuple, list)) and len(partner_chains) == 2:
        partner_a = tuple(partner_chains[0])
        partner_b = tuple(partner_chains[1])
    else:
        raise TypeError("partner_chains must be PartnerChains, dict, or a length-2 tuple/list")

    normalized = PartnerChains(partner_a=partner_a, partner_b=partner_b)
    normalized.validate()
    return normalized


def extract_interface_residues(
    pdb_path: str | Path,
    partner_chains: PartnerChains | dict[str, Any] | tuple[Any, Any] | list[Any],
    *,
    interface_cutoff: float = 15.0,
    mutation_annotations: list[MutationAnnotation] | None = None,
    keep_non_standard: bool = False,
) -> InterfaceExtractionResult:
    normalized_partners = _normalize_partners(partner_chains)
    residues = parse_wt_complex(pdb_path, keep_non_standard=keep_non_standard)

    partner_a_set = set(normalized_partners.partner_a)
    partner_b_set = set(normalized_partners.partner_b)

    partner_a_residues = [residue for residue in residues if residue.chain_id in partner_a_set]
    partner_b_residues = [residue for residue in residues if residue.chain_id in partner_b_set]

    if not partner_a_residues or not partner_b_residues:
        raise ValueError("Failed to resolve residues for one or both partner chain groups")

    interface_residue_ids: set[tuple[str, int, str]] = set()
    for residue_a in partner_a_residues:
        for residue_b in partner_b_residues:
            if _min_inter_residue_distance(residue_a, residue_b) <= interface_cutoff:
                interface_residue_ids.add(residue_a.residue_id)
                interface_residue_ids.add(residue_b.residue_id)

    residue_index = {residue.residue_id: residue for residue in residues}
    warnings: list[str] = []
    mutation_hits: list[tuple[str, int, str]] = []

    for annotation in mutation_annotations or []:
        residue_id = (annotation.chain_id, annotation.residue_number, annotation.insertion_code)
        if residue_id in residue_index:
            mutation_hits.append(residue_id)
        else:
            warnings.append(f"Mutation residue not found in WT structure: {residue_id}")

    return InterfaceExtractionResult(
        pdb_path=Path(pdb_path).expanduser().resolve(),
        partner_chains=normalized_partners,
        residues=residues,
        partner_a_residue_ids=tuple(residue.residue_id for residue in partner_a_residues),
        partner_b_residue_ids=tuple(residue.residue_id for residue in partner_b_residues),
        interface_residue_ids=tuple(sorted(interface_residue_ids)),
        interface_mask=tuple(residue.residue_id in interface_residue_ids for residue in residues),
        mutation_hits=tuple(mutation_hits),
        warnings=tuple(warnings),
    )


def build_local_graph_features(
    interface_result: InterfaceExtractionResult,
    *,
    mutation_annotations: list[MutationAnnotation] | None = None,
    local_radius: float = 12.0,
    interface_expansion_radius: float = 18.0,
    edge_cutoff: float = 8.0,
    rbf_bins: int = 16,
    max_nodes: int | None = 256,
) -> LocalResidueGraph:
    residue_index = {residue.residue_id: residue for residue in interface_result.residues}
    annotations = mutation_annotations or [
        MutationAnnotation(chain_id=item[0], residue_number=item[1], insertion_code=item[2])
        for item in interface_result.mutation_hits
    ]

    mutation_ids = tuple(
        (annotation.chain_id, annotation.residue_number, annotation.insertion_code)
        for annotation in annotations
        if (annotation.chain_id, annotation.residue_number, annotation.insertion_code) in residue_index
    )
    if not mutation_ids:
        raise ValueError("At least one mutation residue present in the WT structure is required")

    mutation_residues = [residue_index[residue_id] for residue_id in mutation_ids]
    interface_id_set = set(interface_result.interface_residue_ids)
    partner_a_set = set(interface_result.partner_chains.partner_a)

    selected_items: list[tuple[tuple[str, int, str], float, bool, bool]] = []
    for residue in interface_result.residues:
        min_distance_to_mutation = min(_min_inter_residue_distance(residue, mutation) for mutation in mutation_residues)
        is_mutation = residue.residue_id in mutation_ids
        is_interface = residue.residue_id in interface_id_set
        include_residue = (
            is_mutation
            or min_distance_to_mutation <= local_radius
            or (is_interface and min_distance_to_mutation <= interface_expansion_radius)
        )
        if include_residue:
            selected_items.append((residue.residue_id, float(min_distance_to_mutation), is_mutation, is_interface))

    if not selected_items:
        raise ValueError("No residues satisfied the local graph selection rule")

    initial_selected_node_count = len(selected_items)
    truncated_by_max_nodes = False
    if max_nodes is not None:
        if max_nodes < len(mutation_ids):
            raise ValueError("max_nodes must be at least the number of mutation residues")
        if len(selected_items) > max_nodes:
            truncated_by_max_nodes = True
            selected_items = sorted(
                selected_items,
                key=lambda item: (
                    0 if item[2] else 1,
                    item[1],
                    0 if item[3] else 1,
                    item[0][0],
                    item[0][1],
                    item[0][2],
                ),
            )[:max_nodes]

    selected_id_set = {item[0] for item in selected_items}
    selected_ids = [residue.residue_id for residue in interface_result.residues if residue.residue_id in selected_id_set]
    selected_residues = [residue_index[residue_id] for residue_id in selected_ids]
    anchor_positions = [_residue_anchor_coord(residue) for residue in selected_residues]

    node_feature_rows: list[list[float]] = []
    mutation_mask_values: list[bool] = []
    interface_mask_values: list[bool] = []
    partner_id_values: list[int] = []

    for residue, anchor in zip(selected_residues, anchor_positions):
        residue_one_hot = [0.0] * len(RESIDUE_ORDER)
        residue_idx = RESIDUE_TO_INDEX.get(residue.residue_name)
        if residue_idx is not None:
            residue_one_hot[residue_idx] = 1.0

        is_partner_a = residue.chain_id in partner_a_set
        is_interface = residue.residue_id in interface_id_set
        is_mutation = residue.residue_id in mutation_ids

        node_feature_rows.append(
            residue_one_hot
            + [1.0 if is_partner_a else 0.0, 0.0 if is_partner_a else 1.0]
            + [1.0 if is_interface else 0.0, 1.0 if is_mutation else 0.0]
            + [float(anchor[0]), float(anchor[1]), float(anchor[2])]
        )
        mutation_mask_values.append(is_mutation)
        interface_mask_values.append(is_interface)
        partner_id_values.append(0 if is_partner_a else 1)

    edge_pairs: list[tuple[int, int]] = []
    edge_feature_rows: list[list[float]] = []
    for src_idx, src_residue in enumerate(selected_residues):
        for dst_idx, dst_residue in enumerate(selected_residues):
            if src_idx == dst_idx:
                continue
            edge_distance = _min_inter_residue_distance(src_residue, dst_residue)
            if edge_distance > edge_cutoff:
                continue
            same_chain = src_residue.chain_id == dst_residue.chain_id
            seq_gap = abs(src_residue.residue_number - dst_residue.residue_number) if same_chain else 0
            edge_pairs.append((src_idx, dst_idx))
            edge_feature_rows.append(
                [float(edge_distance), float(seq_gap), 1.0 if same_chain else 0.0, 0.0 if same_chain else 1.0]
                + _rbf_encode(edge_distance, centers=rbf_bins, start=0.0, stop=max(edge_cutoff, local_radius))
            )

    if not edge_pairs:
        edge_pairs = [(idx, idx) for idx in range(len(selected_residues))]
        edge_feature_rows = [[0.0, 0.0, 1.0, 0.0] + _rbf_encode(0.0, centers=rbf_bins, start=0.0, stop=max(edge_cutoff, local_radius)) for idx in range(len(selected_residues))]

    return LocalResidueGraph(
        node_features=torch.tensor(node_feature_rows, dtype=torch.float32),
        edge_index=torch.tensor(edge_pairs, dtype=torch.long).t().contiguous(),
        edge_features=torch.tensor(edge_feature_rows, dtype=torch.float32),
        mutation_site_mask=torch.tensor(mutation_mask_values, dtype=torch.bool),
        interface_mask=torch.tensor(interface_mask_values, dtype=torch.bool),
        partner_ids=torch.tensor(partner_id_values, dtype=torch.long),
        node_ids=tuple(selected_ids),
        chain_ids=tuple(residue.chain_id for residue in selected_residues),
        residue_names=tuple(residue.residue_name for residue in selected_residues),
        node_positions=torch.tensor(anchor_positions, dtype=torch.float32),
        metadata={
            "selection_rule": (
                "Include residues that are mutation sites, within local_radius of a mutation site, "
                "or interface residues within interface_expansion_radius of a mutation site."
            ),
            "node_feature_schema": (
                "[20 residue one-hot] + [2 partner one-hot] + [interface flag, mutation flag] + [anchor xyz]"
            ),
            "edge_feature_schema": (
                "[distance, sequence_gap, same_chain, cross_chain] + [RBF(distance)]"
            ),
            "local_radius": float(local_radius),
            "interface_expansion_radius": float(interface_expansion_radius),
            "edge_cutoff": float(edge_cutoff),
            "rbf_bins": int(rbf_bins),
            "max_nodes": int(max_nodes) if max_nodes is not None else None,
            "initial_selected_node_count": int(initial_selected_node_count),
            "truncated_by_max_nodes": bool(truncated_by_max_nodes),
        },
    )


def build_interface_graph(
    pdb_path: str | Path,
    partner_chains: PartnerChains | dict[str, Any] | tuple[Any, Any] | list[Any],
    *,
    mutation_annotations: list[MutationAnnotation],
    interface_cutoff: float = 15.0,
    local_radius: float = 12.0,
    interface_expansion_radius: float = 18.0,
    edge_cutoff: float = 8.0,
    rbf_bins: int = 16,
    keep_non_standard: bool = False,
) -> LocalResidueGraph:
    interface_result = extract_interface_residues(
        pdb_path,
        partner_chains,
        interface_cutoff=interface_cutoff,
        mutation_annotations=mutation_annotations,
        keep_non_standard=keep_non_standard,
    )
    return build_local_graph_features(
        interface_result,
        mutation_annotations=mutation_annotations,
        local_radius=local_radius,
        interface_expansion_radius=interface_expansion_radius,
        edge_cutoff=edge_cutoff,
        rbf_bins=rbf_bins,
    )


def to_graph_data(local_graph: LocalResidueGraph) -> GraphData:
    return GraphData(
        node_feat=local_graph.node_features,
        edge_index=local_graph.edge_index,
        edge_feat=local_graph.edge_features,
        mutation_mask=local_graph.mutation_site_mask,
        interface_mask=local_graph.interface_mask,
        metadata={
            "node_ids": local_graph.node_ids,
            "partner_ids": local_graph.partner_ids.tolist(),
            "chain_ids": local_graph.chain_ids,
            "residue_names": local_graph.residue_names,
            **local_graph.metadata,
        },
    )
