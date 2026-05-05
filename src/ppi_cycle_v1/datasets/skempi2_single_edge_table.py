from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from ppi_cycle_v1.datasets.interface_builder import (
    MutationAnnotation,
    PartnerChains,
    build_local_graph_features,
    extract_interface_residues,
    to_graph_data,
)
from ppi_cycle_v1.datasets.mutation_encoder_inputs import build_mutation_features
from ppi_cycle_v1.datasets.sequence_alignment import build_partner_sequence_context
from ppi_cycle_v1.datasets.skempi_single_edge import SingleEdgeSample


ONE_TO_THREE = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}
MUTATION_RE = re.compile(r"^(?:(?P<prefix_chain>[^:]+):)?(?P<wt>[A-Z])(?P<resnum>-?\d+)(?P<icode>[A-Za-z]?)(?P<mt>[A-Z])$")


@dataclass(frozen=True)
class ParsedSingleMutation:
    chain_id: str
    residue_number: int
    insertion_code: str
    wt_aa: str
    mt_aa: str
    raw: str


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or str(value) == "nan"


def _split_pdb_complex_id(value: str) -> tuple[str, str, str]:
    parts = str(value).split("_")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse pdb_complex_id: {value}")
    return parts[0].upper(), parts[1], "_".join(parts[2:])


def _parse_single_mutation(value: str) -> ParsedSingleMutation:
    mutation = str(value).strip()
    match = MUTATION_RE.match(mutation)
    if not match:
        raise ValueError(f"Unsupported single mutation notation: {mutation}")
    prefix_chain = match.group("prefix_chain") or ""
    wt = match.group("wt")
    mt = match.group("mt")
    if wt not in ONE_TO_THREE or mt not in ONE_TO_THREE:
        raise ValueError(f"Unsupported amino acid code in mutation: {mutation}")
    return ParsedSingleMutation(
        chain_id=prefix_chain,
        residue_number=int(match.group("resnum")),
        insertion_code=match.group("icode") or "",
        wt_aa=ONE_TO_THREE[wt],
        mt_aa=ONE_TO_THREE[mt],
        raw=mutation,
    )


def _mutation_from_row(row: pd.Series) -> ParsedSingleMutation:
    if not _is_missing(row.get("mutation")):
        return _parse_single_mutation(str(row["mutation"]))

    edge_role = str(row.get("edge_role", ""))
    if edge_role in {"ddg_ligand_a", "ddg_ligand_b"}:
        value = row.get("side1_mutation")
    elif edge_role in {"wt_horizontal", "mut_horizontal"}:
        value = row.get("side2_mutation")
    else:
        value = row.get("combined_mutation")
    if _is_missing(value):
        raise ValueError(f"Cannot infer single mutation for sample {row.get('sample_id')}")
    mutations = [item.strip() for item in str(value).split(";") if item.strip()]
    if len(mutations) != 1:
        raise ValueError(f"Expected exactly one transition mutation, got {value}")
    return _parse_single_mutation(mutations[0])


def _resolve_path(raw_path: str, repo_root: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (repo_root / path).resolve()


class SKEMPI2SingleEdgeTableDataset(Dataset[SingleEdgeSample]):
    """Build SingleEdgeSample objects from prepared SKEMPI2 single-edge CSV rows."""

    def __init__(
        self,
        table_path: str | Path,
        *,
        repo_root: str | Path,
        max_samples: int | None = None,
        split: str | None = None,
    ) -> None:
        self.table_path = Path(table_path).resolve()
        self.repo_root = Path(repo_root).resolve()
        frame = pd.read_csv(self.table_path)
        if split is not None and "split" in frame.columns:
            frame = frame[frame["split"] == split]
        if max_samples is not None:
            frame = frame.head(max_samples)
        self.frame = frame.reset_index(drop=True)
        self._interface_cache: dict[tuple[str, str, str], Any] = {}

    def __len__(self) -> int:
        return len(self.frame)

    def _partner_chains(self, row: pd.Series) -> tuple[str, str]:
        if not _is_missing(row.get("partner_1_chains")) and not _is_missing(row.get("partner_2_chains")):
            return str(row["partner_1_chains"]), str(row["partner_2_chains"])
        _, partner_1_chains, partner_2_chains = _split_pdb_complex_id(str(row["pdb_complex_id"]))
        return partner_1_chains, partner_2_chains

    def __getitem__(self, index: int) -> SingleEdgeSample:
        row = self.frame.iloc[index]
        mutation = _mutation_from_row(row)
        partner_1_chains, partner_2_chains = self._partner_chains(row)
        pdb_path = _resolve_path(str(row["template_pdb_path"]), self.repo_root)
        if not pdb_path.exists():
            raise FileNotFoundError(f"Template PDB not found for sample {row.get('sample_id')}: {pdb_path}")

        annotation = MutationAnnotation(
            chain_id=mutation.chain_id,
            residue_number=mutation.residue_number,
            insertion_code=mutation.insertion_code,
            wt_aa=mutation.wt_aa,
            mt_aa=mutation.mt_aa,
        )
        cache_key = (str(pdb_path), partner_1_chains, partner_2_chains)
        if cache_key not in self._interface_cache:
            self._interface_cache[cache_key] = extract_interface_residues(
                pdb_path,
                PartnerChains(partner_a=tuple(partner_1_chains), partner_b=tuple(partner_2_chains)),
                mutation_annotations=[annotation],
            )
        interface_result = self._interface_cache[cache_key]
        residue_id = (annotation.chain_id, annotation.residue_number, annotation.insertion_code)
        residue_lookup = {residue.residue_id: residue.residue_name for residue in interface_result.residues}
        observed_wt = residue_lookup.get(residue_id)
        if observed_wt != annotation.wt_aa:
            raise ValueError(
                f"Mutation WT mismatch for sample {row.get('sample_id')}: "
                f"{residue_id} expected {annotation.wt_aa}, observed {observed_wt}"
            )

        local_graph = build_local_graph_features(interface_result, mutation_annotations=[annotation])
        graph_data = to_graph_data(local_graph)
        sequence_context = build_partner_sequence_context(interface_result)
        mutation_result = build_mutation_features(
            annotation,
            sequence_context=sequence_context,
            interface_residue_ids=interface_result.interface_residue_ids,
        )

        return SingleEdgeSample(
            graph_data=graph_data,
            seq_pair=sequence_context and sequence_context_to_pair(sequence_context),
            mutation_feat=mutation_result.mutation_feat,
            target_ddg=torch.tensor(float(row["label_kcal_mol"]), dtype=torch.float32),
            sample_id=str(row.get("sample_id", row.get("edge_id", index))),
            metadata={
                "source_table": row.get("source_table"),
                "edge_role": row.get("edge_role"),
                "edge_family": row.get("edge_family"),
                "pdb_complex_id": row.get("pdb_complex_id"),
                "has_background_mutation": bool(row.get("has_background_mutation", False)),
                "mutation": mutation.raw,
            },
        )


def sequence_context_to_pair(sequence_context: Any) -> Any:
    from ppi_cycle_v1.datasets.skempi_single_edge import SequencePair

    return SequencePair(
        partner_a=sequence_context.partner_a_features,
        partner_b=sequence_context.partner_b_features,
        metadata={
            "partner_a_sequence": sequence_context.partner_a_sequence,
            "partner_b_sequence": sequence_context.partner_b_sequence,
        },
    )
