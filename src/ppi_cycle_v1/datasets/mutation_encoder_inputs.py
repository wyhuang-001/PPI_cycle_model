from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from ppi_cycle_v1.datasets.interface_builder import MutationAnnotation, RESIDUE_ORDER, RESIDUE_TO_INDEX
from ppi_cycle_v1.datasets.sequence_alignment import PartnerSequenceContext


AA_PHYSICOCHEM = {
    "ALA": (1.8, 88.6, 8.1, 0.0),
    "ARG": (-4.5, 173.4, 10.5, 1.0),
    "ASN": (-3.5, 114.1, 11.6, 0.0),
    "ASP": (-3.5, 111.1, 13.0, -1.0),
    "CYS": (2.5, 108.5, 5.5, 0.0),
    "GLN": (-3.5, 143.8, 10.5, 0.0),
    "GLU": (-3.5, 138.4, 12.3, -1.0),
    "GLY": (-0.4, 60.1, 9.0, 0.0),
    "HIS": (-3.2, 153.2, 10.4, 0.5),
    "ILE": (4.5, 166.7, 5.2, 0.0),
    "LEU": (3.8, 166.7, 4.9, 0.0),
    "LYS": (-3.9, 168.6, 11.3, 1.0),
    "MET": (1.9, 162.9, 5.7, 0.0),
    "PHE": (2.8, 189.9, 5.2, 0.0),
    "PRO": (-1.6, 112.7, 8.0, 0.0),
    "SER": (-0.8, 89.0, 9.2, 0.0),
    "THR": (-0.7, 116.1, 8.6, 0.0),
    "TRP": (-0.9, 227.8, 5.4, 0.0),
    "TYR": (-1.3, 193.6, 6.2, 0.0),
    "VAL": (4.2, 140.0, 5.9, 0.0),
}


@dataclass(frozen=True)
class MutationFeatureResult:
    wt_aa_id: int
    mt_aa_id: int
    chain_id: int
    position_index: int
    relative_position: float
    is_interface: bool
    wt_one_hot: torch.Tensor
    mt_one_hot: torch.Tensor
    delta_one_hot: torch.Tensor
    chain_one_hot: torch.Tensor
    position_features: torch.Tensor
    physchem_delta: torch.Tensor
    mutation_feat: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


def _encode_residue_one_hot(residue_name: str) -> tuple[int, torch.Tensor]:
    residue_id = RESIDUE_TO_INDEX.get(residue_name)
    if residue_id is None:
        raise ValueError(f"Unsupported residue name for mutation encoding: {residue_name}")
    one_hot = torch.zeros(len(RESIDUE_ORDER), dtype=torch.float32)
    one_hot[residue_id] = 1.0
    return residue_id, one_hot


def _partner_to_chain_id(partner_name: str) -> tuple[int, torch.Tensor]:
    if partner_name == "partner_a":
        return 0, torch.tensor([1.0, 0.0], dtype=torch.float32)
    if partner_name == "partner_b":
        return 1, torch.tensor([0.0, 1.0], dtype=torch.float32)
    raise ValueError(f"Unsupported partner name: {partner_name}")


def build_mutation_features(
    mutation: MutationAnnotation,
    *,
    sequence_context: PartnerSequenceContext,
    interface_residue_ids: tuple[tuple[str, int, str], ...] | None = None,
) -> MutationFeatureResult:
    if mutation.wt_aa is None or mutation.mt_aa is None:
        raise ValueError("MutationAnnotation must include wt_aa and mt_aa for mutation feature encoding")

    residue_id = (mutation.chain_id, mutation.residue_number, mutation.insertion_code)
    if residue_id not in sequence_context.residue_to_sequence_index:
        raise ValueError(f"Mutation residue is not present in the sequence context: {residue_id}")

    partner_name, position_index = sequence_context.residue_to_sequence_index[residue_id]
    chain_id, chain_one_hot = _partner_to_chain_id(partner_name)

    partner_length = (
        len(sequence_context.partner_a_residue_ids)
        if partner_name == "partner_a"
        else len(sequence_context.partner_b_residue_ids)
    )
    relative_position = position_index / max(partner_length - 1, 1)
    is_interface = residue_id in set(interface_residue_ids or ())

    wt_aa = mutation.wt_aa.upper()
    mt_aa = mutation.mt_aa.upper()
    wt_aa_id, wt_one_hot = _encode_residue_one_hot(wt_aa)
    mt_aa_id, mt_one_hot = _encode_residue_one_hot(mt_aa)
    delta_one_hot = mt_one_hot - wt_one_hot

    if wt_aa not in AA_PHYSICOCHEM or mt_aa not in AA_PHYSICOCHEM:
        raise ValueError(f"Missing physicochemical properties for mutation: {wt_aa}->{mt_aa}")
    wt_physchem = torch.tensor(AA_PHYSICOCHEM[wt_aa], dtype=torch.float32)
    mt_physchem = torch.tensor(AA_PHYSICOCHEM[mt_aa], dtype=torch.float32)
    physchem_delta = mt_physchem - wt_physchem

    position_features = torch.tensor(
        [float(position_index), float(relative_position), 1.0 if is_interface else 0.0],
        dtype=torch.float32,
    )

    mutation_feat = torch.cat(
        [
            wt_one_hot,
            mt_one_hot,
            delta_one_hot,
            chain_one_hot,
            position_features,
            physchem_delta,
        ],
        dim=0,
    )

    return MutationFeatureResult(
        wt_aa_id=wt_aa_id,
        mt_aa_id=mt_aa_id,
        chain_id=chain_id,
        position_index=position_index,
        relative_position=float(relative_position),
        is_interface=is_interface,
        wt_one_hot=wt_one_hot,
        mt_one_hot=mt_one_hot,
        delta_one_hot=delta_one_hot,
        chain_one_hot=chain_one_hot,
        position_features=position_features,
        physchem_delta=physchem_delta,
        mutation_feat=mutation_feat,
        metadata={
            "feature_schema": (
                "[wt_one_hot(20)] + [mt_one_hot(20)] + [delta_one_hot(20)] + "
                "[chain_one_hot(2)] + [position_index, relative_position, is_interface] + "
                "[physchem_delta(4)]"
            ),
            "model_input_dim": 69,
            "partner_name": partner_name,
            "residue_id": residue_id,
        },
    )
