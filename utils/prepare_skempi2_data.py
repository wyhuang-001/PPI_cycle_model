from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


R_KCAL = 0.0019872041
MUTATION_RE = re.compile(r"^([A-Z])([^0-9]+)(-?\d+)([A-Za-z]?)([A-Z])$")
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
CYCLE_FILES = (
    "group_split_assignments.csv",
    "summary.json",
    "valid_full_label_cycles_cycle_constraints.csv",
    "valid_full_label_cycles_edge_supervision.csv",
    "valid_full_label_cycles_nodes.csv",
    "valid_full_label_cycles_with_splits.csv",
)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    return argparse.ArgumentParser(description="Prepare SKEMPI2 data for ppi_cycle_v1.").parse_args(
        namespace=argparse.Namespace(
            repo_root=repo_root,
            cycle_source=repo_root.parent / "scripts" / "outputs" / "skempi2_cycle_splits",
            data_root=repo_root / "data",
        )
    )


def split_pdb_complex_id(value: str) -> tuple[str, str, str]:
    parts = str(value).split("_")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse #Pdb as base_partner1_partner2: {value}")
    return parts[0].upper(), parts[1], "_".join(parts[2:])


def parse_temperature(value: Any) -> float:
    match = re.search(r"\d+(?:\.\d+)?", str(value))
    return float(match.group(0)) if match else 298.0


def parse_mutation(value: str) -> dict[str, Any] | None:
    match = MUTATION_RE.match(str(value).strip())
    if not match:
        return None
    wt_aa, chain_id, residue_number, insertion_code, mt_aa = match.groups()
    return {
        "wt_aa": wt_aa,
        "chain_id": chain_id,
        "residue_number": int(residue_number),
        "insertion_code": insertion_code,
        "mt_aa": mt_aa,
        "mutation": f"{chain_id}:{wt_aa}{residue_number}{insertion_code}{mt_aa}",
    }


def load_pdb_residue_lookup(pdb_path: Path) -> dict[tuple[str, int, str], str]:
    lookup: dict[tuple[str, int, str], str] = {}
    with pdb_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            chain_id = line[21].strip()
            if not chain_id:
                continue
            residue_id = (chain_id, int(line[22:26].strip()), line[26].strip())
            lookup.setdefault(residue_id, line[17:20].strip())
    return lookup


def mutation_matches_structure(mutation: dict[str, Any], residue_lookup: dict[tuple[str, int, str], str]) -> bool:
    residue_id = (mutation["chain_id"], mutation["residue_number"], mutation.get("insertion_code", ""))
    return residue_lookup.get(residue_id) == ONE_TO_THREE.get(mutation["wt_aa"])


def choose_structure_mutation(
    pdb_mutation: str,
    cleaned_mutation: str,
    residue_lookup: dict[tuple[str, int, str], str],
) -> tuple[dict[str, Any] | None, str, str | None]:
    pdb_parsed = parse_mutation(pdb_mutation)
    cleaned_parsed = parse_mutation(cleaned_mutation)
    for source, parsed in (("pdb", pdb_parsed), ("cleaned", cleaned_parsed)):
        if parsed is not None and mutation_matches_structure(parsed, residue_lookup):
            return parsed, source, None
    for source, parsed in (("pdb", pdb_parsed), ("cleaned", cleaned_parsed)):
        if parsed is None:
            continue
        residue_id = (parsed["chain_id"], parsed["residue_number"], parsed.get("insertion_code", ""))
        residue_name = residue_lookup.get(residue_id)
        if residue_name is not None:
            return parsed, source, f"wt_mismatch_structure_has_{residue_name}"
    return None, "none", "mutation_residue_not_found"


def deterministic_split(key: str) -> str:
    bucket = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def copy_pdb_tree(source_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for source_file in source_dir.iterdir():
        if not source_file.is_file() or source_file.name.startswith("._"):
            continue
        if source_file.suffix.lower() not in {".pdb", ".mapping"}:
            continue
        shutil.copy2(source_file, target_dir / source_file.name)


def rewrite_structure_paths(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    if "base_pdb_id" in output.columns and "template_pdb_path" in output.columns:
        output["template_pdb_path"] = output["base_pdb_id"].map(
            lambda base: f"../data/raw/skempi2/SKEMPI2_PDBs/PDBs/{str(base).upper()}.pdb"
        )
    if "base_pdb_id" in output.columns and "mapping_path" in output.columns:
        output["mapping_path"] = output["base_pdb_id"].map(
            lambda base: f"../data/raw/skempi2/SKEMPI2_PDBs/PDBs/{str(base).upper()}.mapping"
        )
    return output


def copy_cycle_tables(cycle_source: Path, target_dir: Path) -> dict[str, int]:
    target_dir.mkdir(parents=True, exist_ok=True)
    row_counts: dict[str, int] = {}
    for name in CYCLE_FILES:
        source = cycle_source / name
        target = target_dir / name
        if name.endswith(".json"):
            shutil.copy2(source, target)
            continue
        df = pd.read_csv(source)
        df = rewrite_structure_paths(df)
        df.to_csv(target, index=False)
        row_counts[name] = len(df)
    return row_counts


def build_global_splits(raw: pd.DataFrame, cycle_source: Path) -> pd.DataFrame:
    cycle_groups = pd.read_csv(cycle_source / "group_split_assignments.csv")
    known = {
        row.pdb_complex_id: row.group_split
        for row in cycle_groups[["pdb_complex_id", "group_split"]].itertuples(index=False)
    }
    rows: list[dict[str, Any]] = []
    for pdb_complex_id in sorted(raw["#Pdb"].astype(str).unique()):
        base_pdb_id, partner_1_chains, partner_2_chains = split_pdb_complex_id(pdb_complex_id)
        if pdb_complex_id in known:
            split = known[pdb_complex_id]
            source = "cycle_group_split"
        else:
            split = deterministic_split(pdb_complex_id)
            source = "deterministic_non_cycle_group_split"
        rows.append(
            {
                "pdb_complex_id": pdb_complex_id,
                "base_pdb_id": base_pdb_id,
                "partner_1_chains": partner_1_chains,
                "partner_2_chains": partner_2_chains,
                "split": split,
                "split_source": source,
            }
        )
    return pd.DataFrame(rows)


def raw_skempi_edges(raw: pd.DataFrame, splits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split_lookup = {row.pdb_complex_id: row.split for row in splits.itertuples(index=False)}
    usable_rows: list[dict[str, Any]] = []
    multi_rows: list[dict[str, Any]] = []
    unusable_rows: list[dict[str, Any]] = []
    residue_lookup_cache: dict[str, dict[tuple[str, int, str], str]] = {}

    for row_index, row in raw.reset_index(drop=False).iterrows():
        pdb_complex_id = str(row["#Pdb"])
        try:
            base_pdb_id, partner_1_chains, partner_2_chains = split_pdb_complex_id(pdb_complex_id)
        except ValueError as exc:
            unusable_rows.append({"source_row_index": int(row["index"]), "drop_reason": str(exc), **row.to_dict()})
            continue

        pdb_mutations = [item.strip() for item in str(row["Mutation(s)_PDB"]).split(",") if item.strip()]
        cleaned_mutations = [item.strip() for item in str(row["Mutation(s)_cleaned"]).split(",") if item.strip()]
        parsed_mutations = [parse_mutation(item) for item in pdb_mutations]
        if any(item is None for item in parsed_mutations) or len(pdb_mutations) != len(cleaned_mutations):
            unusable_rows.append(
                {"source_row_index": int(row["index"]), "drop_reason": "mutation_notation_unparseable", **row.to_dict()}
            )
            continue

        mut_affinity = pd.to_numeric(row.get("Affinity_mut_parsed"), errors="coerce")
        wt_affinity = pd.to_numeric(row.get("Affinity_wt_parsed"), errors="coerce")
        if not (math.isfinite(mut_affinity) and math.isfinite(wt_affinity) and mut_affinity > 0 and wt_affinity > 0):
            unusable_rows.append(
                {"source_row_index": int(row["index"]), "drop_reason": "affinity_missing_or_nonpositive", **row.to_dict()}
            )
            continue

        if len(parsed_mutations) != 1:
            multi_rows.append(
                {
                    "source_row_index": int(row["index"]),
                    "pdb_complex_id": pdb_complex_id,
                    "base_pdb_id": base_pdb_id,
                    "mutation_count": len(parsed_mutations),
                    "mutation_list": ";".join(item["mutation"] for item in parsed_mutations if item),
                    "split": split_lookup[pdb_complex_id],
                    **row.to_dict(),
                }
            )
            continue

        pdb_path = Path(__file__).resolve().parents[2] / "SKEMPI2_PDBs" / "PDBs" / f"{base_pdb_id}.pdb"
        if base_pdb_id not in residue_lookup_cache:
            residue_lookup_cache[base_pdb_id] = load_pdb_residue_lookup(pdb_path)
        mutation, mutation_numbering_source, mutation_warning = choose_structure_mutation(
            pdb_mutations[0],
            cleaned_mutations[0],
            residue_lookup_cache[base_pdb_id],
        )
        if mutation is None:
            unusable_rows.append(
                {
                    "source_row_index": int(row["index"]),
                    "drop_reason": mutation_warning or "mutation_residue_not_found",
                    **row.to_dict(),
                }
            )
            continue
        if mutation["chain_id"] in partner_1_chains:
            partner_1_variant = mutation["mutation"]
            partner_2_variant = "WT"
            mutation_partner = "partner_1"
        elif mutation["chain_id"] in partner_2_chains:
            partner_1_variant = "WT"
            partner_2_variant = mutation["mutation"]
            mutation_partner = "partner_2"
        else:
            unusable_rows.append(
                {"source_row_index": int(row["index"]), "drop_reason": "mutation_chain_not_in_partner_chains", **row.to_dict()}
            )
            continue

        temperature = parse_temperature(row.get("Temperature"))
        label = R_KCAL * temperature * math.log(mut_affinity / wt_affinity)
        src_node_id = f"{pdb_complex_id}|P1:WT|P2:WT"
        dst_node_id = f"{pdb_complex_id}|P1:{partner_1_variant}|P2:{partner_2_variant}"
        usable_rows.append(
            {
                "sample_id": f"skempi2_raw:{int(row['index'])}",
                "source_table": "skempi_v2.csv",
                "source_row_index": int(row["index"]),
                "cycle_id": "",
                "edge_id": f"skempi2_raw:{int(row['index'])}",
                "edge_role": "raw_single_mutation",
                "edge_family": "mutation_edge",
                "src_node_id": src_node_id,
                "dst_node_id": dst_node_id,
                "label_kcal_mol": label,
                "label_origin": "raw_skempi_affinity_ratio",
                "pdb_complex_id": pdb_complex_id,
                "base_pdb_id": base_pdb_id,
                "partner_1_chains": partner_1_chains,
                "partner_2_chains": partner_2_chains,
                "src_partner_1_variant": "WT",
                "src_partner_2_variant": "WT",
                "dst_partner_1_variant": partner_1_variant,
                "dst_partner_2_variant": partner_2_variant,
                "mutation_partner": mutation_partner,
                "mutation": mutation["mutation"],
                "mutation_pdb": pdb_mutations[0],
                "mutation_cleaned": cleaned_mutations[0],
                "mutation_numbering_source": mutation_numbering_source,
                "mutation_warning": mutation_warning,
                "wt_aa": mutation["wt_aa"],
                "mt_aa": mutation["mt_aa"],
                "mutation_chain": mutation["chain_id"],
                "mutation_residue_number": mutation["residue_number"],
                "mutation_insertion_code": mutation["insertion_code"],
                "transition_mutation_count": 1,
                "has_background_mutation": False,
                "template_pdb_path": f"../data/raw/skempi2/SKEMPI2_PDBs/PDBs/{base_pdb_id}.pdb",
                "mapping_path": f"../data/raw/skempi2/SKEMPI2_PDBs/PDBs/{base_pdb_id}.mapping",
                "split": split_lookup[pdb_complex_id],
            }
        )

    return pd.DataFrame(usable_rows), pd.DataFrame(multi_rows), pd.DataFrame(unusable_rows)


def cycle_single_transition_edges(cycle_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    edges = pd.read_csv(cycle_dir / "valid_full_label_cycles_edge_supervision.csv")
    cycles = pd.read_csv(cycle_dir / "valid_full_label_cycles_with_splits.csv")[
        ["cycle_id", "side1_mutation_count", "side2_mutation_count"]
    ]
    edges = edges.merge(cycles, on="cycle_id", how="left")
    edges["transition_mutation_count"] = edges.apply(
        lambda row: row.side1_mutation_count
        if row.edge_role in {"ddg_ligand_a", "ddg_ligand_b"}
        else row.side2_mutation_count,
        axis=1,
    )
    edges["has_background_mutation"] = ~(
        (edges["src_node_id"].str.contains("P1:WT", regex=False)) & (edges["src_node_id"].str.contains("P2:WT", regex=False))
    )
    edges["sample_id"] = edges["edge_id"]
    edges["source_table"] = "valid_full_label_cycles_edge_supervision.csv"
    edges["split"] = edges["cycle_split"]
    single = edges[edges["transition_mutation_count"] == 1].copy()
    multi = edges[edges["transition_mutation_count"] != 1].copy()
    return single, multi


def write_single_transition_cycle_tables(cycle_dir: Path, output_dir: Path, excluded_dir: Path) -> dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cycles = pd.read_csv(cycle_dir / "valid_full_label_cycles_with_splits.csv")
    constraints = pd.read_csv(cycle_dir / "valid_full_label_cycles_cycle_constraints.csv")
    edges = pd.read_csv(cycle_dir / "valid_full_label_cycles_edge_supervision.csv")
    nodes = pd.read_csv(cycle_dir / "valid_full_label_cycles_nodes.csv")

    single_cycles = cycles[(cycles["side1_mutation_count"] == 1) & (cycles["side2_mutation_count"] == 1)].copy()
    excluded_cycles = cycles[~cycles["cycle_id"].isin(single_cycles["cycle_id"])].copy()
    single_cycle_ids = set(single_cycles["cycle_id"])
    single_node_ids = set()
    for column in ("z_WA_node_id", "z_WB_node_id", "z_MA_node_id", "z_MB_node_id"):
        single_node_ids.update(single_cycles[column].dropna().astype(str).tolist())

    single_constraints = constraints[constraints["cycle_id"].isin(single_cycle_ids)].copy()
    single_edges = edges[edges["cycle_id"].isin(single_cycle_ids)].copy()
    single_nodes = nodes[nodes["node_id"].isin(single_node_ids)].copy()

    single_cycles.to_csv(output_dir / "single_transition_cycles_with_splits.csv", index=False)
    single_constraints.to_csv(output_dir / "single_transition_cycle_constraints.csv", index=False)
    single_edges.to_csv(output_dir / "single_transition_cycle_edge_supervision.csv", index=False)
    single_nodes.to_csv(output_dir / "single_transition_cycle_nodes.csv", index=False)
    excluded_cycles.to_csv(excluded_dir / "cycle_multi_transition_cycles.csv", index=False)

    return {
        "single_transition_cycles": len(single_cycles),
        "single_transition_cycle_edges": len(single_edges),
        "single_transition_cycle_nodes": len(single_nodes),
        "excluded_multi_transition_cycles": len(excluded_cycles),
    }


def write_split_tables(df: pd.DataFrame, output_dir: Path, stem: str, split_col: str = "split") -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / f"{stem}_all.csv", index=False)
    for split in ("train", "val", "test"):
        df[df[split_col] == split].to_csv(output_dir / f"{stem}_{split}.csv", index=False)


def main() -> int:
    args = parse_args()
    repo_root: Path = args.repo_root
    data_root: Path = args.data_root
    cycle_source: Path = args.cycle_source

    raw_target = data_root / "raw" / "skempi2"
    pdb_target = raw_target / "SKEMPI2_PDBs" / "PDBs"
    raw_target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / "skempi_v2.csv", raw_target / "skempi_v2.csv")
    copy_pdb_tree(repo_root / "SKEMPI2_PDBs" / "PDBs", pdb_target)

    cycle_target = data_root / "skempi2_cycle" / "splits"
    cycle_counts = copy_cycle_tables(cycle_source, cycle_target)

    raw = pd.read_csv(repo_root / "skempi_v2.csv", sep=";")
    global_splits = build_global_splits(raw, cycle_source)
    global_splits_dir = data_root / "splits"
    global_splits_dir.mkdir(parents=True, exist_ok=True)
    global_splits.to_csv(global_splits_dir / "skempi2_global_group_splits.csv", index=False)

    raw_single, raw_multi, raw_unusable = raw_skempi_edges(raw, global_splits)
    cycle_single, cycle_multi = cycle_single_transition_edges(cycle_target)

    single_edge_dir = data_root / "skempi2_single_edge"
    write_split_tables(raw_single, single_edge_dir, "raw_single_mutation_edges")
    write_split_tables(cycle_single, single_edge_dir, "cycle_single_transition_edges")

    combined = pd.concat([raw_single, cycle_single], ignore_index=True, sort=False)
    combined = combined.drop_duplicates(subset=["pdb_complex_id", "src_node_id", "dst_node_id", "label_kcal_mol"])
    write_split_tables(combined, single_edge_dir, "single_mutation_edges")

    excluded_dir = data_root / "skempi2_excluded"
    excluded_dir.mkdir(parents=True, exist_ok=True)
    single_cycle_counts = write_single_transition_cycle_tables(
        cycle_target,
        data_root / "skempi2_cycle" / "single_transition",
        excluded_dir,
    )
    raw_multi.to_csv(excluded_dir / "raw_multi_mutation_rows.csv", index=False)
    raw_unusable.to_csv(excluded_dir / "raw_unusable_rows.csv", index=False)
    cycle_multi.to_csv(excluded_dir / "cycle_multi_transition_edges.csv", index=False)

    summary = {
        "raw_skempi_rows": int(len(raw)),
        "raw_single_mutation_edges": int(len(raw_single)),
        "raw_multi_mutation_rows": int(len(raw_multi)),
        "raw_unusable_rows": int(len(raw_unusable)),
        "cycle_single_transition_edges": int(len(cycle_single)),
        "cycle_multi_transition_edges": int(len(cycle_multi)),
        "combined_single_mutation_edges_after_dedup": int(len(combined)),
        "combined_single_mutation_edges_by_split": combined["split"].value_counts().to_dict(),
        "cycle_table_rows": cycle_counts,
        "single_transition_cycle_table_rows": single_cycle_counts,
        "global_split_counts": global_splits["split"].value_counts().to_dict(),
        "pdb_files_copied": len(list(pdb_target.glob("*.pdb"))),
        "mapping_files_copied": len(list(pdb_target.glob("*.mapping"))),
    }
    with (data_root / "skempi2_data_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
