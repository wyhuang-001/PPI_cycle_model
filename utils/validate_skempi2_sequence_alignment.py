from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Validate full-chain SKEMPI2 PDB ATOM residue sequences against SKEMPI2 mapping files."
    )
    parser.add_argument("--data-root", type=Path, default=workspace_root / "data")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace_root / "data" / "validation" / "skempi2_sequence_alignment",
    )
    return parser.parse_args()


def split_residue_token(token: str) -> tuple[str, int, str] | None:
    match = re.match(r"^(.+?)(-?\d+)([A-Za-z]?)$", token)
    if not match:
        return None
    return match.group(1), int(match.group(2)), match.group(3)


def parse_mapping(mapping_path: Path) -> tuple[dict[str, list[str]], list[dict[str, str]]]:
    chains: dict[str, list[str]] = defaultdict(list)
    parse_errors: list[dict[str, str]] = []
    with mapping_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) == 4:
                residue_name, chain_id, _residue_number, _sequence_index = parts
            elif len(parts) == 3:
                residue_name, chain_residue, _sequence_index = parts
                parsed = split_residue_token(chain_residue)
                if parsed is None:
                    parse_errors.append(
                        {
                            "file": str(mapping_path),
                            "line_number": str(line_number),
                            "line": line.rstrip("\n"),
                            "reason": "mapping_chain_residue_unparseable",
                        }
                    )
                    continue
                chain_id = parsed[0]
            else:
                parse_errors.append(
                    {
                        "file": str(mapping_path),
                        "line_number": str(line_number),
                        "line": line.rstrip("\n"),
                        "reason": "mapping_column_count_unexpected",
                    }
                )
                continue
            chains[chain_id].append(residue_name)
    return chains, parse_errors


def parse_pdb_atom_sequences(pdb_path: Path) -> dict[str, list[str]]:
    chains: dict[str, list[str]] = defaultdict(list)
    seen_residues: set[tuple[str, int, str]] = set()
    with pdb_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            chain_id = line[21].strip()
            if not chain_id:
                continue
            try:
                residue_number = int(line[22:26].strip())
            except ValueError:
                continue
            residue_id = (chain_id, residue_number, line[26].strip())
            if residue_id in seen_residues:
                continue
            seen_residues.add(residue_id)
            chains[chain_id].append(line[17:20].strip())
    return chains


def is_subsequence(small: list[str], big: list[str]) -> bool:
    index = 0
    for item in big:
        if index < len(small) and item == small[index]:
            index += 1
    return index == len(small)


def first_mismatch(left: list[str], right: list[str]) -> str:
    for index, (left_item, right_item) in enumerate(zip(left, right), 1):
        if left_item != right_item:
            return f"{index}:{left_item}!={right_item}"
    if len(left) != len(right):
        return f"length:{len(left)}!={len(right)}"
    return ""


def skipped_mapping_residues_for_pdb_subsequence(mapping_sequence: list[str], pdb_sequence: list[str]) -> str:
    skipped: list[str] = []
    pdb_index = 0
    for mapping_index, residue_name in enumerate(mapping_sequence, 1):
        if pdb_index < len(pdb_sequence) and residue_name == pdb_sequence[pdb_index]:
            pdb_index += 1
        else:
            skipped.append(f"{mapping_index}:{residue_name}")
    return ";".join(skipped)


def chain_status(mapping_sequence: list[str], pdb_sequence: list[str]) -> str:
    if not mapping_sequence:
        return "pdb_chain_not_in_mapping"
    if not pdb_sequence:
        return "mapping_chain_not_in_pdb"
    if mapping_sequence == pdb_sequence:
        return "exact_match"
    if is_subsequence(pdb_sequence, mapping_sequence):
        return "pdb_atom_subsequence_of_mapping"
    if is_subsequence(mapping_sequence, pdb_sequence):
        return "mapping_subsequence_of_pdb_atom"
    return "sequence_mismatch"


def collect_partner_chain_references(data_root: Path) -> list[dict[str, str]]:
    refs: dict[tuple[str, str, str], dict[str, str]] = {}
    table_paths = [
        data_root / "skempi2_single_edge" / "single_mutation_edges_all.csv",
        data_root / "skempi2_cycle" / "single_transition" / "single_transition_cycles_with_splits.csv",
        data_root / "skempi2_cycle" / "splits" / "valid_full_label_cycles_with_splits.csv",
        data_root / "splits" / "skempi2_global_group_splits.csv",
    ]
    for table_path in table_paths:
        if not table_path.exists():
            continue
        with table_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                base_pdb_id = (row.get("base_pdb_id") or "").upper()
                if not base_pdb_id:
                    continue
                for column in ("partner_1_chains", "partner_2_chains"):
                    for chain_id in row.get(column, ""):
                        key = (base_pdb_id, chain_id, column)
                        refs.setdefault(
                            key,
                            {
                                "base_pdb_id": base_pdb_id,
                                "chain_id": chain_id,
                                "partner_column": column,
                                "example_table": str(table_path),
                                "example_pdb_complex_id": row.get("pdb_complex_id", ""),
                            },
                        )
    return sorted(refs.values(), key=lambda item: (item["base_pdb_id"], item["chain_id"], item["partner_column"]))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not fieldnames:
            handle.write("")
            return
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    pdb_dir = data_root / "raw" / "skempi2" / "SKEMPI2_PDBs" / "PDBs"
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    chain_rows: list[dict[str, str]] = []
    parse_errors: list[dict[str, str]] = []
    status_counts: Counter[str] = Counter()
    chain_presence: dict[tuple[str, str], str] = {}

    for mapping_path in sorted(pdb_dir.glob("*.mapping")):
        pdb_path = mapping_path.with_suffix(".pdb")
        if not pdb_path.exists():
            chain_rows.append(
                {
                    "base_pdb_id": mapping_path.stem,
                    "chain_id": "",
                    "status": "pdb_missing",
                    "mapping_residue_count": "",
                    "pdb_atom_residue_count": "",
                    "first_mismatch": "",
                }
            )
            status_counts["pdb_missing"] += 1
            continue
        mapping_chains, errors = parse_mapping(mapping_path)
        pdb_chains = parse_pdb_atom_sequences(pdb_path)
        parse_errors.extend(errors)
        for chain_id in sorted(set(mapping_chains) | set(pdb_chains)):
            mapping_sequence = mapping_chains.get(chain_id, [])
            pdb_sequence = pdb_chains.get(chain_id, [])
            status = chain_status(mapping_sequence, pdb_sequence)
            status_counts[status] += 1
            chain_presence[(mapping_path.stem.upper(), chain_id)] = status
            first_mismatch_value = ""
            skipped_mapping_residues = ""
            if status == "sequence_mismatch":
                first_mismatch_value = first_mismatch(mapping_sequence, pdb_sequence)
            elif status == "pdb_atom_subsequence_of_mapping":
                skipped_mapping_residues = skipped_mapping_residues_for_pdb_subsequence(mapping_sequence, pdb_sequence)
            chain_rows.append(
                {
                    "base_pdb_id": mapping_path.stem.upper(),
                    "chain_id": chain_id,
                    "status": status,
                    "mapping_residue_count": str(len(mapping_sequence)),
                    "pdb_atom_residue_count": str(len(pdb_sequence)),
                    "mapping_minus_pdb_atom_count": str(len(mapping_sequence) - len(pdb_sequence)),
                    "first_mismatch": first_mismatch_value,
                    "skipped_mapping_residues": skipped_mapping_residues,
                    "mapping_path": str(mapping_path),
                    "pdb_path": str(pdb_path),
                }
            )

    partner_rows: list[dict[str, str]] = []
    partner_status_counts: Counter[str] = Counter()
    for ref in collect_partner_chain_references(data_root):
        status = chain_presence.get((ref["base_pdb_id"], ref["chain_id"]), "missing_chain")
        partner_status_counts[status] += 1
        partner_rows.append({**ref, "sequence_status": status})

    blocking_statuses = {"pdb_missing", "mapping_chain_not_in_pdb", "pdb_chain_not_in_mapping", "sequence_mismatch", "missing_chain"}
    chain_error_count = sum(1 for row in chain_rows if row["status"] in blocking_statuses)
    partner_error_count = sum(1 for row in partner_rows if row["sequence_status"] in blocking_statuses)

    write_csv(output_dir / "chain_sequence_alignment_report.csv", chain_rows)
    write_csv(output_dir / "mapping_parse_errors.csv", parse_errors)
    write_csv(output_dir / "partner_chain_reference_report.csv", partner_rows)
    summary = {
        "data_root": str(data_root),
        "pdb_mapping_file_count": len(list(pdb_dir.glob("*.mapping"))),
        "chain_count": len(chain_rows),
        "status_counts": dict(sorted(status_counts.items())),
        "partner_chain_reference_count": len(partner_rows),
        "partner_chain_status_counts": dict(sorted(partner_status_counts.items())),
        "mapping_parse_error_count": len(parse_errors),
        "error_count": chain_error_count + partner_error_count + len(parse_errors),
        "note": (
            "PDB files contain ATOM-coordinate sequences, while mapping files may include residues without resolved "
            "ATOM coordinates. pdb_atom_subsequence_of_mapping means the observed PDB residues preserve the mapping "
            "sequence order with no amino-acid conflict, but one or more mapping residues are absent from ATOM records."
        ),
    }
    with (output_dir / "sequence_alignment_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
