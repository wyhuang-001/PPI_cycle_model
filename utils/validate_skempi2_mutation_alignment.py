from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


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
THREE_TO_ONE = {value: key for key, value in ONE_TO_THREE.items()}

RAW_MUTATION_RE = re.compile(r"^([A-Z])([^0-9]+?)(-?\d+)([A-Za-z]?)([A-Z])$")
CANONICAL_MUTATION_RE = re.compile(
    r"^(?:(?P<chain>[^:]+):)?(?P<wt>[A-Z])(?P<resnum>-?\d+)(?P<icode>[A-Za-z]?)(?P<mt>[A-Z])$"
)


@dataclass(frozen=True)
class Mutation:
    chain_id: str
    residue_number: int
    insertion_code: str
    wt_aa: str
    mt_aa: str
    raw: str

    @property
    def residue_id(self) -> tuple[str, int, str]:
        return (self.chain_id, self.residue_number, self.insertion_code)

    @property
    def canonical(self) -> str:
        return f"{self.chain_id}:{self.wt_aa}{self.residue_number}{self.insertion_code}{self.mt_aa}"


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Validate that SKEMPI2 mutation labels align with the referenced template PDB residues."
    )
    parser.add_argument("--data-root", type=Path, default=workspace_root / "data")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace_root / "data" / "validation" / "skempi2_mutation_alignment",
    )
    return parser.parse_args()


def is_blank(value: str | None) -> bool:
    return value is None or str(value).strip() in {"", "nan", "None"}


def split_mutations(value: str | None, separator: str) -> list[str]:
    if is_blank(value) or str(value).strip() == "WT":
        return []
    return [item.strip() for item in str(value).split(separator) if item.strip()]


def parse_raw_mutation(value: str) -> Mutation | None:
    match = RAW_MUTATION_RE.match(value.strip())
    if not match:
        return None
    wt_aa, chain_id, residue_number, insertion_code, mt_aa = match.groups()
    if wt_aa not in ONE_TO_THREE or mt_aa not in ONE_TO_THREE:
        return None
    return Mutation(chain_id, int(residue_number), insertion_code, wt_aa, mt_aa, value.strip())


def parse_canonical_mutation(value: str) -> Mutation | None:
    match = CANONICAL_MUTATION_RE.match(value.strip())
    if not match:
        return None
    wt_aa = match.group("wt")
    mt_aa = match.group("mt")
    chain_id = match.group("chain") or ""
    if wt_aa not in ONE_TO_THREE or mt_aa not in ONE_TO_THREE:
        return None
    return Mutation(
        chain_id=chain_id,
        residue_number=int(match.group("resnum")),
        insertion_code=match.group("icode") or "",
        wt_aa=wt_aa,
        mt_aa=mt_aa,
        raw=value.strip(),
    )


def parse_variant(value: str | None) -> list[Mutation]:
    return [mutation for item in split_mutations(value, ";") if (mutation := parse_canonical_mutation(item))]


def parse_required_variant(value: str | None) -> tuple[list[Mutation], list[str]]:
    parsed: list[Mutation] = []
    failures: list[str] = []
    for item in split_mutations(value, ";"):
        mutation = parse_canonical_mutation(item)
        if mutation is None:
            failures.append(item)
        else:
            parsed.append(mutation)
    return parsed, failures


def split_pdb_complex_id(value: str) -> tuple[str, str, str]:
    parts = str(value).split("_")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse pdb_complex_id: {value}")
    return parts[0].upper(), parts[1], "_".join(parts[2:])


def resolve_path(raw_path: str | None, data_root: Path) -> Path | None:
    if is_blank(raw_path):
        return None
    path = Path(str(raw_path))
    if path.is_absolute():
        return path
    workspace_root = data_root.parent
    ppi_root = workspace_root / "ppi_cycle_v1"
    candidates = [
        (ppi_root / path).resolve(),
        (workspace_root / path).resolve(),
        (data_root / path).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_pdb_residue_lookup(pdb_path: Path) -> dict[tuple[str, int, str], str]:
    lookup: dict[tuple[str, int, str], str] = {}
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
            lookup.setdefault(residue_id, line[17:20].strip())
    return lookup


class Validator:
    def __init__(self, data_root: Path) -> None:
        self.data_root = data_root.resolve()
        self.pdb_cache: dict[Path, dict[tuple[str, int, str], str]] = {}
        self.errors: list[dict[str, str]] = []
        self.warnings: list[dict[str, str]] = []
        self.stats: Counter[str] = Counter()
        self.by_table: dict[str, Counter[str]] = defaultdict(Counter)

    def add_issue(self, *, severity: str, table: Path, row_id: str, reason: str, **fields: object) -> None:
        target = self.errors if severity == "error" else self.warnings
        record = {
            "severity": severity,
            "table": str(table),
            "row_id": str(row_id),
            "reason": reason,
        }
        record.update({key: "" if value is None else str(value) for key, value in fields.items()})
        target.append(record)
        self.by_table[str(table)][f"{severity}:{reason}"] += 1

    def pdb_lookup(self, pdb_path: Path) -> dict[tuple[str, int, str], str] | None:
        if pdb_path not in self.pdb_cache:
            if not pdb_path.exists():
                return None
            self.pdb_cache[pdb_path] = load_pdb_residue_lookup(pdb_path)
        return self.pdb_cache[pdb_path]

    def expected_pdb_path(self, base_pdb_id: str) -> Path:
        return self.data_root / "raw" / "skempi2" / "SKEMPI2_PDBs" / "PDBs" / f"{base_pdb_id.upper()}.pdb"

    def observed_residue(self, pdb_path: Path, mutation: Mutation) -> str | None:
        lookup = self.pdb_lookup(pdb_path)
        if lookup is None:
            return None
        return lookup.get(mutation.residue_id)

    def check_mutation_against_pdb(
        self,
        *,
        table: Path,
        row_id: str,
        pdb_path: Path,
        mutation: Mutation,
        context: str,
        severity: str = "error",
    ) -> bool:
        lookup = self.pdb_lookup(pdb_path)
        if lookup is None:
            self.add_issue(
                severity="error",
                table=table,
                row_id=row_id,
                reason="template_pdb_missing",
                pdb_path=pdb_path,
                mutation=mutation.canonical,
                context=context,
            )
            return False
        observed = lookup.get(mutation.residue_id)
        expected = ONE_TO_THREE[mutation.wt_aa]
        if observed != expected:
            self.add_issue(
                severity=severity,
                table=table,
                row_id=row_id,
                reason="mutation_wt_residue_mismatch",
                pdb_path=pdb_path,
                mutation=mutation.canonical,
                chain=mutation.chain_id,
                residue_number=mutation.residue_number,
                insertion_code=mutation.insertion_code,
                expected_wt_three=expected,
                observed_three=observed,
                context=context,
            )
            return False
        self.stats["mutation_site_pdb_matches"] += 1
        self.by_table[str(table)]["mutation_site_pdb_matches"] += 1
        return True

    def check_partner_membership(
        self,
        *,
        table: Path,
        row_id: str,
        mutation: Mutation,
        partner_1_chains: str,
        partner_2_chains: str,
        expected_partner: str | None,
    ) -> None:
        inferred = None
        if mutation.chain_id in partner_1_chains:
            inferred = "partner_1"
        elif mutation.chain_id in partner_2_chains:
            inferred = "partner_2"
        else:
            self.add_issue(
                severity="error",
                table=table,
                row_id=row_id,
                reason="mutation_chain_not_in_partner_chains",
                mutation=mutation.canonical,
                partner_1_chains=partner_1_chains,
                partner_2_chains=partner_2_chains,
            )
            return
        if expected_partner and expected_partner != inferred:
            self.add_issue(
                severity="error",
                table=table,
                row_id=row_id,
                reason="mutation_partner_mismatch",
                mutation=mutation.canonical,
                expected_partner=expected_partner,
                inferred_partner=inferred,
            )

    def validate_raw_skempi(self) -> None:
        table = self.data_root / "raw" / "skempi2" / "skempi_v2.csv"
        with table.open(newline="", encoding="utf-8") as handle:
            for index, row in enumerate(csv.DictReader(handle, delimiter=";")):
                self.stats["raw_rows"] += 1
                try:
                    base_pdb_id, partner_1_chains, partner_2_chains = split_pdb_complex_id(row["#Pdb"])
                except ValueError as exc:
                    self.add_issue(severity="error", table=table, row_id=index, reason="pdb_complex_id_unparseable", value=row.get("#Pdb"), detail=exc)
                    continue
                pdb_path = self.expected_pdb_path(base_pdb_id)
                pdb_items = split_mutations(row.get("Mutation(s)_PDB"), ",")
                cleaned_items = split_mutations(row.get("Mutation(s)_cleaned"), ",")
                if len(pdb_items) != len(cleaned_items):
                    self.add_issue(
                        severity="error",
                        table=table,
                        row_id=index,
                        reason="raw_mutation_count_mismatch",
                        mutation_pdb=row.get("Mutation(s)_PDB"),
                        mutation_cleaned=row.get("Mutation(s)_cleaned"),
                    )
                    continue
                for mutation_index, (pdb_raw, cleaned_raw) in enumerate(zip(pdb_items, cleaned_items)):
                    pdb_mutation = parse_raw_mutation(pdb_raw)
                    cleaned_mutation = parse_raw_mutation(cleaned_raw)
                    if pdb_mutation is None or cleaned_mutation is None:
                        self.add_issue(
                            severity="warning",
                            table=table,
                            row_id=f"{index}:{mutation_index}",
                            reason="raw_mutation_unparseable",
                            mutation_pdb=pdb_raw,
                            mutation_cleaned=cleaned_raw,
                        )
                        continue
                    self.check_partner_membership(
                        table=table,
                        row_id=f"{index}:{mutation_index}:pdb",
                        mutation=pdb_mutation,
                        partner_1_chains=partner_1_chains,
                        partner_2_chains=partner_2_chains,
                        expected_partner=None,
                    )
                    pdb_observed = self.observed_residue(pdb_path, pdb_mutation)
                    cleaned_observed = self.observed_residue(pdb_path, cleaned_mutation)
                    pdb_matches = pdb_observed == ONE_TO_THREE[pdb_mutation.wt_aa]
                    cleaned_matches = cleaned_observed == ONE_TO_THREE[cleaned_mutation.wt_aa]
                    if pdb_matches:
                        self.stats["raw_mutation_pdb_numbering_matches_template"] += 1
                    if cleaned_matches:
                        self.stats["raw_mutation_cleaned_numbering_matches_template"] += 1
                    if not (pdb_matches or cleaned_matches):
                        self.add_issue(
                            severity="warning",
                            table=table,
                            row_id=f"{index}:{mutation_index}",
                            reason="raw_mutation_no_numbering_matches_template",
                            pdb_complex_id=row.get("#Pdb"),
                            mutation_pdb=pdb_raw,
                            mutation_cleaned=cleaned_raw,
                            pdb_observed_three=pdb_observed,
                            cleaned_observed_three=cleaned_observed,
                        )

    def validate_single_edge_table(self, table: Path) -> None:
        if not table.exists():
            return
        with table.open(newline="", encoding="utf-8") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                self.stats[f"{table.name}_rows"] += 1
                row_id = row.get("sample_id") or row.get("edge_id") or str(index)
                pdb_path = resolve_path(row.get("template_pdb_path"), self.data_root)
                if pdb_path is None:
                    self.add_issue(severity="error", table=table, row_id=row_id, reason="template_pdb_path_missing")
                    continue
                mutation, parse_failure = self.transition_mutation_from_edge_row(row)
                if parse_failure:
                    self.add_issue(severity="error", table=table, row_id=row_id, reason=parse_failure, edge_role=row.get("edge_role"))
                    continue
                assert mutation is not None
                self.check_mutation_against_pdb(table=table, row_id=row_id, pdb_path=pdb_path, mutation=mutation, context="single_edge_transition")

                if not is_blank(row.get("wt_aa")) and row["wt_aa"] != mutation.wt_aa:
                    self.add_issue(severity="error", table=table, row_id=row_id, reason="wt_aa_column_mismatch", mutation=mutation.canonical, wt_aa=row.get("wt_aa"))
                if not is_blank(row.get("mt_aa")) and row["mt_aa"] != mutation.mt_aa:
                    self.add_issue(severity="error", table=table, row_id=row_id, reason="mt_aa_column_mismatch", mutation=mutation.canonical, mt_aa=row.get("mt_aa"))
                if not is_blank(row.get("mutation_chain")) and row["mutation_chain"] != mutation.chain_id:
                    self.add_issue(severity="error", table=table, row_id=row_id, reason="mutation_chain_column_mismatch", mutation=mutation.canonical, mutation_chain=row.get("mutation_chain"))
                if not is_blank(row.get("mutation_residue_number")):
                    try:
                        if int(float(row["mutation_residue_number"])) != mutation.residue_number:
                            self.add_issue(
                                severity="error",
                                table=table,
                                row_id=row_id,
                                reason="mutation_residue_number_column_mismatch",
                                mutation=mutation.canonical,
                                mutation_residue_number=row.get("mutation_residue_number"),
                            )
                    except ValueError:
                        self.add_issue(severity="error", table=table, row_id=row_id, reason="mutation_residue_number_unparseable", value=row.get("mutation_residue_number"))
                if not is_blank(row.get("mutation_insertion_code")) and row["mutation_insertion_code"] != mutation.insertion_code:
                    self.add_issue(
                        severity="error",
                        table=table,
                        row_id=row_id,
                        reason="mutation_insertion_code_column_mismatch",
                        mutation=mutation.canonical,
                        mutation_insertion_code=row.get("mutation_insertion_code"),
                    )

                partner_1_chains = row.get("partner_1_chains") or split_pdb_complex_id(row["pdb_complex_id"])[1]
                partner_2_chains = row.get("partner_2_chains") or split_pdb_complex_id(row["pdb_complex_id"])[2]
                self.check_partner_membership(
                    table=table,
                    row_id=row_id,
                    mutation=mutation,
                    partner_1_chains=partner_1_chains,
                    partner_2_chains=partner_2_chains,
                    expected_partner=row.get("mutation_partner") if not is_blank(row.get("mutation_partner")) else None,
                )
                self.check_single_edge_state_transition(table, row_id, row, mutation)

    def transition_mutation_from_edge_row(self, row: dict[str, str]) -> tuple[Mutation | None, str | None]:
        if not is_blank(row.get("mutation")):
            mutation = parse_canonical_mutation(row["mutation"])
            return (mutation, None) if mutation else (None, "mutation_column_unparseable")

        edge_role = row.get("edge_role", "")
        if edge_role in {"ddg_ligand_a", "ddg_ligand_b"}:
            value = row.get("side1_mutation")
        elif edge_role in {"wt_horizontal", "mut_horizontal"}:
            value = row.get("side2_mutation")
        else:
            value = row.get("combined_mutation")
        mutations, failures = parse_required_variant(value)
        if failures:
            return None, "transition_mutation_unparseable"
        if len(mutations) != 1:
            return None, "transition_mutation_not_single"
        return mutations[0], None

    def check_single_edge_state_transition(self, table: Path, row_id: str, row: dict[str, str], mutation: Mutation) -> None:
        if all(
            key in row
            for key in (
                "src_partner_1_variant",
                "src_partner_2_variant",
                "dst_partner_1_variant",
                "dst_partner_2_variant",
            )
        ) and not all(is_blank(row.get(key)) for key in ("src_partner_1_variant", "dst_partner_1_variant")):
            src_p1 = row.get("src_partner_1_variant") or "WT"
            src_p2 = row.get("src_partner_2_variant") or "WT"
            dst_p1 = row.get("dst_partner_1_variant") or "WT"
            dst_p2 = row.get("dst_partner_2_variant") or "WT"
            partner = row.get("mutation_partner")
            if partner == "partner_1":
                expected = (src_p1 == "WT" and mutation.canonical in split_mutations(dst_p1, ";") and src_p2 == dst_p2)
            elif partner == "partner_2":
                expected = (src_p2 == "WT" and mutation.canonical in split_mutations(dst_p2, ";") and src_p1 == dst_p1)
            else:
                expected = True
            if not expected:
                self.add_issue(
                    severity="error",
                    table=table,
                    row_id=row_id,
                    reason="single_edge_src_dst_variant_mismatch",
                    mutation=mutation.canonical,
                    src_partner_1_variant=src_p1,
                    src_partner_2_variant=src_p2,
                    dst_partner_1_variant=dst_p1,
                    dst_partner_2_variant=dst_p2,
                    mutation_partner=partner,
                )

    def validate_cycles(self, table: Path) -> None:
        if not table.exists():
            return
        with table.open(newline="", encoding="utf-8") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                self.stats[f"{table.name}_rows"] += 1
                row_id = row.get("cycle_id") or str(index)
                pdb_path = resolve_path(row.get("template_pdb_path"), self.data_root)
                if pdb_path is None:
                    self.add_issue(severity="error", table=table, row_id=row_id, reason="template_pdb_path_missing")
                    continue
                side1, side1_failures = parse_required_variant(row.get("side1_mutation"))
                side2, side2_failures = parse_required_variant(row.get("side2_mutation"))
                combined, combined_failures = parse_required_variant(row.get("combined_mutation"))
                for label, failures in (("side1", side1_failures), ("side2", side2_failures), ("combined", combined_failures)):
                    if failures:
                        self.add_issue(severity="error", table=table, row_id=row_id, reason=f"{label}_mutation_unparseable", value=";".join(failures))
                if side1_failures or side2_failures or combined_failures:
                    continue
                if Counter(m.canonical for m in combined) != Counter(m.canonical for m in side1 + side2):
                    self.add_issue(
                        severity="error",
                        table=table,
                        row_id=row_id,
                        reason="combined_mutation_set_not_side1_plus_side2",
                        side1_mutation=row.get("side1_mutation"),
                        side2_mutation=row.get("side2_mutation"),
                        combined_mutation=row.get("combined_mutation"),
                    )
                self.check_count_column(table, row_id, "side1_mutation_count", row.get("side1_mutation_count"), len(side1))
                self.check_count_column(table, row_id, "side2_mutation_count", row.get("side2_mutation_count"), len(side2))
                self.check_count_column(table, row_id, "combined_mutation_count", row.get("combined_mutation_count"), len(combined))
                partner_1_chains = row.get("partner_1_chains") or split_pdb_complex_id(row["pdb_complex_id"])[1]
                partner_2_chains = row.get("partner_2_chains") or split_pdb_complex_id(row["pdb_complex_id"])[2]
                for mutation in side1:
                    self.check_partner_membership(
                        table=table,
                        row_id=row_id,
                        mutation=mutation,
                        partner_1_chains=partner_1_chains,
                        partner_2_chains=partner_2_chains,
                        expected_partner="partner_1",
                    )
                for mutation in side2:
                    self.check_partner_membership(
                        table=table,
                        row_id=row_id,
                        mutation=mutation,
                        partner_1_chains=partner_1_chains,
                        partner_2_chains=partner_2_chains,
                        expected_partner="partner_2",
                    )
                for mutation in combined:
                    self.check_mutation_against_pdb(table=table, row_id=row_id, pdb_path=pdb_path, mutation=mutation, context="cycle_mutation")

    def validate_cycle_edges(self, table: Path) -> None:
        if not table.exists():
            return
        with table.open(newline="", encoding="utf-8") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                self.stats[f"{table.name}_rows"] += 1
                row_id = row.get("edge_id") or str(index)
                pdb_path = resolve_path(row.get("template_pdb_path"), self.data_root)
                if pdb_path is None:
                    self.add_issue(severity="error", table=table, row_id=row_id, reason="template_pdb_path_missing")
                    continue
                mutations, failure = self.transition_mutations_from_cycle_edge_row(row)
                if failure:
                    self.add_issue(severity="error", table=table, row_id=row_id, reason=failure, edge_role=row.get("edge_role"))
                    continue
                for mutation in mutations:
                    self.check_mutation_against_pdb(table=table, row_id=row_id, pdb_path=pdb_path, mutation=mutation, context="cycle_edge_transition")

    def transition_mutations_from_cycle_edge_row(self, row: dict[str, str]) -> tuple[list[Mutation], str | None]:
        edge_role = row.get("edge_role", "")
        if edge_role in {"ddg_ligand_a", "ddg_ligand_b"}:
            value = row.get("side1_mutation")
        elif edge_role in {"wt_horizontal", "mut_horizontal"}:
            value = row.get("side2_mutation")
        else:
            value = row.get("combined_mutation")
        mutations, failures = parse_required_variant(value)
        if failures:
            return [], "transition_mutation_unparseable"
        if not mutations:
            return [], "transition_mutation_missing"
        return mutations, None

    def validate_nodes(self, table: Path) -> None:
        if not table.exists():
            return
        with table.open(newline="", encoding="utf-8") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                self.stats[f"{table.name}_rows"] += 1
                row_id = row.get("node_id") or str(index)
                pdb_path = resolve_path(row.get("template_pdb_path"), self.data_root)
                if pdb_path is None:
                    self.add_issue(severity="error", table=table, row_id=row_id, reason="template_pdb_path_missing")
                    continue
                partner_1_chains = row.get("partner_1_chains") or split_pdb_complex_id(row["pdb_complex_id"])[1]
                partner_2_chains = row.get("partner_2_chains") or split_pdb_complex_id(row["pdb_complex_id"])[2]
                for mutation in parse_variant(row.get("partner_1_variant")):
                    self.check_partner_membership(
                        table=table,
                        row_id=row_id,
                        mutation=mutation,
                        partner_1_chains=partner_1_chains,
                        partner_2_chains=partner_2_chains,
                        expected_partner="partner_1",
                    )
                    self.check_mutation_against_pdb(table=table, row_id=row_id, pdb_path=pdb_path, mutation=mutation, context="node_partner_1_variant")
                for mutation in parse_variant(row.get("partner_2_variant")):
                    self.check_partner_membership(
                        table=table,
                        row_id=row_id,
                        mutation=mutation,
                        partner_1_chains=partner_1_chains,
                        partner_2_chains=partner_2_chains,
                        expected_partner="partner_2",
                    )
                    self.check_mutation_against_pdb(table=table, row_id=row_id, pdb_path=pdb_path, mutation=mutation, context="node_partner_2_variant")

    def check_count_column(self, table: Path, row_id: str, column: str, value: str | None, expected: int) -> None:
        if is_blank(value):
            return
        try:
            observed = int(float(str(value)))
        except ValueError:
            self.add_issue(severity="error", table=table, row_id=row_id, reason=f"{column}_unparseable", value=value)
            return
        if observed != expected:
            self.add_issue(severity="error", table=table, row_id=row_id, reason=f"{column}_mismatch", value=value, expected=expected)

    def validate_all(self) -> None:
        self.validate_raw_skempi()
        self.validate_single_edge_table(self.data_root / "skempi2_single_edge" / "single_mutation_edges_all.csv")
        self.validate_cycles(self.data_root / "skempi2_cycle" / "single_transition" / "single_transition_cycles_with_splits.csv")
        self.validate_cycle_edges(self.data_root / "skempi2_cycle" / "single_transition" / "single_transition_cycle_edge_supervision.csv")
        self.validate_nodes(self.data_root / "skempi2_cycle" / "single_transition" / "single_transition_cycle_nodes.csv")
        self.validate_cycles(self.data_root / "skempi2_cycle" / "splits" / "valid_full_label_cycles_with_splits.csv")
        self.validate_cycle_edges(self.data_root / "skempi2_cycle" / "splits" / "valid_full_label_cycles_edge_supervision.csv")
        self.validate_nodes(self.data_root / "skempi2_cycle" / "splits" / "valid_full_label_cycles_nodes.csv")

    def write_outputs(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(output_dir / "mutation_alignment_errors.csv", self.errors)
        write_csv(output_dir / "mutation_alignment_warnings.csv", self.warnings)
        summary = {
            "data_root": str(self.data_root),
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "stats": dict(sorted(self.stats.items())),
            "by_table": {table: dict(counter) for table, counter in sorted(self.by_table.items())},
            "note": (
                "This data directory contains shared SKEMPI2 template PDBs, not separate mutant PDB structures. "
                "The validation therefore checks mutation labels against the template WT residue and checks table "
                "state-transition labels for consistency."
            ),
        }
        with (output_dir / "mutation_alignment_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)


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
    validator = Validator(args.data_root)
    validator.validate_all()
    validator.write_outputs(args.output_dir)
    print(json.dumps({
        "error_count": len(validator.errors),
        "warning_count": len(validator.warnings),
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
