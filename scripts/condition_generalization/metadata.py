"""Static protocol metadata only; this module never opens targets or curve arrays.

Original policy strings are mandatory for MATR.  The historical charge_protocol
JSON is retained for provenance, never reverse-engineered into a policy string.
"""
from __future__ import annotations

from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np


ISU_COMMIT = "d1f55356b4bb56b92c81b92d623d76de70345257"
ISU_CSV_SHA256 = "17ada351346a1932f05d4afbcb31b2f9a95c7bc6b4982fc11fd09000332f04d8"
ISU_CSV_GIT_BLOB_SHA = "ecc34f044e1ae91b1a422b76fc8f81ec207fbbe5"
ISU_URL = ("https://github.com/tingkai-li/early-prediction-varying-usage-data/blob/"
           + ISU_COMMIT + "/feature_extraction/cycling_conditions_wo_DoD.csv")
ISU_PROCESSOR_URL = ("https://github.com/Ruifeng-Tan/BatteryLife/blob/"
                     "3b17bb53202e10711deae0448c91f84144bb3dd9/"
                     "process_scripts/preprocess_ISU_ILCC.py")
ISU_README_URL = "https://ndownloader.figshare.com/files/43754898"
ISU_README_SHA256 = "46fb983297a4590c9fa3274172fbfe60a23e19242ecae21f2fee9fa424c85a57"
MATR_METHODS_URL = "https://web.mit.edu/braatzgroup/Severson_NatureEnergy_2019.pdf"
MATR_AUTHOR_URL = ("https://github.com/rdbraatz/"
                   "data-driven-prediction-of-battery-cycle-life-before-capacity-degradation")
# Author Load Data.ipynb and upstream BatteryML agree on all FIVE mappings;
# their prose says four, but both executable lists have five entries.
MATR_CONTINUATIONS = {"b2c7": "b1c0", "b2c8": "b1c1", "b2c9": "b1c2",
                      "b2c15": "b1c3", "b2c16": "b1c4"}
NUMERIC_FIELDS = ("charge_rate_1_C", "charge_rate_2_C", "switch_soc",
                  "fast_charge_end_soc", "discharge_rate_C", "nominal_capacity_Ah")
CATEGORY_FIELDS = ("cathode_family", "protocol_family")
EXISTENCE_FIELDS = ("second_stage_absent", "second_stage_unknown")
NORMALIZATION_VERSION = "decimal-original-policy-fastcharge-to-0.8-v1"


def sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _decimal(value) -> Decimal:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as error:
        raise ValueError("INVALID_STATIC_NUMBER") from error
    if not number.is_finite():
        raise ValueError("NONFINITE_STATIC_NUMBER")
    return number


def _canonical(number: Decimal) -> str:
    return format(number.normalize(), "f") if number else "0"


def normalize_matr_policy(policy: str) -> dict:
    """Parse C1(Q1%)-C2 exactly, dropping zero intervals and redundant switches."""
    if not isinstance(policy, str):
        raise ValueError("MATR_ORIGINAL_POLICY_STRING_REQUIRED")
    # Full match deliberately excludes VarCharge, '-new', and unknown suffixes.
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*C\s*\(\s*"
                         r"(\d+(?:\.\d+)?)\s*%\s*\)\s*-\s*"
                         r"(\d+(?:\.\d+)?)\s*C?\s*", policy)
    if not match:
        raise ValueError("MATR_INCOMPATIBLE_OR_UNKNOWN_POLICY_FAMILY")
    first, q_percent, second = map(_decimal, match.groups())
    q, end = q_percent / Decimal(100), Decimal("0.8")
    if not Decimal(0) <= q <= end or first <= 0 or second <= 0:
        raise ValueError("MATR_POLICY_OUTSIDE_ORIGINAL_FASTCHARGE_DOMAIN")
    intervals = [(first, Decimal(0), q), (second, q, end)]
    stages = []
    for rate, start, stop in intervals:
        if start == stop:
            continue
        if stages and stages[-1][0] == rate and stages[-1][2] == start:
            stages[-1] = (rate, stages[-1][1], stop)
        else:
            stages.append((rate, start, stop))
    key = ";".join(f"{_canonical(rate)}C@{_canonical(start)}:{_canonical(stop)}"
                   for rate, start, stop in stages)
    has_second = len(stages) == 2
    return {"policy_original": policy, "fast_charge_policy_key": key,
            "normalization_version": NORMALIZATION_VERSION,
            "effective_stages": [{"rate_C": _canonical(rate), "start_soc": _canonical(start),
                                   "end_soc": _canonical(stop)} for rate, start, stop in stages],
            "charge_rate_1_C": float(stages[0][0]),
            "charge_rate_2_C": float(stages[1][0]) if has_second else None,
            "switch_soc": float(stages[0][2]) if has_second else None,
            "fast_charge_end_soc": .8,
            "second_stage_state": "present" if has_second else "absent",
            "protocol_family": "two_stage_fast_charge" if has_second else "single_stage_fast_charge"}


def load_isu_rates(path: Path | str) -> dict[int, dict]:
    """Use the author table verbatim; no empirical/derived DoD is read."""
    if sha256(path) != ISU_CSV_SHA256:
        raise ValueError("PINNED_ISU_AUTHOR_TABLE_HASH_MISMATCH")
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = {"Group#", "Charging C-rate", "Charging Current",
                    "Discharging C-rate", "Discharging Current"}
        if set(reader.fieldnames or []) != expected:
            raise ValueError("ISU_AUTHOR_TABLE_SCHEMA_CHANGED")
        for entry in reader:
            group = int(entry["Group#"])
            if group in result:
                raise ValueError("DUPLICATE_AUTHOR_GROUP")
            charge = _decimal(entry["Charging C-rate"])
            discharge = _decimal(entry["Discharging C-rate"])
            result[group] = {"charge_C": float(charge), "discharge_C": float(discharge),
                             "pair_key": _canonical(charge) + "C/" + _canonical(discharge) + "C"}
    if len(result) != 64 or sorted(result) != list(range(1, 65)):
        raise ValueError("FIXED_AUTHOR_TABLE_MUST_HAVE_64_ROWS")
    return result


def _rate_matches(archived, field, expected) -> bool:
    value = archived.get(field)
    return value is not None and _decimal(value) == _decimal(expected)


def _read_policy_records(records) -> dict[str, dict]:
    if records is None:
        return {}
    if isinstance(records, (str, Path)):
        records = json.loads(Path(records).read_text(encoding="utf-8"))
    if isinstance(records, list):
        records = {row["battery_id"]: row for row in records}
    if not isinstance(records, dict):
        raise ValueError("MATR_POLICY_RECORD_MAPPING_REQUIRED")
    result = {}
    for key, value in records.items():
        if isinstance(value, str):
            # A bare string cannot establish original source provenance.
            raise ValueError("MATR_POLICY_SOURCE_AND_HASH_REQUIRED")
        if not value.get("source") or not value.get("source_sha256"):
            raise ValueError("MATR_POLICY_SOURCE_AND_HASH_REQUIRED")
        result[key] = value
    return result


def build_condition_census(archive_path, isu_csv, matr_policy_records=None,
                           eligible_ids=None) -> tuple[list[dict], dict]:
    """Build rows from static archive + source records + boolean eligibility IDs.

    eligible_ids is supplied by prefix/score-support auditing. No label values,
    stopping cycle, support length, EOL or model scores are accepted or opened.
    """
    if eligible_ids is None:
        raise ValueError("EXPLICIT_PREFIX_AND_SCORE_SUPPORT_ELIGIBLE_IDS_REQUIRED")
    eligible_ids = set(map(str, eligible_ids))
    archive = json.loads(Path(archive_path).read_text(encoding="utf-8"))
    archive_hash, rate_hash = sha256(archive_path), sha256(isu_csv)
    rates = load_isu_rates(isu_csv)
    policies = _read_policy_records(matr_policy_records)
    rows = []
    for original in sorted(archive, key=lambda x: x["battery_id"]):
        if original["domain"] not in ("MATR", "ISU_ILCC"):
            continue
        bid, source = original["battery_id"], original["domain"]
        row = {"battery_id": bid, "source_dataset": source, "physical_cell_id": "",
               "original_experiment_group": "", "split_group_id": "",
               "protocol_family": None, "cathode_family": None,
               **{field: None for field in NUMERIC_FIELDS},
               "second_stage_state": "unknown", "eligible": False,
               "exclusion_reason": "", "provenance": {"archive_sha256": archive_hash,
               "raw_sha256": original.get("raw_sha256"), "raw_bytes": original.get("raw_bytes")}}
        reasons = []
        if bid not in eligible_ids:
            reasons.append("NO_EXISTING_PREFIX_OR_NO_SCORABLE_V1_1_FUTURE")
        if not original.get("raw_sha256"):
            reasons.append("MISSING_RAW_IDENTITY_HASH")
        if source == "ISU_ILCC":
            identity = re.fullmatch(r"ISU[-_]ILCC_(G(\d+)C(\d+))\.pkl", bid)
            if identity is None or int(identity.group(2)) not in rates:
                reasons.append("ISU_ID_NOT_IN_AUTHOR_GROUP_TABLE")
            else:
                cell, group = identity.group(1), int(identity.group(2))
                rate = rates[group]
                row.update(physical_cell_id="ISU_ILCC/" + cell,
                           original_experiment_group=f"ISU_ILCC/G{group}",
                           split_group_id="ISU_ILCC/" + rate["pair_key"],
                           protocol_family="CC_CV", cathode_family="NMC",
                           charge_rate_1_C=rate["charge_C"], discharge_rate_C=rate["discharge_C"],
                           nominal_capacity_Ah=.25, second_stage_state="absent")
                if not (_rate_matches(original, "charge_max_rate_C", rate["charge_C"])
                        and _rate_matches(original, "discharge_max_rate_C", rate["discharge_C"])):
                    reasons.append("ISU_AUTHOR_RATE_ARCHIVE_MISMATCH")
                if (original.get("nominal_capacity_in_Ah") is None
                        or _decimal(original["nominal_capacity_in_Ah"]) != Decimal(".25")
                        or original.get("cathode_material") != "NMC"):
                    reasons.append("ISU_STATIC_SPEC_ARCHIVE_MISMATCH")
                row["provenance"].update(author_group=group, rate_table_url=ISU_URL,
                     rate_table_commit=ISU_COMMIT, rate_table_sha256=rate_hash,
                     material_capacity_source=ISU_README_URL + "#section-3.1",
                     physical_identity_source=ISU_README_URL + "#section-3.5",
                     readme_sha256=ISU_README_SHA256, processor_url=ISU_PROCESSOR_URL,
                     DoD_excluded="Empirical/first-cycle-derived DoD is not an independent planned value")
        else:
            identity = re.fullmatch(r"MATR_(b(\d+)c\d+)\.pkl", bid)
            if identity is None:
                reasons.append("MATR_UNVERIFIED_CELL_ID")
            else:
                cell, batch = identity.group(1), int(identity.group(2))
                row.update(physical_cell_id="MATR/" + MATR_CONTINUATIONS.get(cell, cell),
                           original_experiment_group=f"MATR/batch{batch}")
                row["provenance"].update(continuation_mapping=MATR_CONTINUATIONS,
                                         continuation_source=MATR_AUTHOR_URL + "/blob/master/Load%20Data.ipynb")
                if batch not in (1, 2, 3):
                    reasons.append("MATR_2019_OR_INCOMPATIBLE_FAMILY_EXCLUDED")
                elif bid not in policies:
                    reasons.append("MATR_MISSING_ORIGINAL_POLICY_STRING")
                else:
                    record = policies[bid]
                    try:
                        parsed = normalize_matr_policy(record.get("policy_readable", record.get("charge_policy")))
                        row.update(parsed)
                        row.update(split_group_id="MATR/" + parsed["fast_charge_policy_key"],
                                   cathode_family="LFP", nominal_capacity_Ah=1.1, discharge_rate_C=4.)
                        row["original_experiment_group"] += "/" + parsed["policy_original"]
                        row["provenance"].update(policy_source=record["source"],
                             policy_source_sha256=record["source_sha256"],
                             material_capacity_discharge_and_fastcharge_source=MATR_METHODS_URL + "#page=7")
                        if not _rate_matches(original, "discharge_max_rate_C", 4.):
                            reasons.append("MATR_DISCHARGE_ARCHIVE_MISMATCH")
                    except ValueError as error:
                        reasons.append(str(error))
        row["second_stage_absent"] = float(row["second_stage_state"] == "absent")
        row["second_stage_unknown"] = float(row["second_stage_state"] == "unknown")
        row["eligible"] = not reasons
        row["exclusion_reason"] = ";".join(reasons)
        rows.append(row)
    # A raw-file duplicate represents a physical identity even if it has a new name.
    by_raw = {}
    for row in rows:
        digest = row["provenance"]["raw_sha256"]
        if digest:
            key = (row["source_dataset"], digest)
            by_raw.setdefault(key, []).append(row)
    for copies in by_raw.values():
        physical = min(row["physical_cell_id"] for row in copies)
        for row in copies:
            row["physical_cell_id"] = physical
    schema = build_metadata_schema([row for row in rows if row["eligible"]])
    schema.update(archive_sha256=archive_hash, author_rate_csv_sha256=rate_hash,
                  public_sources=[{"url": ISU_URL, "commit": ISU_COMMIT, "sha256": rate_hash},
                                  {"url": ISU_README_URL, "sha256": ISU_README_SHA256},
                                  {"url": ISU_PROCESSOR_URL}, {"url": MATR_METHODS_URL},
                                  {"url": MATR_AUTHOR_URL}],
                  normalization_version=NORMALIZATION_VERSION,
                  excluded_counts=dict(Counter(reason for row in rows for reason in row["exclusion_reason"].split(";") if reason)),
                  cohort_eligibility="existing prefix eligibility and at least one scorable future V1.1 support point only",
                  physical_identity_limit="Public IDs and explicit continuation mapping; no private barcode/channel audit or exhaustive cross-release duplicate proof",
                  prohibited_inputs=["temperature", "DoD", "SOC_interval", "batch", "dataset_id", "cell_id", "G_number", "protocol_id", "future_y", "EOL", "model_error"])
    return rows, schema


def build_metadata_schema(rows: list[dict]) -> dict:
    """Freeze only the allowed subset, deleting cohort-constant base fields."""
    numeric, categories, existence, deleted, masks = [], [], [], {}, []
    for field in NUMERIC_FIELDS:
        values = {float(row[field]) for row in rows if row.get(field) is not None}
        presence = {row.get(field) is not None for row in rows}
        if len(values) > 1 or (values and len(presence) > 1):
            numeric.append(field)
            if len(presence) > 1:
                masks.append(field)
        else:
            deleted[field] = "no_verified_values" if not values else "cohort_constant"
    for field in CATEGORY_FIELDS:
        values = {row.get(field) for row in rows if row.get(field) is not None}
        if len(values) > 1:
            categories.append(field)
        else:
            deleted[field] = "cohort_constant_or_unknown"
    for field in EXISTENCE_FIELDS:
        if len({row.get(field) for row in rows}) > 1:
            existence.append(field)
        else:
            deleted[field] = "cohort_constant"
    return {"schema_version": "static-metadata-v1", "numeric_fields": numeric,
            "missing_indicator_fields": masks, "category_fields": categories,
            "existence_fields": existence, "deleted_fields": deleted,
            "M_available": bool(numeric or categories or existence),
            "field_source_contract": "verified planned/static values only; no target/curve/time-series reads",
            "group_keys": {"ISU_ILCC": "author charge_C/discharge_C pair across G groups",
                           "MATR": "ordered effective fast-charge stages across batches"}}


def fit_metadata_scaler(train_rows: list[dict], schema: dict) -> dict:
    if not train_rows:
        raise ValueError("METADATA_TRAIN_ROWS_REQUIRED")
    numeric = {}
    for field in schema["numeric_fields"]:
        values = np.asarray([row[field] for row in train_rows if row.get(field) is not None], dtype=np.float64)
        mean, std = (float(values.mean()), float(values.std())) if len(values) else (0., 1.)
        numeric[field] = {"mean": mean, "std": std if std > 0 else 1., "observed_train_count": len(values)}
    vocabulary = {field: ["__UNK__"] + sorted({str(row[field]) for row in train_rows if row.get(field) is not None})
                  for field in schema["category_fields"]}
    names = list(schema["numeric_fields"]) + [field + "__missing" for field in schema["missing_indicator_fields"]]
    names += list(schema["existence_fields"])
    names += [field + "=" + value for field in schema["category_fields"] for value in vocabulary[field]]
    return {"fit_role": "current_split_train_only", "schema": schema,
            "numeric": numeric, "vocabulary": vocabulary, "feature_names": names,
            "dimension": len(names), "train_ids": sorted(row["battery_id"] for row in train_rows)}


def encode_metadata(rows: list[dict], scaler: dict, *, enabled: bool = True) -> np.ndarray:
    """Disabled arms zero numeric, categories, and all missing/existence flags."""
    encoded = np.zeros((len(rows), scaler["dimension"]), dtype=np.float32)
    if not enabled:
        return encoded
    schema = scaler["schema"]
    for i, row in enumerate(rows):
        offset = 0
        for field in schema["numeric_fields"]:
            value = row.get(field)
            if value is not None:
                stat = scaler["numeric"][field]
                encoded[i, offset] = (float(value) - stat["mean"]) / stat["std"]
            offset += 1
        for field in schema["missing_indicator_fields"]:
            encoded[i, offset] = float(row.get(field) is None)
            offset += 1
        for field in schema["existence_fields"]:
            encoded[i, offset] = float(row[field])
            offset += 1
        for field in schema["category_fields"]:
            vocabulary = scaler["vocabulary"][field]
            value = str(row.get(field))
            position = vocabulary.index(value) if value in vocabulary else 0
            encoded[i, offset + position] = 1.
            offset += len(vocabulary)
    return encoded


def prepare_static_artifacts(archive_path, eligible_index_path, private_dir, public_dir,
                             matr_policy_records=None):
    """Freeze the final static cohort, schema, and jointly selected R/G splits.

    Cell IDs, original G IDs, policy strings and per-cell provenance stay PRIVATE.
    Public files contain only anonymous group descriptions, counts and hashes.
    This operation is deterministic and refuses to overwrite differing artifacts.
    """
    from .splits import generate_splits

    private_dir, public_dir = Path(private_dir), Path(public_dir)
    source_dir = private_dir / "sources"
    csv_path = source_dir / "cycling_conditions_wo_DoD.csv"
    eligibility = json.loads(Path(eligible_index_path).read_text(encoding="utf-8-sig"))
    # Do not inspect the recorded future-supported-point counts or numeric targets.
    eligible_ids = eligibility["eligible_ids"]
    rows, initial_schema = build_condition_census(archive_path, csv_path,
        matr_policy_records=matr_policy_records, eligible_ids=eligible_ids)
    splits, support = generate_splits(rows)
    final_ids = set(support["cohort_ids"])
    cohort = [row for row in rows if row["battery_id"] in final_ids]
    schema = {**initial_schema, **build_metadata_schema(cohort)}
    schema.update(included_sources=support["included_sources"],
                  final_cohort_cells=len(cohort), final_cohort_groups=len({r["split_group_id"] for r in cohort}),
                  final_schema_built_after_source_exclusions=True,
                  metadata_input_scope="Static charge/discharge rates and legal nonconstant subset only")
    for row in rows:
        row["included_in_final_cohort"] = row["battery_id"] in final_ids
        if row["eligible"] and not row["included_in_final_cohort"]:
            row["exclusion_reason"] = "SOURCE_NO_COMMON_FEASIBLE_PREREGISTERED_G"

    def write_exact(path, value):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise RuntimeError("STATIC_ARTIFACT_IDENTITY_CHANGED:" + path.name)
        path.write_text(text, encoding="utf-8", newline="\n")

    source_specs = [
        ("cycling_conditions_wo_DoD.csv", ISU_URL, ISU_COMMIT),
        ("README_V2.0.pdf", ISU_README_URL, "figshare_file_43754898"),
        ("ISU_preprocess_pinned.py", ISU_PROCESSOR_URL, "3b17bb53202e10711deae0448c91f84144bb3dd9"),
        ("MATR_author_Load_Data.ipynb", MATR_AUTHOR_URL + "/blob/master/Load%20Data.ipynb",
         "git_blob_787cb223d94718145971cbe5c075d72fbc5de3c7"),
    ]
    sources = []
    for name, url, version in source_specs:
        path = source_dir / name
        if not path.exists():
            raise RuntimeError("REQUIRED_SOURCE_SNAPSHOT_MISSING:" + name)
        data = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if name == "cycling_conditions_wo_DoD.csv" and blob != ISU_CSV_GIT_BLOB_SHA:
            raise RuntimeError("AUTHOR_CSV_GIT_BLOB_HASH_MISMATCH")
        if name == "README_V2.0.pdf" and hashlib.sha256(data).hexdigest() != ISU_README_SHA256:
            raise RuntimeError("AUTHOR_README_HASH_MISMATCH")
        if name == "MATR_author_Load_Data.ipynb" and blob != "787cb223d94718145971cbe5c075d72fbc5de3c7":
            raise RuntimeError("AUTHOR_CONTINUATION_CODE_BLOB_HASH_MISMATCH")
        sources.append({"file": name, "url": url, "version": version,
                        "sha256": hashlib.sha256(data).hexdigest(), "git_blob_sha1": blob, "bytes": len(data)})
    source_lock = {"date": "2026-10-28", "sources": sources,
        "ISU_readme_evidence": {"3.1": "NMC/graphite, rated capacity 0.25 Ah",
            "3.5": "GxxCy uniquely identifies each physical cell",
            "3.3_3.4": "DoD/cutoffs/RPT differ; no DoD or temperature is an M input"},
        "MATR_continuation_mapping": MATR_CONTINUATIONS,
        "MATR_original_policy_status": "Missing locally; mixed-SOC archived protocol JSON is not reverse-engineered",
        "future_values_used_for_metadata_or_splits": False}
    write_exact(source_dir / "SOURCE_PROVENANCE.json", source_lock)
    schema["source_provenance_sha256"] = sha256(source_dir / "SOURCE_PROVENANCE.json")
    support.update(eligibility_index_sha256=sha256(eligible_index_path))
    write_exact(private_dir / "CONDITION_CENSUS.json", rows)
    write_exact(private_dir / "CONDITION_SCHEMA.json", schema)
    support["condition_schema_sha256"] = sha256(private_dir / "CONDITION_SCHEMA.json")
    write_exact(private_dir / "SPLITS.json", splits)
    write_exact(private_dir / "SPLIT_DESIGN_SUPPORT.json", support)
    fields = sorted({key for row in rows for key in row})
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                         for key, value in row.items()})
    census_csv = private_dir / "CONDITION_CENSUS.csv"
    if census_csv.exists() and census_csv.read_text(encoding="utf-8") != buffer.getvalue():
        raise RuntimeError("STATIC_ARTIFACT_IDENTITY_CHANGED:CONDITION_CENSUS.csv")
    census_csv.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")
    summary = []
    for source in sorted({row["source_dataset"] for row in rows}):
        all_source = [row for row in rows if row["source_dataset"] == source]
        included = [row for row in all_source if row["included_in_final_cohort"]]
        summary.append({"source_dataset": source, "archived_cells": len(all_source),
            "eligible_static_cells": sum(row["eligible"] for row in all_source), "final_cells": len(included),
            "original_experiment_groups": len({row["original_experiment_group"] for row in included}),
            "final_split_groups": len({row["split_group_id"] for row in included}),
            "exclusions": dict(Counter(row["exclusion_reason"] for row in all_source if row["exclusion_reason"]))})
    public_support = json.loads(json.dumps(support))
    public_support.pop("cohort_ids")
    for split_support in public_support["splits"].values():
        for source_summary in split_support["by_source"].values():
            for value in source_summary.values():
                value.pop("ids", None)
        for description in split_support["protocol_support"]:
            gid = description.pop("split_group_id")
            description["anonymous_group_id"] = hashlib.sha256(gid.encode()).hexdigest()[:16]
    public_support["private_artifact_sha256"] = {
        name: sha256(private_dir / name) for name in ("CONDITION_CENSUS.json", "CONDITION_CENSUS.csv", "SPLITS.json")}
    write_exact(public_dir / "CONDITION_SCHEMA.json", schema)
    write_exact(public_dir / "CONDITION_CENSUS_SUMMARY.json", summary)
    write_exact(public_dir / "SPLIT_DESIGN_SUPPORT.json", public_support)
    return rows, schema, splits, support
