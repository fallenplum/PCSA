"""Bounded source recovery and causal-preprocessing checks for five origins.

This module never reconstructs missing cycle identities by assumption. Public
output is aggregate-only. Original filenames and downloaded metadata stay private.
"""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BATTERYLIFE = ROOT.parent.parent / "BatteryLife"
AUDIT = ROOT.parent / "_prefix_cycle_coordinate_audit_worktree"
STAGE = "physical_cycle100_pm16_sr111_v1"
PRIVATE = ROOT / ".cache" / STAGE / "recovery" / "other_origins"
PUBLIC = ROOT / "results" / STAGE
DOMAINS = ("HUST", "SNL", "Stanford_2", "UL_PUR", "MATR")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_functions(filename, names):
    path = BATTERYLIFE / "process_scripts" / filename
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == set(names)
    namespace = {"np": np, "pd": pd}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def synthetic_suffix_checks():
    """Hold physical counters 1..100 fixed and change only the future suffix.

    The voltage marker identifies which source cycle was copied by the original
    converter. This is an operator counterexample, not a cohort contamination rate.
    """
    count = 1000
    capacity = 1 - 0.0001 * np.arange(count)
    capacity[49] += 0.02
    altered = capacity.copy()
    altered[100:] = 0.8 + np.random.default_rng(20261108).normal(0, 0.2, count - 100)
    np.testing.assert_array_equal(capacity[:100], altered[:100])
    counters = np.arange(1, count + 1)

    def frame(values):
        return pd.DataFrame({"Cycle_Index": counters, "Test_Time (s)": counters,
                             "Discharge_Capacity (Ah)": values,
                             "Voltage (V)": counters.astype(float)})

    snl = original_functions("preprocess_SNL.py",
                             {"find_forward_imputation_cycle", "clean_snl_cell"})
    ul = original_functions("preprocess_UL_PUR.py",
                            {"find_forward_imputation_cycle", "clean_cell",
                             "_clean_helper", "hampel_filter"})
    rows = []
    for domain, functions in (("SNL", snl), ("UL_PUR", ul)):
        outputs = []
        for values in (capacity, altered):
            source = frame(values)
            if domain == "SNL":
                result, _ = functions["clean_snl_cell"]("SNL_0-100", source, source.copy())
            else:
                result, _ = functions["clean_cell"](source, source.copy(), shifts=3)
            prefix = result[result.Cycle_Index <= 100].set_index("Cycle_Index")
            outputs.append(prefix["Voltage (V)"].sort_index().to_numpy())
        assert all(len(values) == 100 for values in outputs)
        changed = np.flatnonzero(outputs[0] != outputs[1]) + 1
        assert len(changed) > 0
        rows.append({"domain": domain, "prefix_original_counter_end": 100,
                     "suffix_original_counter_start": 101,
                     "prefix_source_data_equal": True,
                     "converted_prefix_changed": True,
                     "changed_prefix_slot_count": len(changed),
                     "synthetic_affected_counter_numbers": changed.tolist(),
                     "counter50_original_donor_before": int(outputs[0][49]),
                     "counter50_original_donor_after": int(outputs[1][49]),
                     "interpretation": "operator_future_dependence_counterexample_only"})
    return {"status": "PASS_OPERATOR_COUNTEREXAMPLES_REPRODUCED", "rows": rows,
            "real_batteries_scored": 0, "neural_updates": 0,
            "real_cohort_leakage_prevalence_estimated": False}


def documented_csv_probes():
    """HEAD only the 68 documented public files for the fixed 34-cell subset."""
    import requests
    cohort = read(AUDIT / ".cache/prefix_cycle_coordinate_audit_v1/CELL_COORDINATE_CROSSWALK.json")["rows"]
    requested = []
    for row in cohort:
        if row["domain"] not in ("SNL", "UL_PUR"):
            continue
        for kind in ("cycle_data", "timeseries"):
            filename = row["battery_id"][:-4] + "_" + kind + ".csv"
            requested.append({"battery_id": row["battery_id"], "domain": row["domain"],
                              "kind": kind, "required_original_filename": filename,
                              "documented_url": "https://www.batteryarchive.org/data/" + filename})
    assert len(requested) == 68

    def probe(row):
        result = dict(row)
        try:
            response = requests.head(row["documented_url"], timeout=25, allow_redirects=True)
            result.update(status=response.status_code, headers=dict(response.headers),
                          final_url=response.url)
        except requests.RequestException as error:
            result["error_type"] = type(error).__name__
        return result

    with ThreadPoolExecutor(max_workers=3) as executor:
        responses = list(executor.map(probe, requested))
    value = {"request_method": "HEAD", "private_credentials_used": False,
             "fixed_cells": 34, "required_original_files": 68, "rows": responses}
    write(PRIVATE / "REQUIRED_BATTERYARCHIVE_ORIGINAL_FILES_AND_PROBES.json", value)
    print("DOCUMENTED_CSV_HEAD_STATUS", dict(Counter(str(r.get("status", r.get("error_type")))
                                                   for r in responses)), flush=True)
    return value


def summarize():
    cohort = read(AUDIT / ".cache/prefix_cycle_coordinate_audit_v1/CELL_COORDINATE_CROSSWALK.json")["rows"]
    counts = Counter(row["domain"] for row in cohort)
    converters = {domain: "preprocess_" + ("Stanford" if domain == "Stanford_2" else domain) + ".py"
                  for domain in DOMAINS}
    scripts = {domain: {"filename": filename,
                        "sha256": digest(BATTERYLIFE / "process_scripts" / filename)}
               for domain, filename in converters.items()}
    checks = synthetic_suffix_checks()
    write(PRIVATE / "SYNTHETIC_UPSTREAM_SUFFIX_COUNTEREXAMPLES.json", checks)
    candidates = []
    for domain in DOMAINS:
        directory = BATTERYLIFE / "dataset" / domain
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".csv", ".json", ".zip", ".gz", ".mat", ".xls", ".xlsx"}:
                candidates.append({"domain": domain, "path": str(path), "bytes": path.stat().st_size})
    write(PRIVATE / "KNOWN_DOMAIN_DIRECTORY_ORIGINAL_FILE_INVENTORY.json",
          {"scope": "five known BatteryLife dataset directories only", "rows": candidates})
    probes_path = PRIVATE / "REQUIRED_BATTERYARCHIVE_ORIGINAL_FILES_AND_PROBES.json"
    probes = read(probes_path) if probes_path.exists() else {"rows": []}
    head_counts = Counter(str(row.get("status", row.get("error_type"))) for row in probes["rows"])
    published_matches = read(PRIVATE / "BA_PUBLIC_COHORT_ID_MATCHES.json")
    assert len(published_matches) == 34
    assert all(len(row["public_exact_after_rate_separator_normalization"]) == 1
               for row in published_matches)
    published_result = read(PRIVATE / "BA_PUBLIC_DISCHARGE_CACHED_RESULT.json")["query_result"]["data"]
    published_columns = [row["name"] for row in published_result["columns"]]
    assert len(published_result["rows"]) == 766
    assert published_columns == ["cell_id", "cycle_time", "v", "row_m", "label", "row"]
    hust_directory = read(PRIVATE / "HUST_ZIP_CENTRAL_DIRECTORY.json")
    assert len(hust_directory["entries"]) == 78
    assert sum(row["name"].endswith(".pkl") for row in hust_directory["entries"]) == 77
    public_rows = [
        {"domain": "HUST", "batteries": counts["HUST"],
         "available_mapping": "converter uses original source dictionary key cycle+1; named two-cycle skip is outside fixed cohort",
         "remaining_requirement": "authenticate raw original dictionary products and experimental cycling origin",
         "physical_prefix_certified": False},
        {"domain": "SNL", "batteries": counts["SNL"],
         "available_mapping": "converter imputes excluded/missing cycles then drops selected half cycles and compacts numbering",
         "remaining_requirement": "original timeseries/cycle_data plus donor provenance and aging/RPT cycle convention",
         "physical_prefix_certified": False},
        {"domain": "Stanford_2", "batteries": counts["Stanford_2"],
         "available_mapping": "converter compacts original cycle_index and discards one record called formation in code",
         "remaining_requirement": "original interpolated JSON cycle indices and formation-to-aging transition; official data description separates raw formation from structured aging, so the converter comment alone cannot authenticate the dropped record role",
         "physical_prefix_certified": False},
        {"domain": "UL_PUR", "batteries": counts["UL_PUR"],
         "available_mapping": "converter imputes cycles, discards original Cycle_Index below12 and subtracts11",
         "remaining_requirement": "original timeseries/cycle_data and role of first11 cycles; restore donor provenance",
         "physical_prefix_certified": False},
        {"domain": "MATR", "batteries": counts["MATR"],
         "available_mapping": "prior audit authenticates all103 original summary counters and each actual100th waveform",
         "remaining_requirement": "declare original experimental counter as origin or document any formation offset; reconstruct full supervised coordinate axis",
         "physical_prefix_certified": False}]
    result = {"status": "ORIGINAL_PROVENANCE_INCOMPLETE_FAIL_CLOSED", "domains": public_rows,
              "converter_authentication": scripts,
              "known_domain_directory_original_candidate_counts": dict(Counter(row["domain"] for row in candidates)),
              "upstream_suffix_counterexample_summary": checks,
              "batteryarchive_fixed_cells": 34, "batteryarchive_required_original_csv_files": 68,
              "documented_csv_head_status_counts": dict(head_counts),
              "official_published_dropdown_matches": 34,
              "published_discharge_query_test": {"status": "RETRIEVED", "frozen_SNL_cells": 1,
                  "requested_original_counter_positions": [1, 50, 100], "waveform_points": 766,
                  "columns": ["cell_id", "cycle_time", "v", "row_m", "label", "row"],
                  "complete_VIQ_available": False, "current_or_capacity_fields_returned": False},
              "stanford_original_archive_content_length": 15639357254,
              "hust_original_zip_content_length": 1188136932,
              "hust_provider_zip_sha256": "071d24617153693b0d29059568525e620f6af6512acc9d00c98c7adcf15125db",
              "hust_zip_directory_recovered": {"new_HTTP_bytes": 131072, "pkl_members": 77,
                  "all_current_HUST_members_waveform_verified": False,
                  "full_archive_provider_SHA256_rehashed": False},
              "full_raw_archives_downloaded": False, "training_started": False,
              "source_urls": [
                  "https://data.mendeley.com/datasets/nsc7hnsg4s/2",
                  "https://data.matr.io/8/",
                  "https://www.batteryarchive.org/study_summaries.html",
                  "https://www.batteryarchive.org/faq.html",
                  "https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/dataprepare.md",
                  "https://github.com/BikingJesus/batteryarchive/blob/main/data_transfer.py",
                  "https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation/blob/master/LoadData.m"],
              "interpretation": "synthetic checks demonstrate operator dependence, not actual affected-cohort prevalence"}
    write(PUBLIC / "OTHER_ORIGINS_RECOVERY.json", result)
    print("OTHER_ORIGINS_RECOVERY_RECORDED", len(public_rows), "PHYSICAL_CERTIFICATION_INCOMPLETE", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-documented-csv", action="store_true")
    arguments = parser.parse_args()
    if arguments.probe_documented_csv:
        documented_csv_probes()
    summarize()
