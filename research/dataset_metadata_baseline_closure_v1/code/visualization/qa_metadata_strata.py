"""Independent public-table arithmetic and privacy QA for metadata strata."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

from scoring import file_sha, read_json, require, write_json


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def run(public_root, summary_path, battery_equal_path):
    root = Path(public_root)
    protocol = read_json(root / "METADATA_STRATA_PROTOCOL.json")
    summary = read_json(summary_path)
    domain_rows = read_csv(root / "DOMAIN_METADATA_STRATA_RISKS.csv")
    global_rows = read_csv(root / "GLOBAL_METADATA_STRATA_RISKS.csv")
    paired = read_csv(root / "DOMAIN_METADATA_STRATA_PAIRED_GAINS.csv") + read_csv(root / "GLOBAL_METADATA_STRATA_PAIRED_GAINS.csv")
    risks = domain_rows + global_rows
    checks = {}
    def check(name, ok):
        require(ok, "METADATA_STRATA_QA_FAILED_" + name)
        checks[name] = True
    check("exact576_join", protocol["cohort_cells"] == protocol["exact_join_cells"] == 576 and protocol["unmatched_cells"] == 0)
    check("source_metadata_and_risk_hashes_present", all(len(value) == 64 for value in protocol["input_sha256"].values()))
    check("same_current_top5", protocol["selected_models"] == summary["figure_models"])
    check("zero_new_target_arrays_and_updates", protocol["new_target_arrays_read"] == protocol["optimizer_updates"] == 0)
    check("no_private_ids_in_public_headers", all("id" not in row and "battery_id" not in row and "cell_file" not in row for row in risks + paired))
    check("small_group_risk_suppression", all(all(row[key] == "" for key in ("MAPE", "MAE", "mean_cell_RMSE")) for row in risks if int(row["cells"]) < 2))
    check("small_group_gain_and_improvement_suppression", all(all(value == "" for key, value in row.items() if key.startswith(("mean_gain_", "improved_cells_", "worsened_cells_", "tied_cells_", "improvement_fraction_"))) for row in paired if int(row["cells"]) < 2))
    check("provenance_and_status_support", all(sum(json.loads(row["metadata_status_counts"]).values()) == int(row["cells"])
          and sum(json.loads(row["provenance_counts"]).values()) == int(row["cells"]) for row in risks))
    indexed = {(row["scope"], row["domain"], row["field"], row["value"], row["window"], row["model"]): row for row in risks}
    max_difference, pair_checks = 0., 0
    for row in paired:
        if int(row["cells"]) < 2:
            continue
        key = tuple(row[key] for key in ("scope", "domain", "field", "value", "window"))
        baseline, candidate = indexed[key + (row["baseline"],)], indexed[key + ("SR-111",)]
        check_key = (int(row["cells"]) == int(baseline["cells"]) == int(candidate["cells"]))
        require(check_key, "METADATA_STRATA_PAIRED_SUPPORT_CHANGED")
        for metric, risk_key in (("MAPE", "MAPE"), ("MAE", "MAE"), ("RMSE", "mean_cell_RMSE")):
            difference = abs(float(row["mean_gain_"+metric]) - (float(baseline[risk_key]) - float(candidate[risk_key])))
            max_difference = max(max_difference, difference)
            count = sum(int(row[k+metric]) for k in ("improved_cells_", "worsened_cells_", "tied_cells_"))
            require(count == int(row["cells"]), "METADATA_STRATA_IMPROVEMENT_COUNTS_CHANGED")
            require(abs(float(row["improvement_fraction_"+metric])-int(row["improved_cells_"+metric])/count) <= 1e-12, "METADATA_STRATA_IMPROVEMENT_FRACTION_CHANGED")
            pair_checks += 1
    check("paired_gain_and_improvement_arithmetic", max_difference <= 1e-10)
    domain_reference = {(row["model"], row["domain"], row["window"]): row for row in summary["domain_metrics"]}
    battery_reference = {(row["model"], row["window"]): row for row in read_json(battery_equal_path)["rows"]}
    reconstruction_counts = {}
    for scope, rows, reference in (("within_domain", domain_rows, domain_reference), ("cross_domain_confounded", global_rows, battery_reference)):
        grouped = defaultdict(list)
        for row in rows:
            grouped[(row["model"], row["domain"], row["field"], row["window"])].append(row)
        count = 0
        for (model, domain, field, window), group in grouped.items():
            positive = [row for row in group if int(row["cells"]) > 0]
            if not positive or any(row["MAPE"] == "" for row in positive):
                continue
            key = (model, domain, window) if scope == "within_domain" else (model, window)
            expected = reference[key]
            cells = sum(int(row["cells"]) for row in positive)
            require(cells == int(expected["cells"]), "METADATA_STRATA_PARTITION_CELL_COUNT_CHANGED")
            for metric, risk_key in (("MAPE", "MAPE"), ("MAE", "MAE"), ("RMSE", "mean_cell_RMSE")):
                value = sum(int(row["cells"])*float(row[risk_key]) for row in positive)/cells
                expected_key = metric if scope == "within_domain" else (risk_key if metric == "RMSE" else metric)
                max_difference = max(max_difference, abs(value-float(expected[expected_key])))
            count += 1
        reconstruction_counts[scope] = count
    check("group_weighted_risks_reconstruct_existing_totals", max_difference <= 1e-10)
    check("unknown_temperature_preserved", any(row["domain"] == "CALCE" and row["field"] == "temperature_setpoint_C" and row["value"] == "UNKNOWN" and row["window"] == "full" and int(row["cells"]) == 5 for row in domain_rows))
    check("code_derived_provenance_preserved", protocol["metadata_provenance_counts"]["chemistry"].get("code_derived") == 35)
    check("global_confounding_explicit", "severely confounded" in protocol["global_scope"])
    private_path = re.compile(r"(?:[A-Za-z]:[\\/]|/home/|/data1/)")
    files = [path for path in root.iterdir() if path.is_file() and path.name != "METADATA_STRATA_QA.json"]
    check("no_private_absolute_paths_in_public_files", all(private_path.search(path.read_text(encoding="utf-8-sig")) is None for path in files))
    result = dict(status="PASS_PUBLIC_METADATA_STRATA_INDEPENDENT_QA", checks=checks,
        units=dict(MAPE="percent", MAE="native SOH", mean_cell_RMSE="native SOH",
                   mean_gain_MAPE="percentage points", mean_gain_MAE="native SOH", mean_gain_RMSE="native SOH"),
        paired_metric_comparisons=pair_checks, reconstructed_group_partitions=reconstruction_counts,
        maximum_absolute_metric_difference=max_difference, target_arrays_read=0, private_cell_rows_read=0,
        optimizer_updates=0, public_files_sha256={path.name: file_sha(path) for path in files})
    write_json(root / "METADATA_STRATA_QA.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--battery-equal", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.public_root, args.summary, args.battery_equal)
    print(result["status"], len(result["checks"]), result["maximum_absolute_metric_difference"])
