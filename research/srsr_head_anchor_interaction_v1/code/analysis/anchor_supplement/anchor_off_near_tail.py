"""Fixed-support near/tail readout-removal summaries from derived CSV only."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


ARMS = ("SR111-AnchorRaw", "SR111-AnchorDeep")
READOUTS = ("original", "anchor_readout_removed")
METRICS = ("MAPE", "MAE", "RMSE")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def read_rows(path, role):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["role"] != role or row["model"] not in ARMS or int(row["fitted_seeds"]) != 3:
            raise ValueError("COMPLETE_THREE_SEED_ANCHOR_RISK_ROWS_REQUIRED")
        row["points"] = int(row["points"])
        for metric in METRICS:
            row[metric] = float(row[metric])
            if not math.isfinite(row[metric]):
                raise ValueError("FINITE_DERIVED_RISK_REQUIRED")
    return rows


def pair_rows(rows):
    lookup, contexts = {}, set()
    for row in rows:
        if row["window"] not in ("near", "tail"):
            continue
        context = (row["role"], row["evaluation_fold"], row["domain"], row["id"])
        key = (*context, row["model"], row["readout"], row["window"])
        if key in lookup:
            raise ValueError("DUPLICATE_FIXED_SUPPORT_RISK")
        lookup[key] = row
        contexts.add(context)
    output = []
    for context in sorted(contexts):
        needed = [(*context, model, readout, window)
                  for model in ARMS for readout in READOUTS for window in ("near", "tail")]
        if not all(key in lookup for key in needed):
            continue
        for window in ("near", "tail"):
            counts = {lookup[(*context, model, readout, window)]["points"]
                      for model in ARMS for readout in READOUTS}
            if len(counts) != 1:
                raise ValueError("FIXED_CROSS_ARM_SUPPORT_CHANGED")
        for model in ARMS:
            result = dict(role=context[0], evaluation_fold=context[1], domain=context[2], id=context[3], model=model)
            for window in ("near", "tail"):
                original = lookup[(*context, model, READOUTS[0], window)]
                removed = lookup[(*context, model, READOUTS[1], window)]
                if original["points"] != removed["points"]:
                    raise ValueError("READOUT_SCORE_SUPPORT_MISMATCH")
                result[window + "_points"] = original["points"]
                for metric in METRICS:
                    result[window + "_original_" + metric] = original[metric]
                    result[window + "_removed_" + metric] = removed[metric]
                    result[window + "_removed_minus_original_" + metric] = removed[metric] - original[metric]
            for metric in METRICS:
                near = result["near_removed_minus_original_" + metric]
                tail = result["tail_removed_minus_original_" + metric]
                result["both_improve_when_removed_" + metric] = int(near < 0 and tail < 0)
                result["both_worsen_when_removed_" + metric] = int(near > 0 and tail > 0)
                result["near_only_improves_when_removed_" + metric] = int(near < 0 and tail > 0)
                result["tail_only_improves_when_removed_" + metric] = int(near > 0 and tail < 0)
                result["directional_conflict_" + metric] = int(near * tail < 0)
                result["has_tie_" + metric] = int(near == 0 or tail == 0)
            output.append(result)
    return output


def aggregate(rows, keys, role):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    count_key = "paired_cells" if role == "target" else "paired_cell_contexts"
    for values, group in sorted(groups.items()):
        numeric = [key for key, value in group[0].items() if isinstance(value, (int, float))]
        entry = dict(zip(keys, values), **{count_key: len(group)})
        entry.update({key: sum(row[key] for row in group) / len(group) for key in numeric})
        for window in ("near", "tail"):
            entry[window + "_points_total"] = sum(row[window + "_points"] for row in group)
            entry[window + "_points_mean"] = entry.pop(window + "_points")
        output.append(entry)
    return output


def equal_groups(rows, keys, child_key, role):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    count_key = "paired_cells" if role == "target" else "paired_cell_contexts"
    for values, group in sorted(groups.items()):
        if len({row[child_key] for row in group}) != len(group):
            raise ValueError("DUPLICATE_EQUAL_WEIGHT_CONTEXT")
        numeric = [key for key, value in group[0].items() if isinstance(value, (int, float))
                   and key not in (count_key, "contributing_contexts") and not key.endswith("_total")]
        entry = dict(zip(keys, values), contributing_contexts=len(group),
                     **{count_key: sum(row[count_key] for row in group)})
        entry.update({key: sum(row[key] for row in group) / len(group) for key in numeric})
        for window in ("near", "tail"):
            entry[window + "_points_total"] = sum(row[window + "_points_total"] for row in group)
        output.append(entry)
    return output


def run(private_root, diagnostic_public, public_output, private_output):
    public_output, private_output = Path(public_output).resolve(), Path(private_output).resolve()
    if private_output == public_output or private_output.is_relative_to(public_output):
        raise ValueError("PRIVATE_IDENTITIES_MUST_REMAIN_OUTSIDE_PUBLIC_OUTPUT")
    summaries = {}
    for role in ("source", "target"):
        summary_path = Path(diagnostic_public) / role / "ANCHOR_READOUT_DIAGNOSTIC_SUMMARY.json"
        diagnostic = json.loads(summary_path.read_text(encoding="utf-8"))
        if (diagnostic["status"] != "COMPLETE" or diagnostic["completed_archives"] != 60
                or any(diagnostic["incomplete_three_seed_groups"].values())):
            raise ValueError("COMPLETE_AUTHENTICATED_READOUT_DIAGNOSTICS_REQUIRED")
        path = Path(private_root) / role / "CELL_THREE_SEED_RISKS.csv"
        paired = pair_rows(read_rows(path, role))
        if not paired:
            raise ValueError("NONEMPTY_FIXED_NEAR_TAIL_SUPPORT_REQUIRED")
        write_csv(private_output / role / "OFF_NEAR_TAIL_CELL_PAIRS.csv", paired)
        prefix = ("model", "evaluation_fold", "domain") if role == "source" else ("model", "domain")
        domain_rows = aggregate(paired, prefix, role)
        write_csv(public_output / role / "OFF_NEAR_TAIL_DOMAIN.csv", domain_rows)
        if role == "target":
            global_rows = aggregate(paired, ("model",), role)
            equal = equal_groups(domain_rows, ("model",), "domain", role)
            write_csv(public_output / role / "OFF_NEAR_TAIL_GLOBAL_CELL_EQUAL.csv", global_rows)
            write_csv(public_output / role / "OFF_NEAR_TAIL_DOMAIN_EQUAL.csv", equal)
        else:
            folds = equal_groups(domain_rows, ("model", "evaluation_fold"), "domain", role)
            equal = equal_groups(folds, ("model",), "evaluation_fold", role)
            write_csv(public_output / role / "OFF_NEAR_TAIL_FOLD_SOURCE_DOMAIN_EQUAL.csv", folds)
            write_csv(public_output / role / "OFF_NEAR_TAIL_FOLD_EQUAL.csv", equal)
        summaries[role] = dict(status="COMPLETE_FIXED_SUPPORT_DERIVED_CSV_ONLY",
            supplement_code_sha256=sha(Path(__file__)),
            input_risk_csv_sha256=sha(path), parent_summary_sha256=sha(summary_path),
            summary=equal, array_decodes=0, neural_forwards=0, optimizer_updates=0,
            support="intersection_of_both_Anchor_arms_both_readouts_near_and_tail_before_risk_comparison",
            source_overlap="evaluation_fold_and_original_domain_preserved_cell_contexts" if role == "source" else None,
            sign="removed_minus_original_positive_means_removal_worsens", confidence_intervals_computed=False,
            model_ranking_modified=False)
    public_output.mkdir(parents=True, exist_ok=True)
    (public_output / "OFF_NEAR_TAIL_SUMMARY.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--diagnostic-public", type=Path, required=True)
    parser.add_argument("--public-output", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.private_root, args.diagnostic_public, args.public_output, args.private_output)
    print(json.dumps({role: dict(status=row["status"], model_summaries=len(row["summary"]),
        array_decodes=0, neural_forwards=0, optimizer_updates=0) for role, row in result.items()},
        ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
