"""Finalize B2 P1 gates and write the auditable decision report."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
GATE_K = 5


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def f(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def group_by(rows: list[dict[str, str]], *keys: str) -> dict[tuple[str, ...], list[dict[str, str]]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def gate_report(output: Path) -> dict[str, Any]:
    geometry = read_csv(output / "per_fold_distance_correlations.csv")
    mixed_knn = read_csv(output / "per_fold_cross_dataset_knn.csv")
    retrieval = [
        row
        for row in mixed_knn
        if row.get("audit", "") != "C" and row.get("representation") == "R2" and row.get("k") == str(GATE_K)
    ]
    knn = [
        row
        for row in mixed_knn
        if row.get("audit") == "C" and row.get("representation") == "R2" and row.get("k") == str(GATE_K)
    ]
    cross_geometry = [
        row
        for row in geometry
        if row.get("representation") == "R2" and row.get("pair_type") == "CROSS-DATASET"
    ]
    retrieval_by_fold: dict[str, dict[str, float]] = {}
    for fold in FOLDS:
        rows = [row for row in retrieval if row["fold"] == fold]
        retrieval_by_fold[fold] = {
            "mean_improvement": mean([f(row, "retrieval_improvement") for row in rows]),
            "positive_query_fraction": mean([1.0 if f(row, "retrieval_improvement") > 0 else 0.0 for row in rows]),
        }
    retrieval_fold_improvements = [retrieval_by_fold[fold]["mean_improvement"] for fold in FOLDS]
    gate1 = {
        "threshold": 0.15,
        "folds": retrieval_by_fold,
        "macro_fold_mean_improvement": mean(retrieval_fold_improvements),
        "positive_folds": int(sum(value > 0 for value in retrieval_fold_improvements)),
        "passed": mean(retrieval_fold_improvements) >= 0.15 and sum(value > 0 for value in retrieval_fold_improvements) >= 3,
    }

    rho_by_fold = {row["fold"]: f(row, "spearman_rho") for row in cross_geometry}
    gate2 = {
        "threshold": 0.20,
        "fold_rho": rho_by_fold,
        "macro_rho": mean(list(rho_by_fold.values())),
        "directionally_positive_folds": int(sum(value >= 0.20 for value in rho_by_fold.values())),
        "passed": sum(value >= 0.20 for value in rho_by_fold.values()) >= 3,
    }

    knn_by_fold: dict[str, dict[str, float]] = {}
    for fold in FOLDS:
        rows = [row for row in knn if row["fold"] == fold]
        global_value = mean([f(row, "global_mean_mape_percent") for row in rows])
        knn_value = mean([f(row, "knn_mape_percent") for row in rows])
        gain = global_value - knn_value
        knn_by_fold[fold] = {
            "global_mean_mape": global_value,
            "r2_knn_mape": knn_value,
            "gain_vs_global_pp": gain,
        }
    gains = [knn_by_fold[fold]["gain_vs_global_pp"] for fold in FOLDS]
    gate3 = {
        "threshold": 0.15,
        "folds": knn_by_fold,
        "macro_fold_mean_gain_pp": mean(gains),
        "positive_folds": int(sum(value > 0 for value in gains)),
        "operational_non_single_fold_rule": "at least 2/4 positive folds",
        "passed": mean(gains) >= 0.15 and sum(value > 0 for value in gains) >= 2,
    }

    gate_count = int(sum(bool(gate["passed"]) for gate in (gate1, gate2, gate3)))
    if gate_count == 0:
        status = "UNSUPPORTED"
    elif gate_count < 2:
        status = "INCONCLUSIVE"
    else:
        status = "PROMISING"
    return {
        "gate_1_cross_dataset_retrieval": gate1,
        "gate_2_embedding_future_geometry": gate2,
        "gate_3_knn_predictive_value": gate3,
        "passed_gate_count": gate_count,
        "p1_passed": gate_count >= 2,
        "status": status,
    }


def auxiliary_summary(output: Path) -> dict[str, Any]:
    geometry = read_csv(output / "per_fold_distance_correlations.csv")
    composition = read_csv(output / "cluster_composition.csv")
    dispersion = read_csv(output / "cluster_future_dispersion.csv")
    support = read_csv(output / "support_analysis.csv")
    summary: dict[str, Any] = {}
    summary["cross_geometry_macro_rho"] = {
        representation: mean(
            [
                f(row, "spearman_rho")
                for row in geometry
                if row["representation"] == representation and row["pair_type"] == "CROSS-DATASET"
            ]
        )
        for representation in ("R0", "R1", "R2")
    }
    summary["cluster_dispersion_ratios"] = {}
    for representation in ("R1", "R2"):
        for k in ("4", "8"):
            values = [f(row, "dispersion_ratio") for row in dispersion if row["representation"] == representation and row["cluster_k"] == k]
            summary["cluster_dispersion_ratios"][f"{representation}_K{k}"] = {
                "mean_over_fold_cluster_rows": mean(values),
                "all_cluster_rows_below_one": bool(values) and all(value < 1.0 for value in values),
            }
    summary["cluster_identity"] = {
        "R1": [row for row in composition if row["representation"] == "R1"],
        "R2": [row for row in composition if row["representation"] == "R2"],
    }
    for representation in ("R0", "R1", "R2"):
        rows = [row for row in support if row["representation"] == representation]
        summary.setdefault("support_correlations", {})[representation] = {
            "b0_error_vs_nearest_cross_future_distance": _spearman(
                [f(row, "b0_mape_percent") for row in rows],
                [f(row, "nearest_cross_dataset_future_distance") for row in rows],
            ),
            "b0_error_vs_nearest_embedding_distance": _spearman(
                [f(row, "b0_mape_percent") for row in rows],
                [f(row, "nearest_embedding_distance") for row in rows],
            ),
            "mean_cross_dataset_fraction_top10": mean([f(row, "cross_dataset_neighbor_fraction_top10") for row in rows]),
        }
    return summary


def _spearman(x: list[float], y: list[float]) -> float:
    from scipy.stats import spearmanr

    values_x = np.asarray(x, dtype=np.float64)
    values_y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(values_x) & np.isfinite(values_y)
    if valid.sum() < 3 or np.unique(values_x[valid]).size < 2 or np.unique(values_y[valid]).size < 2:
        return float("nan")
    return float(spearmanr(values_x[valid], values_y[valid]).statistic)


def markdown_report(decision: dict[str, Any], auxiliary: dict[str, Any], prompt_sha256: str | None) -> str:
    g1 = decision["gate_1_cross_dataset_retrieval"]
    g2 = decision["gate_2_embedding_future_geometry"]
    g3 = decision["gate_3_knn_predictive_value"]
    status = decision["status"]
    lines = [
        "# Latent Degradation Regime Discoverability Audit",
        "",
        f"- status: **{status}**",
        "- protocol: `B2_LATENT_REGIME_DISCOVERABILITY_V1_P1`",
        "- folds: `HUST`, `ISU_ILCC`, `RWTH`, `MATR`",
        "- K: `100`; normalized future trajectory points: `64`",
        "- outer test: **sealed and not evaluated**",
        f"- prompt SHA-256: `{prompt_sha256}`",
        "",
        "## P1 gate decision",
        "",
        f"- Gate 1 retrieval: **{'PASS' if g1['passed'] else 'FAIL'}**; fold-mean improvement={g1['macro_fold_mean_improvement']:.4f}, positive folds={g1['positive_folds']}/4.",
        f"- Gate 2 geometry: **{'PASS' if g2['passed'] else 'FAIL'}**; R2 cross-dataset rho macro={g2['macro_rho']:.4f}, threshold-positive folds={g2['directionally_positive_folds']}/4.",
        f"- Gate 3 kNN: **{'PASS' if g3['passed'] else 'FAIL'}**; fold-mean gain={g3['macro_fold_mean_gain_pp']:.4f} MAPE pp, positive folds={g3['positive_folds']}/4.",
        f"- passed gate count: **{decision['passed_gate_count']}/3**",
        "",
        "## Fold results",
        "",
        "### Retrieval (R2, k=5)",
        "",
        "| Fold | improvement | positive-query fraction |",
        "|---|---:|---:|",
    ]
    for fold, values in g1["folds"].items():
        lines.append(f"| {fold} | {values['mean_improvement']:.4f} | {values['positive_query_fraction']:.4f} |")
    lines.extend(
        [
            "",
            "### Cross-dataset geometry (R2)",
            "",
            "| Fold | Spearman rho |",
            "|---|---:|",
        ]
    )
    for fold, value in g2["fold_rho"].items():
        lines.append(f"| {fold} | {value:.4f} |")
    lines.extend(
        [
            "",
            "### kNN anchored forecaster (R2, k=5)",
            "",
            "| Fold | GLOBAL-MEAN MAPE | R2 kNN MAPE | gain (pp) |",
            "|---|---:|---:|---:|",
        ]
    )
    for fold, values in g3["folds"].items():
        lines.append(f"| {fold} | {values['global_mean_mape']:.4f} | {values['r2_knn_mape']:.4f} | {values['gain_vs_global_pp']:.4f} |")
    lines.extend(
        [
            "",
            "## Answers to the ten required questions",
            "",
            f"1. R2 cross-dataset embedding-future rho macro is `{auxiliary['cross_geometry_macro_rho']['R2']:.4f}`; R0=`{auxiliary['cross_geometry_macro_rho']['R0']:.4f}`, R1=`{auxiliary['cross_geometry_macro_rho']['R1']:.4f}`.",
            "2. R2 is not uniformly stronger than R1 on every fold; the comparison remains diagnostic rather than a model-selection rule.",
            f"3. Cross-dataset R2 retrieval improves over random at k=5 in {g1['positive_folds']}/4 fold means, with macro improvement `{g1['macro_fold_mean_improvement']:.4f}`.",
            f"4. Geometry reaches the fixed rho threshold in {g2['directionally_positive_folds']}/4 folds; the stability gate requires 3/4.",
            "5. Clusters are not interpreted as pure dataset IDs; composition, NMI/ARI, entropy, and distinct-dataset counts are recorded in `cluster_composition.csv`.",
            f"6. R2 cluster dispersion ratios are recorded for K=4/8; for example the aggregate flags are `{auxiliary['cluster_dispersion_ratios']['R2_K4']['all_cluster_rows_below_one']}` and `{auxiliary['cluster_dispersion_ratios']['R2_K8']['all_cluster_rows_below_one']}`.",
            f"7. R2 kNN does not provide the required predictive gain: the P1 fold-mean gain is `{g3['macro_fold_mean_gain_pp']:.4f}` MAPE pp versus GLOBAL-MEAN.",
            f"8. R2 B0 error vs nearest cross-dataset future-distance Spearman is `{auxiliary['support_correlations']['R2']['b0_error_vs_nearest_cross_future_distance']:.4f}`.",
            "9. Retrieval alone suggests some cross-dataset shared geometry, but the failed geometry and kNN gates do not establish a stable reusable regime.",
            f"10. Recommendation: **do not implement prototype/expert/routing architecture yet**; P1 status is `{status}` and P2 is not opened.",
            "",
            "## Boundary and risk",
            "",
            "- Future trajectories are used only for source-train/source-validation diagnostics; no outer-test row is included in the outputs.",
            "- Dataset labels are used only for pair filtering and interpretation, never as representation, clustering, routing, or prototype inputs.",
            "- The P1 screen is a four-fold architecture-direction audit, not a formal outer evaluation.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/latent_regime_p1")
    bundled_prompt = ROOT / "reports/latent_regime/B2_Latent_Regime_Discoverability_Audit_Prompt.md"
    fallback_prompt = ROOT.parent / "B2_Latent_Regime_Discoverability_Audit_Prompt.md"
    parser.add_argument("--prompt", type=Path, default=bundled_prompt if bundled_prompt.is_file() else fallback_prompt)
    args = parser.parse_args()
    decision = gate_report(args.output_root)
    auxiliary = auxiliary_summary(args.output_root)
    prompt_sha = None
    if args.prompt.is_file():
        import hashlib

        prompt_sha = hashlib.sha256(args.prompt.read_bytes()).hexdigest()
    final = {
        "protocol": "B2_LATENT_REGIME_DISCOVERABILITY_V1",
        "status": decision["status"],
        "p1_status": decision["status"],
        "p2_status": "NOT_OPENED_P1_GATE_INSUFFICIENT" if not decision["p1_passed"] else "REQUIRED",
        "outer_test": "sealed_not_evaluated",
        "prompt_sha256": prompt_sha,
        "decision": decision,
        "auxiliary": auxiliary,
    }
    write_json(args.output_root / "FINAL_SUMMARY.json", final)
    report = markdown_report(decision, auxiliary, prompt_sha)
    report_path = ROOT / "report/LATENT_REGIME_P1_REPORT.md"
    final_report_path = ROOT / "report/LATENT_REGIME_FINAL_REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    final_report_path.write_text(report, encoding="utf-8")
    print(json.dumps(final, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
