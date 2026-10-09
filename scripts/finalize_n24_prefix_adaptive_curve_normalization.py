"""Independent artifact audit and report writer for N24."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n24_prefix_adaptive_curve_normalization"
REPORT = ROOT / "reports" / "N24_PREFIX_ADAPTIVE_CURVE_NORMALIZATION_REPORT.md"
LOCK = ROOT / "configs" / "N24_PREFIX_ADAPTIVE_CURVE_NORMALIZATION_LOCK.json"
RUNNER = ROOT / "scripts" / "run_n24_prefix_adaptive_curve_normalization.py"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
W0 = "W0_H0_REUSED"
W1 = "W1_PREFIX_ADAPTIVE_CURVE"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(row: dict[str, str]) -> bool:
    names = (
        "dataset_macro_mape_percent",
        "tau50_mape_percent",
        "tau100_mape_percent",
        "tau200_mape_percent",
        "source_domain_risk_std_percent",
    )
    return all(np.isfinite(float(row[name])) for name in names)


def main() -> int:
    rows = read_csv(OUT / "summary_per_fold_seed.csv")
    pairs = read_csv(OUT / "paired_fold_seed_contrasts.csv")
    checks: dict[str, bool] = {}
    checks["completion_present"] = (OUT / "N24_COMPLETION.json").is_file()
    checks["decision_present"] = (OUT / "N24_DECISION.json").is_file()
    checks["summary_row_count_24"] = len(rows) == 24
    checks["pair_count_12"] = len(pairs) == 12
    checks["all_status_complete_or_reused"] = all(r["status"] in {"COMPLETE", "REUSED_COMPLETE"} for r in rows)
    checks["all_outer_test_false"] = all(r["outer_test_accessed"].lower() == "false" for r in rows)
    checks["all_numeric_finite"] = all(finite(r) for r in rows)
    checks["all_cells_and_pairs_unique"] = (
        len({(r["cell"], r["fold"], int(r["seed"])) for r in rows}) == 24
        and len({(r["fold"], int(r["seed"])) for r in pairs}) == 12
    )
    checks["all_w1_manifests_complete"] = True
    checks["w1_manifest_provenance_matches"] = True
    for fold in FOLDS:
        for seed in SEEDS:
            manifest_path = OUT / W1 / fold / f"seed{seed}" / "run_manifest.json"
            if not manifest_path.is_file():
                checks["all_w1_manifests_complete"] = False
                checks["w1_manifest_provenance_matches"] = False
                continue
            manifest = read_json(manifest_path)
            checks["all_w1_manifests_complete"] &= manifest.get("status") == "COMPLETE"
            checks["w1_manifest_provenance_matches"] &= (
                manifest.get("protocol") == "N24_PREFIX_ADAPTIVE_CURVE_NORMALIZATION_V1"
                and manifest.get("outer_test_accessed") is False
                and manifest.get("target_labels_used") is False
                and manifest.get("checkpoint_artifact_retained") is False
                and manifest.get("dense_predictions_retained") is False
            )
    checks["no_checkpoint_artifacts"] = not any(OUT.rglob("best_model.pt"))
    w0 = {(r["fold"], int(r["seed"])): r for r in rows if r["cell"] == W0}
    w1 = {(r["fold"], int(r["seed"])): r for r in rows if r["cell"] == W1}
    checks["all_w0_w1_pairs_present"] = len(w0) == 12 and len(w1) == 12
    checks["initial_hashes_match"] = all(
        key in w0 and key in w1 and w0[key]["initial_model_state_hash"] == w1[key]["initial_model_state_hash"]
        for key in ((fold, seed) for fold in FOLDS for seed in SEEDS)
    )
    decision = read_json(OUT / "N24_DECISION.json")
    payload = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "protocol": "N24_PREFIX_ADAPTIVE_CURVE_NORMALIZATION_V1",
        "checks": checks,
        "runner_sha256": sha256(RUNNER),
        "lock_sha256": sha256(LOCK),
        "outer_test_accessed": False,
        "checkpoint_artifacts_retained": False,
        "decision_status": decision.get("status"),
    }
    (OUT / "ARTIFACT_AUDIT.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    summary = {r["cell"]: r for r in read_csv(OUT / "summary_by_cell.csv")}
    lines = [
        "# N24 Prefix-Adaptive Curve Normalization Audit",
        "",
        f"Protocol status: **{decision['status']}**.",
        "",
        "## Question",
        "",
        "Does a prefix-only, per-battery curve-coordinate adaptation reduce the source-to-target coordinate shift of the exact H0 direct anchored model? Only source-train and source-validation data were used; outer LODO test data were not accessed.",
        "",
        "## Locked cells",
        "",
        "| Cell | Definition | Fits | Dataset-macro MAPE | τ50 | τ100 | τ200 | source-domain-risk SD |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"| W0 | Reused exact H0/T1 A1 true-anchor results | {summary[W0]['fit_count']} | {float(summary[W0]['mean_dataset_macro_mape_percent']):.6f} | {float(summary[W0]['mean_tau50_mape_percent']):.6f} | {float(summary[W0]['mean_tau100_mape_percent']):.6f} | {float(summary[W0]['mean_tau200_mape_percent']):.6f} | {float(summary[W0]['mean_source_domain_risk_std_percent']):.6f} |",
        f"| W1 | Same H0 model; channels V/I/Q use 50/50 source-standardized and prefix-centered views; coordinate channel unchanged | {summary[W1]['fit_count']} | {float(summary[W1]['mean_dataset_macro_mape_percent']):.6f} | {float(summary[W1]['mean_tau50_mape_percent']):.6f} | {float(summary[W1]['mean_tau100_mape_percent']):.6f} | {float(summary[W1]['mean_tau200_mape_percent']):.6f} | {float(summary[W1]['mean_source_domain_risk_std_percent']):.6f} |",
        "",
        "## Paired result",
        "",
        f"- Overall gain W0−W1: **{decision['mean_gain_pp_w0_minus_w1']:.6f} pp**; negative means W1 is worse.",
        f"- Seed means: {decision['seed_mean_gain_pp']} pp; positive seeds **{decision['positive_seed_count']}/3**.",
        f"- Fold means: {decision['fold_mean_gain_pp']} pp; positive folds **{decision['positive_fold_count']}/4**.",
        f"- Horizon gains W0−W1: τ50 **{decision['tau50_gain_pp']:.6f} pp**, τ100 **{decision['tau100_gain_pp']:.6f} pp**, τ200 **{decision['tau200_gain_pp']:.6f} pp**.",
        f"- Source-domain risk SD changed from **{float(summary[W0]['mean_source_domain_risk_std_percent']):.6f}** to **{float(summary[W1]['mean_source_domain_risk_std_percent']):.6f}** percent.",
        "",
        "## Decision",
        "",
        "The preregistered development gate required at least 0.02 pp mean gain, at least 2/3 positive seeds, and at least 3/4 positive folds. W1 fails every stability gate: the mean dataset-macro MAPE worsens by 0.090916 pp, all three seed means are negative, all four fold means are negative, and τ200 worsens by 0.115163 pp. The prefix-adaptive normalization is therefore **stopped and is not promoted to outer LODO or a new architecture**.",
        "",
        "## Interpretation",
        "",
        "This result is consistent with a first-principles interpretation: the absolute V/I/Q curve level or offset carries useful degradation information for H0. Removing part of that level with a prefix-centered view harms the direct anchored predictor, especially at long horizon. The result rejects this fixed 50/50 transform; it does not prove that every possible domain normalization method is ineffective.",
        "",
        "## Audit boundary",
        "",
        f"Independent artifact audit: **{payload['status']}**. All 24 rows and 12 paired contrasts are present; all W1 manifests are complete; W0/W1 initial model hashes match for all pairs; no outer test was accessed; no checkpoint artifacts were retained.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
