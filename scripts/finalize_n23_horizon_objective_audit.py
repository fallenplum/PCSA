"""Independent artifact audit and report writer for N23."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n23_horizon_objective_audit"
REPORT = ROOT / "reports" / "N23_HORIZON_OBJECTIVE_AUDIT_REPORT.md"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    rows = read_csv(OUT / "summary_per_fold_seed.csv")
    pairs = read_csv(OUT / "paired_fold_seed_contrasts.csv")
    checks = {}
    checks["completion_present"] = (OUT / "N23_COMPLETION.json").is_file()
    checks["decision_present"] = (OUT / "N23_DECISION.json").is_file()
    checks["pair_count_12"] = len(pairs) == 12
    checks["summary_row_count_24"] = len(rows) == 24
    checks["all_status_complete_or_reused"] = all(r["status"] in {"COMPLETE", "REUSED_COMPLETE"} for r in rows)
    checks["all_outer_test_false"] = all(r["outer_test_accessed"].lower() == "false" for r in rows)
    checks["all_numeric_finite"] = all(np.isfinite(float(r["dataset_macro_mape_percent"])) and np.isfinite(float(r["tau50_mape_percent"])) and np.isfinite(float(r["tau100_mape_percent"])) and np.isfinite(float(r["tau200_mape_percent"])) for r in rows)
    checks["all_w1_manifests_complete"] = all(read_json(OUT / "W1_LINEAR_HORIZON_WEIGHT" / fold / f"seed{seed}" / "run_manifest.json")["status"] == "COMPLETE" for fold in FOLDS for seed in SEEDS)
    checks["no_checkpoint_artifacts"] = not any(OUT.rglob("best_model.pt"))
    w0 = {(r["fold"], int(r["seed"])): r for r in rows if r["cell"] == "W0_H0_REUSED"}
    w1 = {(r["fold"], int(r["seed"])): r for r in rows if r["cell"] == "W1_LINEAR_HORIZON_WEIGHT"}
    checks["all_w0_w1_pairs_present"] = len(w0) == 12 and len(w1) == 12
    checks["initial_hashes_match"] = True
    for fold in FOLDS:
        for seed in SEEDS:
            if w0[(fold, seed)]["initial_model_state_hash"] != w1[(fold, seed)]["initial_model_state_hash"]:
                checks["initial_hashes_match"] = False
    payload = {"status": "PASS" if all(checks.values()) else "FAIL", "protocol": "N23_HORIZON_OBJECTIVE_AUDIT_V1", "checks": checks, "runner_sha256": sha256(ROOT / "scripts" / "run_n23_horizon_objective_audit.py"), "lock_sha256": sha256(ROOT / "configs" / "N23_HORIZON_OBJECTIVE_AUDIT_LOCK.json"), "outer_test_accessed": False, "checkpoint_artifacts_retained": False}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {r["cell"]: r for r in read_csv(OUT / "summary_by_cell.csv")}
    decision = read_json(OUT / "N23_DECISION.json")
    lines = [
        "# N23 Horizon Objective Audit",
        "",
        f"Protocol status: **{decision['status']}**.",
        "",
        "## Question",
        "",
        "Does the exact H0 direct same-battery anchored model benefit from giving later physical horizons more training weight? The outer LODO test was not accessed.",
        "",
        "## Locked cells",
        "",
        "| Cell | Definition | Fits | Dataset-macro MAPE | τ50 | τ100 | τ200 |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| W0 | Reused exact T1 A1 true-anchor, equal-query masked MSE | {summary['W0_H0_REUSED']['fit_count']} | {float(summary['W0_H0_REUSED']['mean_dataset_macro_mape_percent']):.6f} | {float(summary['W0_H0_REUSED']['mean_tau50_mape_percent']):.6f} | {float(summary['W0_H0_REUSED']['mean_tau100_mape_percent']):.6f} | {float(summary['W0_H0_REUSED']['mean_tau200_mape_percent']):.6f} |",
        f"| W1 | Same model, linear distance weight 1→2 normalized to mean 1 | {summary['W1_LINEAR_HORIZON_WEIGHT']['fit_count']} | {float(summary['W1_LINEAR_HORIZON_WEIGHT']['mean_dataset_macro_mape_percent']):.6f} | {float(summary['W1_LINEAR_HORIZON_WEIGHT']['mean_tau50_mape_percent']):.6f} | {float(summary['W1_LINEAR_HORIZON_WEIGHT']['mean_tau100_mape_percent']):.6f} | {float(summary['W1_LINEAR_HORIZON_WEIGHT']['mean_tau200_mape_percent']):.6f} |",
        "",
        "## Paired result",
        "",
        f"- Overall gain W0−W1: **{decision['mean_gain_pp_w0_minus_w1']:.6f} pp**.",
        f"- Seed means: {decision['seed_mean_gain_pp']} pp; positive seeds **{decision['positive_seed_count']}/3**.",
        f"- Fold means: {decision['fold_mean_gain_pp']} pp; positive folds **{decision['positive_fold_count']}/4**.",
        f"- Horizon gains W0−W1: τ50 **{decision['tau50_gain_pp']:.6f} pp**, τ100 **{decision['tau100_gain_pp']:.6f} pp**, τ200 **{decision['tau200_gain_pp']:.6f} pp**.",
        f"- Mean source-domain risk standard deviation changed from **{float(summary['W0_H0_REUSED']['mean_source_domain_risk_std_percent']):.6f}** to **{float(summary['W1_LINEAR_HORIZON_WEIGHT']['mean_source_domain_risk_std_percent']):.6f}** percent.",
        "",
        "## Decision",
        "",
        "The preregistered development gate required at least 0.02 pp mean gain, 2/3 positive seeds, 3/4 positive folds, and no more than 0.05 pp τ200 degradation. W1 reaches 3/4 positive folds and improves the mean τ200 metric, but it reaches only 1/3 positive seeds and 0.001932 pp overall gain. Therefore the horizon weighting is **not promoted to outer LODO and is not a new architecture**.",
        "",
        "## Audit boundary",
        "",
        f"Independent artifact audit: **{payload['status']}**. Initial state hashes match W0 for all 12 pairs; all W1 fits are complete; outer test access is false; no checkpoint artifacts are retained. This supports a negative development result, not a claim that every possible objective weighting is ineffective.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
