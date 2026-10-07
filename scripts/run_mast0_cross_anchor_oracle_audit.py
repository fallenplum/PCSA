"""Run the no-training MAST-0 cross-anchor oracle and basis feasibility audit."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
import run_saed0 as saed0
import run_saed3r_attribution as parent


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mast0_cross_anchor_oracle"
LOCK = ROOT / "configs" / "MAST0_CROSS_ANCHOR_ORACLE_LOCK.json"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
CUTOFFS = (25, 50, 75, 100)
TARGETS = (200, 300, 500, 1000, 2000)
PAIRS = ((25, 50), (25, 75), (25, 100), (50, 75), (50, 100), (75, 100))
BASIS_HORIZONS = (25, 50, 100, 200, 400, 800)
K_CONTEXT = 100
PROTOCOL = "MAST0_CROSS_ANCHOR_ORACLE_AUDIT"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def real_soh(encoded: float | np.ndarray) -> float | np.ndarray:
    return 0.8 + 0.2 * encoded


def finite_value(x: float) -> float | None:
    return float(x) if math.isfinite(float(x)) else None


def collect_identity_rows() -> tuple[list[dict], list[dict], dict[str, int]]:
    rows: list[dict] = []
    coverage: list[dict] = []
    source_counts: dict[str, int] = {}
    for fold in FOLDS:
        _, data, _, train_idx, _, _, _ = saed0.fold_setup(fold)
        train_idx = np.asarray(train_idx, dtype=np.int64)
        source_counts[fold] = int(train_idx.size)
        values = data["soh_trajectory"]
        masks = data["trajectory_mask"]
        observed = data["cycle_attn_mask"]
        domains = data["canonical_dataset_id"]
        battery_ids = data["battery_id"]
        for ka, kb in PAIRS:
            for target in TARGETS:
                n_valid = 0
                max_abs = 0.0
                sum_abs = 0.0
                domain_counts: dict[str, int] = defaultdict(int)
                for i in train_idx:
                    if target >= values.shape[1] or not bool(masks[i, target]):
                        continue
                    if ka >= values.shape[1] or kb >= values.shape[1] or not (ka < kb < target):
                        continue
                    ka_idx, kb_idx = ka - 1, kb - 1
                    if ka_idx < 0 or kb_idx < 0 or not bool(observed[i, ka_idx]) or not bool(observed[i, kb_idx]):
                        continue
                    y_ka, y_kb, y_t = real_soh(values[i, ka_idx]), real_soh(values[i, kb_idx]), real_soh(values[i, target])
                    delta_a = float(y_t - y_ka)
                    delta_b = float(y_t - y_kb)
                    observed_mid = float(y_kb - y_ka)
                    residual = float(delta_a - observed_mid - delta_b)
                    abs_residual = abs(residual)
                    n_valid += 1
                    max_abs = max(max_abs, abs_residual)
                    sum_abs += abs_residual
                    domain = str(domains[i])
                    domain_counts[domain] += 1
                    rows.append({
                        "fold": fold,
                        "battery_id": str(battery_ids[i]),
                        "domain": domain,
                        "K_a": ka,
                        "K_b": kb,
                        "target_cycle": target,
                        "SOH_Ka": float(y_ka),
                        "SOH_Kb": float(y_kb),
                        "SOH_target": float(y_t),
                        "delta_Ka_target": delta_a,
                        "delta_Kb_target": delta_b,
                        "observed_Ka_to_Kb": observed_mid,
                        "identity_residual": residual,
                        "identity_abs_residual": abs_residual,
                        "outer_test_accessed": False,
                    })
                coverage.append({
                    "fold": fold,
                    "K_a": ka,
                    "K_b": kb,
                    "target_cycle": target,
                    "source_train_count": int(train_idx.size),
                    "valid_battery_count": n_valid,
                    "domain_count": len(domain_counts),
                    "domains": ";".join(sorted(domain_counts)),
                    "mean_abs_identity_residual": finite_value(sum_abs / n_valid) if n_valid else None,
                    "max_abs_identity_residual": finite_value(max_abs) if n_valid else None,
                    "outer_test_accessed": False,
                })
    return rows, coverage, source_counts


def collect_basis_rows() -> list[dict]:
    rows: list[dict] = []
    for fold in FOLDS:
        _, data, _, train_idx, _, _, _ = saed0.fold_setup(fold)
        train_idx = np.asarray(train_idx, dtype=np.int64)
        values = data["soh_trajectory"]
        masks = data["trajectory_mask"]
        for cutoff in CUTOFFS:
            matrix: list[list[float]] = []
            for i in train_idx:
                anchor_idx = cutoff - 1
                if anchor_idx < 0 or anchor_idx >= values.shape[1] or not bool(data["cycle_attn_mask"][i, anchor_idx]):
                    continue
                anchor = real_soh(values[i, anchor_idx])
                curve: list[float] = []
                valid = True
                for horizon in BASIS_HORIZONS:
                    target = cutoff + horizon
                    target_valid = target < K_CONTEXT and bool(data["cycle_attn_mask"][i, target]) or target >= K_CONTEXT and target < values.shape[1] and bool(masks[i, target])
                    if target >= values.shape[1] or not target_valid:
                        valid = False
                        break
                    curve.append(float(real_soh(values[i, target]) - anchor))
                if valid:
                    matrix.append(curve)
            if len(matrix) >= 2:
                x = np.asarray(matrix, dtype=np.float64)
                x = x - x.mean(axis=0, keepdims=True)
                singular = np.linalg.svd(x, full_matrices=False, compute_uv=False)
                energy = singular ** 2
                total = float(energy.sum())
                explained = {}
                for rank in (1, 2, 4):
                    explained[f"rank{rank}_explained_variance"] = float(energy[: min(rank, len(energy))].sum() / total) if total > 1e-15 else 1.0
            else:
                explained = {f"rank{rank}_explained_variance": None for rank in (1, 2, 4)}
            rows.append({
                "fold": fold,
                "cutoff": cutoff,
                "n_complete_transition_curves": len(matrix),
                "basis_horizons": ";".join(map(str, BASIS_HORIZONS)),
                **explained,
                "outer_test_accessed": False,
            })
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    identity_rows, coverage_rows, source_counts = collect_identity_rows()
    basis_rows = collect_basis_rows()
    write_csv(OUT / "identity_rows.csv", identity_rows)
    write_csv(OUT / "identity_coverage.csv", coverage_rows)
    write_csv(OUT / "basis_rank_summary.csv", basis_rows)

    max_abs = max((float(r["identity_abs_residual"]) for r in identity_rows), default=float("nan"))
    mean_abs = float(np.mean([float(r["identity_abs_residual"]) for r in identity_rows])) if identity_rows else float("nan")
    coverage_pass = all(int(r["valid_battery_count"]) > 0 for r in coverage_rows)
    identity_pass = bool(identity_rows) and math.isfinite(max_abs) and max_abs <= 1e-6
    provenance = {
        "protocol": PROTOCOL,
        "status": "COMPLETE",
        "lock_sha256": parent.file_sha256(LOCK),
        "folds": list(FOLDS),
        "cutoffs": list(CUTOFFS),
        "target_cycles": list(TARGETS),
        "cutoff_pairs": [list(p) for p in PAIRS],
        "basis_horizons": list(BASIS_HORIZONS),
        "source_train_only": True,
        "source_train_counts": source_counts,
        "decoded_real_soh": True,
        "oracle_labels_used": True,
        "target_domain_labels_used": False,
        "outer_test_accessed": False,
        "training_performed": False,
    }
    decision = {
        "protocol": PROTOCOL,
        "status": "MAST0_ORACLE_PASS" if identity_pass and coverage_pass else "MAST0_ORACLE_FAIL",
        "identity_gate": {
            "pass": identity_pass,
            "max_abs_residual": finite_value(max_abs),
            "mean_abs_residual": finite_value(mean_abs),
            "threshold": 1e-6,
            "n_identity_rows": len(identity_rows),
        },
        "coverage_gate": {"pass": coverage_pass, "n_coverage_cells": len(coverage_rows)},
        "basis_diagnostic": {
            "purpose": "descriptive feasibility only; no pre-registered pass threshold",
            "rows": len(basis_rows),
        },
        "claim_boundary": "The exact oracle identity is feasible in the observed source-train trajectories; this does not establish that a learned predictor will satisfy it or improve LODO MAPE.",
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
        "training_performed": False,
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, ensure_ascii=False))
    return 0 if decision["status"] == "MAST0_ORACLE_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
