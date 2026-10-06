"""Fail-closed audit for the SAED3R H1D0 parameter-match confirmation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/saed3r_h1d0_parammatch_multiseed"
LOCK = ROOT / "configs/SAED3R_H1D0_PARAMETER_MATCHED_MULTI_SEED_LOCK.json"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def baseline_root(fold: str, seed: int) -> Path:
    if seed == 2024:
        return ROOT / "results/t1_target_coordinate_matched/A1_true_anchor" / fold / f"seed{seed}"
    return ROOT / "results/t1_multiseed_within_domain/A1_true_anchor" / fold / f"seed{seed}"


def check_source(path: Path, errors: list[str], expected_protocol: str | None = None) -> dict[str, Any]:
    if not (path / "run_manifest.json").is_file() or not (path / "validation_metrics.json").is_file():
        errors.append(f"missing source artifact: {path}")
        return {}
    manifest = read_json(path / "run_manifest.json")
    if manifest.get("status") != "COMPLETE":
        errors.append(f"source status is not COMPLETE: {path}")
    if bool(manifest.get("outer_test_accessed", True)):
        errors.append(f"source touched outer test: {path}")
    if expected_protocol is not None and manifest.get("protocol") != expected_protocol:
        errors.append(f"source protocol mismatch: {path}")
    return manifest


def main() -> int:
    errors: list[str] = []
    lock_hash = sha256(LOCK)
    manifest_rows: list[dict[str, Any]] = []
    for cell in ("H0PM_D0", "H1D0"):
        for fold in FOLDS:
            for seed in SEEDS:
                if cell == "H1D0" and seed == 2024:
                    continue
                root = OUT / cell / fold / f"seed{seed}"
                manifest = check_source(root, errors, "SAED3R_H1D0_PARAMETER_MATCHED_MULTI_SEED")
                if not manifest:
                    continue
                if manifest.get("lock_sha256") != lock_hash:
                    errors.append(f"lock hash mismatch: {root}")
                if int(manifest.get("active_parameter_count", -1)) != 788770:
                    errors.append(f"active parameter mismatch: {root}")
                if bool(manifest.get("target_domain_labels_used", True)) or bool(manifest.get("eol_or_lifetime_input", True)) or bool(manifest.get("future_soh_input", True)):
                    errors.append(f"leakage contract violated: {root}")
                if not (root / "training_order_hashes.json").is_file():
                    errors.append(f"missing order receipt: {root}")
                if cell == "H0PM_D0":
                    if int(manifest.get("parameter_count", -1)) != 905638:
                        errors.append(f"H0PM total parameter mismatch: {root}")
                    if float(manifest.get("initial_output_max_abs_diff_vs_h0d0", 1.0)) != 0.0:
                        errors.append(f"H0PM zero-start mismatch: {root}")
                    contract = manifest.get("matching_contract", {})
                    if int(contract.get("capacity_adapter_extra_parameter_count", -1)) != 97986:
                        errors.append(f"H0PM adapter count receipt mismatch: {root}")
                manifest_rows.append({"cell": cell, "fold": fold, "seed": seed, "run_root": str(root.relative_to(ROOT)).replace("\\", "/"), "active_parameter_count": manifest.get("active_parameter_count"), "outer_test_accessed": manifest.get("outer_test_accessed")})

    # H1D0 seed 2024 is intentionally reused from the completed SAED3R screen.
    for fold in FOLDS:
        source = OUT / "../saed3r_attribution/H1D0" / fold / "seed2024"
        manifest = check_source(source.resolve(), errors, "SAED3R_2X2_HISTORY_DECODER_ATTRIBUTION")
        if manifest and int(manifest.get("active_parameter_count", -1)) != 788770:
            errors.append(f"reused H1D0 seed2024 active parameter mismatch: {source}")

    baseline_rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        for seed in SEEDS:
            source = baseline_root(fold, seed)
            manifest = check_source(source, errors, "T1_TARGET_COORDINATE_MATCHED_SCREENING")
            if manifest:
                baseline_rows.append({"fold": fold, "seed": seed, "source": str(source.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": manifest.get("outer_test_accessed")})

    summary_path = OUT / "summary_per_cell_fold_seed.csv"
    completion = read_json(OUT / "SAED3R_H1D0_PARAMETER_MATCHED_COMPLETION.json") if (OUT / "SAED3R_H1D0_PARAMETER_MATCHED_COMPLETION.json").is_file() else {}
    decision = read_json(OUT / "SAED3R_H1D0_PARAMETER_MATCHED_DECISION.json") if (OUT / "SAED3R_H1D0_PARAMETER_MATCHED_DECISION.json").is_file() else {}
    required_files = [summary_path, OUT / "summary_by_cell_seed.csv", OUT / "summary_across_seeds.csv", OUT / "contrasts_by_seed.csv"]
    for path in required_files:
        if not path.is_file():
            errors.append(f"missing summary artifact: {path}")
    if completion.get("status") != "COMPLETE":
        errors.append("completion receipt is not COMPLETE")
    if decision.get("status") != "COMPLETE":
        errors.append("decision receipt is not COMPLETE")
    if decision.get("active_parameter_counts") != {"H0D0": 690784, "H0PM_D0": 788770, "H1D0": 788770}:
        errors.append("decision parameter-count receipt mismatch")
    if float(decision.get("h0pm_initial_output_max_abs_diff_all_runs", 1.0)) != 0.0:
        errors.append("decision zero-start receipt mismatch")

    forbidden_suffixes = {".pt", ".pth", ".ckpt", ".npz"}
    forbidden = [str(path.relative_to(ROOT)).replace("\\", "/") for path in OUT.rglob("*") if path.is_file() and path.suffix.lower() in forbidden_suffixes]
    if forbidden:
        errors.append(f"temporary/checkpoint artifacts retained: {forbidden}")
    audit = {
        "status": "PASS" if not errors else "FAIL",
        "protocol": "SAED3R_H1D0_PARAMETER_MATCHED_MULTI_SEED_AUDIT",
        "lock_sha256": lock_hash,
        "errors": errors,
        "new_manifest_count": len(manifest_rows),
        "expected_new_manifest_count": 20,
        "baseline_source_count": len(baseline_rows),
        "expected_baseline_source_count": 12,
        "completion": completion,
        "decision": decision,
        "new_manifests": manifest_rows,
        "baseline_sources": baseline_rows,
        "forbidden_artifacts": forbidden,
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
    }
    path = OUT / "SAED3R_H1D0_PARAMETER_MATCHED_AUDIT.json"
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "errors": errors, "new_manifest_count": len(manifest_rows), "baseline_source_count": len(baseline_rows)}, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
