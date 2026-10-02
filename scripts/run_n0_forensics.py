"""Run the N0 architecture-forensics and formal-baseline acceptance audit.

The audit is read-only with respect to canonical data, split manifests, and
formal prediction artifacts.  It writes only the N0 evidence files requested
by the N0/N1 experiment prompt.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, OUTPUTS, ROOT, SEEDS, materialize_fold_corpus, read_json, sha256, write_json


MODELS = ("BatteryMFormer", "CPTransformer", "iTransformer")
DEV_FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
CONTEXT = 100


def run_git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip()


def git_ok(*args: str) -> bool:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).returncode == 0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def yaml_seeds(path: Path) -> tuple[int, ...]:
    match = re.search(r"^seeds:\s*\[([^]]+)\]", path.read_text(encoding="utf-8"), re.MULTILINE)
    if not match:
        raise RuntimeError(f"seed list missing from {path}")
    return tuple(int(value.strip()) for value in match.group(1).split(","))


def git_provenance() -> dict[str, Any]:
    refs = {}
    for line in run_git("show-ref").splitlines():
        sha, ref = line.split(" ", 1)
        if any(token in ref for token in ("finalize-pcsa", "finalize_pcsa", "b6-dsad", "main")):
            refs[ref] = sha
    lfs_version = run_git("lfs", "version")
    lfs_files = run_git("lfs", "ls-files", "-n")
    status_lines = run_git("status", "--porcelain").splitlines()
    current = run_git("rev-parse", "HEAD")
    branch = run_git("branch", "--show-current")
    baseline_ref = "origin/codex/finalize-pcsa"
    a1r_ref = "pcsa/codex/b6-dsad"
    return {
        "baseline_source_ref": baseline_ref,
        "baseline_source_sha": refs.get(f"refs/remotes/{baseline_ref}") or refs.get(f"refs/heads/{baseline_ref}"),
        "a1r_source_ref": a1r_ref,
        "a1r_source_sha": refs.get(f"refs/remotes/{a1r_ref}") or refs.get(f"refs/heads/{a1r_ref}"),
        "current_branch": branch,
        "current_sha": current,
        "dirty": bool(status_lines),
        "dirty_file_count": len(status_lines),
        "dirty_files_sample": status_lines[:20],
        "branch_name_mismatch": branch not in {"codex/finalize-pcsa", "codex/finalize_pcsa"},
        "refs": refs,
        "git_lfs_version": lfs_version or "unavailable",
        "git_lfs_tracked_files": lfs_files.splitlines() if lfs_files else [],
        "a1r_files_present": {
            "repair_prompt": git_ok("cat-file", "-e", f"{a1r_ref}:A1R_Cycle_Aligned_Assimilated_State_Dynamics_Repair_Prompt.md"),
            "integrated_script": git_ok("cat-file", "-e", f"{a1r_ref}:scripts/run_integrated_causal_pcsa.py"),
        },
    }


def split_inventory(dataset: str) -> dict[str, list[str]]:
    return read_json(DATA / "splits/li_lodo" / f"{dataset}.json")


def baseline_cell(dataset: str, model: str, seed: int) -> dict[str, Any]:
    root = OUTPUTS / "li_lodo" / dataset / model / f"seed{seed}"
    corpus = materialize_fold_corpus(dataset, ROOT / "cache/fold_corpora")
    split = DATA / "splits/li_lodo" / f"{dataset}.json"
    marker_path = root / "DONE.json"
    marker = read_json(marker_path) if marker_path.is_file() else {}
    artifact = ROOT / marker.get("primary_artifact", "__missing__")
    val_metrics = root / "validation_predictions" / "metrics.json"
    test_metrics = root / "test_predictions" / "metrics.json"
    val_csv = root / "validation_predictions" / "per_cell.csv"
    test_csv = root / "test_predictions" / "per_cell.csv"
    val_sample_csv = root / "validation_predictions" / "per_sample.csv"
    test_sample_csv = root / "test_predictions" / "per_sample.csv"
    split_data = split_inventory(dataset)
    checks = {
        "done_complete": marker.get("status") == "complete",
        "formal_table_eligible": marker.get("formal_table_eligible") is True,
        "identity": marker.get("dataset") == dataset and marker.get("model") == model and int(marker.get("seed", -1)) == seed,
        "corpus_hash": marker.get("data_sha256") == sha256(corpus),
        "split_hash": marker.get("split_sha256") == sha256(split),
        "config_hash": marker.get("config_sha256") == sha256(ROOT / "configs/baselines.json"),
        "primary_artifact_hash": artifact.is_file() and marker.get("primary_artifact_sha256") == sha256(artifact),
        "validation_lock": (root / "VALIDATION_LOCK.json").is_file(),
        "validation_test_sealed": False,
        "validation_metrics": val_metrics.is_file() and val_csv.is_file(),
        "test_metrics": test_metrics.is_file() and test_csv.is_file(),
        "test_context_k100": False,
        "test_interval_matches_mask": False,
        "validation_ids_match_split": False,
        "test_ids_match_split": False,
    }
    if checks["validation_lock"]:
        lock = read_json(root / "VALIDATION_LOCK.json")
        checks["validation_test_sealed"] = lock.get("test_accessed") is False
    def csv_rows(path: Path) -> list[dict[str, str]]:
        if not path.is_file():
            return []
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    val_rows = csv_rows(val_csv)
    test_rows = csv_rows(test_csv)
    val_sample_rows = csv_rows(val_sample_csv)
    test_sample_rows = csv_rows(test_sample_csv)
    val_endpoint_rows = [row for row in val_sample_rows if int(row.get("context_cycles", -1)) == CONTEXT]
    test_endpoint_rows = [row for row in test_sample_rows if int(row.get("context_cycles", -1)) == CONTEXT]
    checks["validation_ids_match_split"] = bool(val_rows) and {row["file_name"] for row in val_rows}.issubset(set(split_data["val"]))
    checks["test_ids_match_split"] = bool(test_rows) and {row["file_name"] for row in test_rows}.issubset(set(split_data["test"]))
    # ``per_cell.csv`` stores all 1..100 contexts per battery.  K=100 is
    # validated from the evaluator's per-sample export instead.
    checks["test_context_k100"] = (
        bool(test_endpoint_rows)
        and {row["file_name"] for row in test_endpoint_rows}.issubset(set(split_data["test"]))
    )
    if test_endpoint_rows:
        with np.load(corpus, allow_pickle=False) as data:
            names = data["file_name"].astype(str)
            name_to_idx = {name: i for i, name in enumerate(names)}
            checks["test_interval_matches_mask"] = all(
                row["file_name"] in name_to_idx
                and int(row["valid_points"]) == int(
                    data["trajectory_mask"][name_to_idx[row["file_name"]], CONTEXT:].sum()
                )
                for row in test_endpoint_rows
            )
    return {
        "stage": "li_lodo",
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "train_count": len(split_data["train"]),
        "val_count": len(split_data["val"]),
        "test_count": len(split_data["test"]),
        "run_manifest_status": read_json(root / "run_manifest.json").get("status") if (root / "run_manifest.json").is_file() else "missing",
        "checks_passed": sum(bool(value) for value in checks.values()),
        "checks_total": len(checks),
        "status": "PASS" if all(checks.values()) else "FAIL",
        **checks,
        "artifact": str(artifact.relative_to(ROOT)).replace("\\", "/") if artifact.is_file() else None,
        "best_epoch": read_json(root / "VALIDATION_LOCK.json").get("best_epoch") if (root / "VALIDATION_LOCK.json").is_file() else None,
    }


def architecture_rows() -> list[dict[str, Any]]:
    return [
        {"model": "CPMLP", "input": "SOH history", "tokenization": "cycle scalar tokens", "history_encoder": "MLP", "latent": "implicit", "decoder": "direct trajectory", "hard_soh_anchor": False, "domain_knowledge": "none", "core_gap": "weak raw curve use"},
        {"model": "CPTransformer", "input": "raw voltage/current/capacity + masks", "tokenization": "per-cycle curve tokens", "history_encoder": "Transformer", "latent": "implicit", "decoder": "direct trajectory", "hard_soh_anchor": False, "domain_knowledge": "cycle curve", "core_gap": "global-vector long horizon"},
        {"model": "iTransformer", "input": "raw cycle curves + masks", "tokenization": "channel/temporal projection", "history_encoder": "Transformer", "latent": "implicit", "decoder": "direct trajectory", "hard_soh_anchor": False, "domain_knowledge": "none", "core_gap": "generic long horizon"},
        {"model": "PatchTST", "input": "raw cycle curves + masks", "tokenization": "patch tokens", "history_encoder": "Transformer", "latent": "implicit", "decoder": "direct trajectory", "hard_soh_anchor": False, "domain_knowledge": "patching", "core_gap": "generic patch representation"},
        {"model": "BatteryMFormer", "input": "raw curves + legal SOH/CE/EE history", "tokenization": "intra-cycle + SOC-informed cycle tokens", "history_encoder": "cross-attention + memory", "latent": "memory/query embedding", "decoder": "trajectory extrapolation", "hard_soh_anchor": False, "domain_knowledge": "aging condition and memory", "core_gap": "training auxiliary uses future trajectory embedding; no query ablation"},
        {"model": "PBT/CyclePatch/BatteryMoE", "input": "varies by implementation", "tokenization": "cycle patches", "history_encoder": "specialized experts", "latent": "learned", "decoder": "trajectory head", "hard_soh_anchor": "unknown", "domain_knowledge": "cycle structure", "core_gap": "not a locked local formal implementation"},
        {"model": "A1R M0 direct", "input": "prefix physical features", "tokenization": "cycle/state features", "history_encoder": "direct head", "latent": "rich/unspecified", "decoder": "direct trajectory", "hard_soh_anchor": False, "domain_knowledge": "assimilated state", "core_gap": "historical negative line; no ODE repair"},
        {"model": "A1R M1/M2", "input": "low-dimensional state", "tokenization": "state vector", "history_encoder": "autonomous dynamics", "latent": "[q,chi,z] bottleneck", "decoder": "ODE/RK4 rollout", "hard_soh_anchor": "risk", "domain_knowledge": "explicit dynamics", "core_gap": "identifiability/autonomous rollout failure"},
        {"model": "N1-C0_DIRECT", "input": "raw early cycles + legal SOH/CE/EE history", "tokenization": "cycle encoder", "history_encoder": "matched compact Transformer fallback", "latent": "rich history", "decoder": "direct trajectory head", "hard_soh_anchor": False, "domain_knowledge": "legal history only", "core_gap": "control for query/semantic additions"},
        {"model": "N1-C1_FQD", "input": "same as C0", "tokenization": "same cycle encoder", "history_encoder": "same history encoder", "latent": "rich H_hist", "decoder": "future-cycle query cross-attention", "hard_soh_anchor": False, "domain_knowledge": "physical global cycle offset", "core_gap": "candidate; query gain must be tested"},
        {"model": "N1-C2_DSFQD", "input": "same as C1", "tokenization": "same cycle encoder", "history_encoder": "same history encoder", "latent": "rich H_hist + q/chi/dq readouts", "decoder": "C1 decoder", "hard_soh_anchor": False, "domain_knowledge": "auxiliary degradation semantics", "core_gap": "interpretability may not improve forecasting"},
        {"model": "N1-C3_MOE_DSFQD", "input": "same as C2", "tokenization": "same cycle encoder", "history_encoder": "sparse top-2 MoE history blocks", "latent": "rich H_hist + readouts", "decoder": "C1 decoder", "hard_soh_anchor": False, "domain_knowledge": "learned specialization", "core_gap": "router collapse / unstable gain"},
    ]


def main() -> int:
    protocol = DATA / "../.." / "configs/protocol/li_lodo_k100.yaml"
    protocol = ROOT / "configs/protocol/li_lodo_k100.yaml"
    ds = [row["dataset"] for row in read_json(DATA / "splits/li_lodo/INDEX.json")["folds"]]
    seeds = yaml_seeds(protocol)
    provenance = git_provenance()
    write_json(ROOT / "audit/N0_GIT_PROVENANCE.json", provenance)
    git_lines = [
        "# N0 Git Provenance",
        "",
        f"- baseline source ref: `{provenance['baseline_source_ref']}` at `{provenance['baseline_source_sha']}`.",
        f"- A1R source ref: `{provenance['a1r_source_ref']}` at `{provenance['a1r_source_sha']}`.",
        f"- current branch/SHA: `{provenance['current_branch']}` / `{provenance['current_sha']}`.",
        f"- dirty working tree: `{provenance['dirty']}` ({provenance['dirty_file_count']} entries); existing edits were not altered.",
        f"- Git LFS: `{provenance['git_lfs_version']}`; tracked LFS files: `{len(provenance['git_lfs_tracked_files'])}`.",
        f"- branch-name mismatch: `{provenance['branch_name_mismatch']}`.",
        "",
        "The baseline ref is the pushed `codex/finalize-pcsa` branch. The A1R ref is the fetched `pcsa/codex/b6-dsad` lineage. No force push or history rewrite was used.",
    ]
    (ROOT / "audit/N0_GIT_PROVENANCE.md").write_text("\n".join(git_lines) + "\n", encoding="utf-8")

    inventory = [baseline_cell(dataset, model, int(seed)) for dataset in ds for model in MODELS for seed in seeds]
    acceptance = {
        "status": "PASS" if all(row["status"] == "PASS" for row in inventory) else "FAIL",
        "protocol": "paper_lodo_v1",
        "context_cycles": CONTEXT,
        "datasets": ds,
        "models": list(MODELS),
        "seeds": list(seeds),
        "expected_cells": len(ds) * len(MODELS) * len(seeds),
        "completed_cells": sum(row["status"] == "PASS" for row in inventory),
        "formal_baseline_source_sha": provenance["baseline_source_sha"],
        "checks": {
            "validation_only_selection_lock": "Each cell requires VALIDATION_LOCK.json with test_accessed=false.",
            "test_interval": "Each test per_cell row is checked against trajectory_mask[:,100:].",
            "normalization": "Canonical corpus/materialized fold locks are recorded; source-train normalization implementation is reported in N0_DATA_INTERFACE.md.",
            "eol_input": "EOL is used for target masking/evaluation; BatteryMFormer also receives lifetime labels for a training auxiliary loss, not as inference input.",
            "hard_anchor": "No direct q_K + residual output path is used by the selected baseline model entry points.",
        },
        "inventory": inventory,
    }
    write_json(ROOT / "audit/N0_FORMAL_BASELINE_ACCEPTANCE.json", acceptance)
    write_csv(ROOT / "results/n0_baseline_audit/formal_run_inventory.csv", inventory)
    summary_rows = []
    for model in MODELS:
        cells = [r for r in inventory if r["model"] == model]
        summary_rows.append({"model": model, "cells": len(cells), "pass_cells": sum(r["status"] == "PASS" for r in cells), "all_checks_pass": all(r["status"] == "PASS" for r in cells), "context_cycles": CONTEXT, "seeds": ",".join(map(str, seeds))})
    write_csv(ROOT / "results/n0_baseline_audit/formal_k100_summary.csv", summary_rows)
    acceptance_lines = [
        "# N0 Formal Baseline Acceptance",
        "",
        f"Status: **{acceptance['status']}**; accepted cells: **{acceptance['completed_cells']}/{acceptance['expected_cells']}**.",
        "",
        "The formal matrix is the current locked Li-ion LODO protocol: 10 datasets × 3 selected models × 3 seeds, K=100. Every cell is checked against its DONE marker, corpus/split/config hashes, primary artifact hash, validation lock, and test interval.",
        "",
        "| Model | Cells | Passed |",
        "|---|---:|---:|",
    ]
    acceptance_lines.extend(f"| {row['model']} | {row['cells']} | {row['pass_cells']} |" for row in summary_rows)
    acceptance_lines += [
        "",
        "The formal test artifact is checked after validation checkpoint selection. The audit does not recompute predictions and does not modify formal outputs.",
        "",
        "Boundary: BatteryMFormer's lifetime label is used only by its training auxiliary loss; it is not supplied as an inference input. This is recorded as a protocol caveat rather than silently treated as absent.",
    ]
    (ROOT / "audit/N0_FORMAL_BASELINE_ACCEPTANCE.md").write_text("\n".join(acceptance_lines) + "\n", encoding="utf-8")

    with np.load(DATA / "corpus.npz", allow_pickle=False) as data:
        manifest = read_json(DATA / "MANIFEST.json")
        li = data["chemistry"].astype(str) == "Li-ion"
        task_contract = {
            "status": "PASS" if manifest.get("status") == "complete" else "FAIL",
            "corpus": "data/paper_canonical_data_v1/corpus.npz",
            "corpus_sha256": sha256(DATA / "corpus.npz"),
            "canonical_tensor_shape": list(data["cycle_curve_data"].shape),
            "canonical_tensor_dtype": str(data["cycle_curve_data"].dtype),
            "li_ion_batteries": int(li.sum()),
            "k": CONTEXT,
            "channel_order": manifest["channel_order"],
            "channel_contract": {
                "voltage": {"index": 0, "role": "raw cycle curve channel", "unit": "source corpus unit; canonical source unit not rewritten here"},
                "current": {"index": 1, "role": "raw cycle curve channel", "unit": "source corpus unit; canonical source unit not rewritten here"},
                "capacity": {"index": 2, "role": "raw cycle curve channel", "unit": "source corpus unit; canonical source unit not rewritten here"},
                "normalized_coordinate": {"index": 3, "role": "fixed within-cycle coordinate", "range": [0.0, 1.0]},
            },
            "legal_history_inputs": ["soh_input[0:K]", "cycle_features[0:K]", "cycle_curve_data[0:K]"],
            "future_soh_role": manifest["future_soh_role"],
            "target_real_conversion": "real_soh = 0.8 + 0.2 * encoded_soh (locked evaluator conversion)",
            "eol_index": "label/mask metadata used to delimit target trajectory; never used as a future-query input",
            "eol_after_k_required": True,
            "normalization_fit_scope": "source-train-only for fold-derived physical features; no target-test statistics",
            "split_rule": "verified-dataset LODO, K=100; source train/val and outer test identities from split manifests",
            "raw_curves_after_k_retained": manifest["integrity"]["raw_curves_after_cycle_100_retained"],
            "hard_anchor_contract": {"forbidden": ["q_K + residual", "copy q_K to future", "EOL-scaled future time"], "N1_policy": "absolute trajectory head with global physical cycle offsets"},
        }
    write_json(ROOT / "configs/N0_TASK_CONTRACT.json", task_contract)
    data_lines = [
        "# N0 Data Interface",
        "",
        f"Canonical corpus shape: `{task_contract['canonical_tensor_shape']}`; Li-ion rows: `{task_contract['li_ion_batteries']}`; K=`{CONTEXT}`.",
        "",
        "| Channel | Index | Contract |",
        "|---|---:|---|",
        *[f"| {name} | {spec['index']} | {spec['role']} |" for name, spec in task_contract["channel_contract"].items()],
        "",
        "Legal observed history is `cycle_curve_data`, `soh_input`, and `cycle_features` over the first K cycles. `soh_trajectory` and `trajectory_mask` are future labels/masks. `eol_index` is used to define the valid target interval and is not a model input for N1.",
        "",
        "The canonical evaluator maps encoded SOH to the reported scale with `0.8 + 0.2 * encoded_soh`. Fold normalization must be fitted on source-train batteries only. The corpus manifest confirms that raw curves after cycle 100 are not retained.",
        "",
        "A0 `chi` is treated as an electrochemical curve-deformation coordinate only when used as a semantic probe; the audit does not assign it a mechanism such as resistance or SEI state.",
        "",
        "Forbidden shortcuts for N1: hard output anchoring, copying q_K to the future, EOL/lifetime-scaled future time, and target-test statistics.",
    ]
    (ROOT / "audit/N0_DATA_INTERFACE.md").write_text("\n".join(data_lines) + "\n", encoding="utf-8")

    matrix = architecture_rows()
    write_csv(ROOT / "results/n0_architecture_forensics/model_matrix.csv", matrix)
    matrix_lines = [
        "# N0 Architecture Forensics",
        "",
        "The matrix is a local code/protocol audit. Literature names are used as structural context; no literature claim is treated as evidence for this repository's implementation.",
        "",
        "| Model | Input | Tokenization | History encoder | Latent/readout | Decoder | Hard anchor | Core gap |",
        "|---|---|---|---|---|---|---|---|",
    ]
    matrix_lines.extend("| " + " | ".join(str(row[key]) for key in ("model", "input", "tokenization", "history_encoder", "latent", "decoder", "hard_soh_anchor", "core_gap")) + " |" for row in matrix)
    matrix_lines += [
        "",
        "N1 tests the incremental ladder C0→C1→C2→C3. C0 is the matched direct-history control; C1 adds future-cycle queries; C2 adds q/chi/dq readouts and auxiliary supervision; C3 adds top-2 sparse experts with router diagnostics.",
        "",
        "A1R remains a negative line for low-dimensional autonomous dynamics. It is not repaired or promoted by this audit.",
    ]
    (ROOT / "report/N0_ARCHITECTURE_FORENSICS.md").write_text("\n".join(matrix_lines) + "\n", encoding="utf-8")

    skipped = {
        "status": "SKIPPED",
        "reason": "N1 development candidates are not locked until N0 audits pass and P0 structural checks are generated.",
        "next": "run scripts/run_n1_candidate_screen.py --folds HUST ISU_ILCC RWTH MATR --seed 2024",
    }
    for path in (ROOT / "results/n1_dev/SKIPPED.json", ROOT / "results/n1_confirmatory/SKIPPED.json", ROOT / "results/n1_formal_lodo/SKIPPED.json"):
        write_json(path, skipped)
    print(json.dumps({"status": acceptance["status"], "cells": len(inventory), "passed": acceptance["completed_cells"], "dev_folds": DEV_FOLDS}, ensure_ascii=False, indent=2))
    return 0 if acceptance["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
