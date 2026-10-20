"""Prepare source-only C identities and freeze a bounded baseline experiment.

No RAW/inner/outer arrays, optimizer, or model forward are accessed here.
Private source scaler values are used locally for initialization hashes only.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_autonomous_capacity_baselines as run
from src.models.autonomous_capacity_baselines.model import real_parameter_count, trainable_parameter_count

REPORT = ROOT / "report/autonomous_research_20261020"
MANIFEST = run.PUBLIC / "SOURCE_INPUT_MANIFEST.json"
HCLD_ROOT = ROOT.parent / "_hcld_observation_dynamics_worktree"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def prepare():
    upstream = read(HCLD_ROOT / "report/hcld_v1/DATA_CONTRACT.PUBLIC.json")
    if upstream["status"] != "PASS" or not upstream["prefix_causality_verified"]:
        raise RuntimeError("PROVIDED_PRODUCT_PREFIX_TRANSFORM_NOT_VERIFIED")
    source_root = run.DEFAULT_DATA_ROOT
    bindings = {
        "execution_lock": HCLD_ROOT / "configs/HCLD_EXECUTION_LOCK.json",
        "private_original_data_contract": HCLD_ROOT / "report/hcld_v1/DATA_CONTRACT.json",
        "public_data_contract": HCLD_ROOT / "report/hcld_v1/DATA_CONTRACT.PUBLIC.json",
        "prefix_acceptance": HCLD_ROOT / "report/hcld_v1/P0_PREFIX_CHECKS.json",
        "point_provenance": source_root / "PROVENANCE_MANIFEST.json",
        "source_transform": HCLD_ROOT / "scripts/hcld_data.py",
        "source_preparation": HCLD_ROOT / "scripts/prepare_hcld.py",
    }
    if run.sha(bindings["point_provenance"]) != upstream["private_point_provenance_manifest_sha256"]:
        raise RuntimeError("POINT_PROVENANCE_CHANGED")
    if run.sha(bindings["prefix_acceptance"]) != upstream["prefix_checks_sha256"]:
        raise RuntimeError("PROVIDED_PRODUCT_PREFIX_ACCEPTANCE_CHANGED")
    registered = {t["task"]: t for t in upstream["tasks"]}
    tasks = []
    for name in run.TASKS:
        path = source_root / name / "manifest.json"
        if run.sha(path) != registered[name]["manifest_sha256"]:
            raise RuntimeError("UPSTREAM_TASK_MANIFEST_CHANGED")
        entry = read(path)
        if entry["status"] != "PASS" or not entry["source_only_scaler"]:
            raise RuntimeError("UPSTREAM_TASK_NOT_SOURCE_SCALER_PASS")
        task = {"name": name, "cohort_identity_sha256": entry["cohort_identity_sha256"],
                "manifest": {"path": f"{name}/manifest.json", "sha256": run.sha(path)},
                "scaler": {"path": f"{name}/scaler.json", "sha256": registered[name]["scaler_sha256"]}}
        for role in ("train", "val"):
            task[role] = {"path": f"{name}/{role}.npz", "sha256": entry["files"][role]["sha256"],
                          "count": int(entry["files"][role]["count"])}
        if run.sha(source_root / task["scaler"]["path"]) != task["scaler"]["sha256"]:
            raise RuntimeError("UPSTREAM_SCALER_CHANGED")
        tasks.append(task)
    provisional = {"tasks": tasks}
    evidence = []
    for entry in tasks:
        train, val = run.load_task(provisional, entry["name"])
        run.load_soh_std(provisional, entry["name"])
        evidence.append({"task": entry["name"], "train_count": len(train["S"]), "val_count": len(val["S"]),
                         "source_hashes_pass": True, "same_battery_history99_anchor_pass": True,
                         "train_val_id_disjoint": True, "finite_supported_targets_pass": True,
                         "decoded_array_names": list(run.ALLOWED_ARRAYS), "RAW_decoded": False,
                         "train_future_supported_points": int(train["mask"][:, 100:].sum()),
                         "val_future_supported_points": int(val["mask"][:, 100:].sum())})
        del train, val
    payload = {"status": "PASS_SOURCE_ONLY_C_V1_INPUT_IDENTITIES", "source_root_alias": "HCLD_C_V1",
               "tasks": tasks, "source_contract_binding_sha256": {k: run.sha(p) for k, p in bindings.items()},
               "upstream_rules_sha256": upstream["rules_sha256"],
               "verification_scope": "provided-product prefix-first C transform; no instrument/RPT certification",
               "inner_arrays_opened": 0, "outer_arrays_opened": 0, "RAW_arrays_decoded": 0,
               "optimizer_updates": 0, "model_forward_calls": 0, "checks": evidence,
               "historical_development_exposure_retained": True,
               "prepared_script_sha256": run.sha(Path(__file__))}
    if MANIFEST.exists() and read(MANIFEST) != payload:
        raise RuntimeError("EXISTING_SOURCE_MANIFEST_DIFFERS_DO_NOT_OVERWRITE")
    run.jwrite(MANIFEST, payload)
    run.jwrite(REPORT / "SOURCE_ACCEPTANCE.json", {
        "acceptance_pass": True, "manifest_path": MANIFEST.relative_to(ROOT).as_posix(),
        "manifest_sha256": run.sha(MANIFEST), "source_tasks_checked": 4,
        "train_val_content_files_checked": 8, "private_source_scalers_checked": 4,
        "model_forward_calls": 0, "optimizer_updates": 0, "checks": evidence,
        "upstream_instrument_lineage_certified": False, "legacy_L_labels_used": False})
    print(json.dumps({"prepared": True, "source_tasks": 4, "inner": 0, "outer": 0, "optimizer_updates": 0}))


def freeze():
    if run.LOCK.exists():
        raise RuntimeError("CAPACITY_BASELINE_LOCK_ALREADY_EXISTS")
    if git("branch", "--show-current") != "codex/autonomous-research-20261020" or git("status", "--porcelain"):
        raise RuntimeError("COMMIT_REVIEWED_CLEAN_DEDICATED_BRANCH_BEFORE_FREEZE")
    manifest = read(MANIFEST)
    if manifest["status"] != "PASS_SOURCE_ONLY_C_V1_INPUT_IDENTITIES":
        raise RuntimeError("SOURCE_IDENTITIES_NOT_PASS")
    if manifest["prepared_script_sha256"] != run.sha(Path(__file__)):
        raise RuntimeError("PREPARATION_SOURCE_CHANGED")
    acceptance = {}
    for name in ("MODEL", "SOURCE", "RUNNER"):
        path = REPORT / f"{name}_ACCEPTANCE.json"
        if not read(path).get("acceptance_pass", False):
            raise RuntimeError(f"{name}_ACCEPTANCE_NOT_PASS")
        acceptance[name.lower()] = {"path": path.relative_to(ROOT).as_posix(), "sha256": run.sha(path)}
    source_report = read(REPORT / "SOURCE_ACCEPTANCE.json")
    if source_report["manifest_sha256"] != run.sha(MANIFEST):
        raise RuntimeError("SOURCE_ACCEPTANCE_BINDING_CHANGED")
    files = [Path(__file__), ROOT / "scripts/run_autonomous_capacity_baselines.py",
             ROOT / "scripts/orchestrate_autonomous_capacity_baselines.py",
             ROOT / "scripts/finalize_autonomous_capacity_baselines.py",
             ROOT / "src/models/autonomous_capacity_baselines/__init__.py",
             ROOT / "src/models/autonomous_capacity_baselines/model.py",
             ROOT / "tests/test_autonomous_capacity_baseline_models.py",
             ROOT / "tests/test_autonomous_capacity_baseline_runner.py",
             REPORT / "BASELINE_PROTOCOL.md", REPORT / "RESEARCH_CHARTER.md", REPORT / "REVIEW_RESOLUTIONS.md"]
    if any(not p.is_file() for p in files):
        raise RuntimeError("MISSING_REVIEWED_SOURCE_FILE")
    initial, parameter_counts = {}, {}
    for task in manifest["tasks"]:
        name = task["name"]
        std = run.load_soh_std({"tasks": manifest["tasks"]}, name)
        initial[name] = {}
        for arm in run.ARMS:
            initial[name][arm] = {}
            for seed in run.SEEDS:
                model = run.build_model(arm, seed, std)
                initial[name][arm][str(seed)] = run.state_sha(model)
                parameter_counts[arm] = {"tensor_elements": trainable_parameter_count(model),
                                         "real_components": real_parameter_count(model)}
                del model
    lock = {"status": run.LOCK_STATUS, "scope": run.SCOPE, "date": "2026-10-20",
            "reviewed_implementation_commit": git("rev-parse", "HEAD"),
            "authorization": "User 2026-10-20 autonomous research mandate; bounded source baseline qualification only",
            "source_root_alias": "HCLD_C_V1", "arms": list(run.ARMS), "seeds": list(run.SEEDS),
            "tasks": manifest["tasks"], "units": run.formal_units(), "ridge_units": run.ridge_units(),
            "ridge_alphas": list(run.RIDGE_ALPHAS), "functional_arms": list(run.FUNCTIONAL_ARMS),
            "query_positions": run.query_positions().tolist(), "training_contract": run.TRAINING_CONTRACT,
            "source_code_sha256": {p.relative_to(ROOT).as_posix(): run.sha(p) for p in files},
            "source_input_manifest": {"path": MANIFEST.relative_to(ROOT).as_posix(), "sha256": run.sha(MANIFEST)},
            "source_contract_binding_sha256": manifest["source_contract_binding_sha256"],
            "model_initialization": initial, "parameter_counts": parameter_counts, "acceptance": acceptance,
            "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
            "formal_budget": {"neural_fits": 32, "closed_form_ridge_fits": 20, "functional_prediction_units": 8},
            "selected_ridge_tie_rule": "strict source_val equal_domain_MAE; ascending alpha; exact tie keeps smaller alpha",
            "scientific_scope": "C-only supplied-record capacity; no cross-contract attribution to old L",
            "inner_evaluations_allowed": 0, "outer_evaluations_allowed": 0,
            "no_automatic_candidate_or_more_training": True,
            "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}}
    run.jwrite(run.LOCK, lock)
    _, digest = run.verify_lock()
    print(json.dumps({"frozen": True, "lock_sha256": digest, "neural_fits": 32, "ridge_fits": 20,
                      "functional_evaluations": 8, "training_started": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "freeze"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    (prepare if args.command == "prepare" else freeze)()
