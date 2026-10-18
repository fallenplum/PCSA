"""Freeze the user-authorized retrospective L attribution after acceptance."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import run_n36_mechanism_attribution as run
import diagnose_n36_mechanism_correspondence as diagnosis


def git(*args):
    return subprocess.run(["git", *args], cwd=run.ROOT, check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout.strip()


def freeze() -> None:
    if run.LOCK.exists():
        raise RuntimeError("EXECUTION_LOCK_ALREADY_EXISTS_DO_NOT_RESELECT_OR_OVERWRITE")
    if git("branch", "--show-current") != "research/n36-mechanism-attribution":
        raise RuntimeError("WRONG_DEDICATED_BRANCH")
    if git("status", "--porcelain"):
        raise RuntimeError("COMMIT_REVIEWED_IMPLEMENTATION_BEFORE_LOCK")
    report = run.ROOT / "report/n36_mechanism_attribution"
    model_path, cache_path = report / "MODEL_ACCEPTANCE.json", report / "CACHE_MATCH.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    if not model["acceptance_pass"] or not cache["acceptance_pass"]:
        raise RuntimeError("ACCEPTANCE_NOT_PASS")
    initial = {arm: {} for arm in run.ARMS}
    for item in model["initialization"]:
        initial[item["arm"]][str(item["seed"])] = {
            "full_initial_hash": item["initial_state_sha256"],
            "base_initial_hash": item["original_base_sha256"],
            "shared_history_head_initial_hash": item["common_history_head_sha256"],
            "total_params": item["parameters_total"],
        }
    units = [{"unit_id": f"{run.taskname(task)}__{arm}__seed{seed}",
              "arm": arm, "seed": seed, "task": task}
             for seed in run.SEEDS for task in run.TASKS for arm in run.ARMS]
    code = set()
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name).resolve()
            if path.suffix == ".py" and path.is_relative_to(run.ROOT):
                code.add(path)
    for pattern in ("scripts/*n36*mechanism*.py", "scripts/verify_n36_retrospective_cache.py",
                    "tests/test_n36_mechanism*.py", "tests/test_n36_correspondence_protocol.py",
                    "configs/N1_CANDIDATE_CONFIG.json", "configs/N6*.json", "configs/N13*.json",
                    "configs/N14*.json", "configs/N32*.json", "configs/N35*.json", "configs/N36_LOCK.json"):
        code.update(run.ROOT.glob(pattern))
    code.add(report / "RETROSPECTIVE_PROTOCOL.md")
    if not (run.ROOT / "scripts/finalize_n36_mechanism_attribution.py").exists():
        raise RuntimeError("FINALIZER_MUST_EXIST_BEFORE_FREEZE")
    contract = {
        "status": "FROZEN_READY_RETROSPECTIVE", "scope": "RETROSPECTIVE_EXISTING_L_ONLY",
        "date": "2026-10-18", "original_code_baseline": "4693f62003df1e5febeaa036e16e584580de3ae0",
        "reviewed_implementation_commit": git("rev-parse", "HEAD"),
        "user_scope_revision": "Retrospective attribution on unchanged existing L; keep Tongji and all 32 units. Strict prefix-available confirmation is separate and not run here.",
        "unresolved_upstream_prefix_causality": True,
        "shared_preprocessing_risks_assumed_to_cancel": False,
        "arms": list(run.ARMS), "seeds": list(run.SEEDS), "tasks": list(run.TASKS), "units": units,
        "training_contract": run.TRAINING_CONTRACT, "debug_optimizer_updates": 0,
        "debug_budget": {arm: {"maximum_tasks": 1, "maximum_updates": 50, "consumed_updates": 0} for arm in run.ARMS},
        "model_initialization": initial,
        "model_structure_sha256": {item["arm"]: item["structure_sha256"] for item in model["initialization"]},
        "source_code_sha256": {run.rel(p): run.sha(p) for p in sorted(code) if p.is_file()},
        "acceptance": {
            "model": {"path": run.rel(model_path), "sha256": run.sha(model_path)},
            "cache": {"path": run.rel(cache_path), "sha256": run.sha(cache_path)},
            "runner": {"path": run.rel(report / "RUNNER_ACCEPTANCE.json"), "sha256": run.sha(report / "RUNNER_ACCEPTANCE.json")}},
        "frozen_data_contracts": [{"task": item["task"], "audit": item["audit"]} for item in cache["tasks"]],
        "metric_contract": {
            "primary": "full_trajectory_per_battery_MAPE_then_equal_domain_and_equal_seed",
            "real_SOH": "0.8 + 0.2 * encoded", "future_record_indices": "100:5000 with original target mask",
            "tau": [50, 100, 200, 400], "tau_index": "99+tau; record offsets",
            "paired_comparisons": [["R1", "R0"], ["R3", "R1"], ["R3", "R2"], ["R2", "R1"]],
            "gain_sign": "control_error - candidate_error", "confidence_intervals": "not reported",
            "independent_recomputation_mape_tolerance_pp": 1e-4},
        "mismatch_protocol": {"path": run.rel(diagnosis.PROTOCOL), "sha256": run.sha(diagnosis.PROTOCOL),
                              "salt": diagnosis.SALT, "features": ["observed_anchor_real_SOH", "valid_prefix_OLS_record_slope", "valid_prefix_count"],
                              "source_train_scale_floor": [1e-6, 1e-8, 1.], "nearest_compatible_other_battery": True,
                              "requires_donor_support_superset": True, "no_compatible_donor": "not_diagnosable"},
        "evaluation_order": "all_32_source_selections_and_publication_before_any_inner_assessment",
        "no_automatic_failed_fit_retry": True, "outer_evaluations_allowed": 0,
        "second_stage_experiments_allowed": 0,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
    }
    run.jwrite(run.LOCK, contract)
    _, digest = run.verify_lock()
    print(json.dumps({"lock": run.rel(run.LOCK), "sha256": digest, "units": 32,
                      "training_started": False, "scope": contract["scope"]}))


if __name__ == "__main__":
    freeze()
