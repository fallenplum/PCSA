"""Read-only N46 evidence verification; never trains or evaluates target predictions.

python scripts/verify_n46_delivery.py [--require-complete] [--skip-state-content]
The optional skip flag still hashes checkpoint files, but cannot claim state-content verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import finalize_n46 as f


def require(condition, message):
    if not condition:
        raise ValueError(message)


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_check(root, run, check_content=True):
    manifest, done, summary = run["manifest"], run["done"], run["summary"]
    hashes = [manifest.get("selected_state_sha"), done.get("selected_state_sha"), summary.get("selected_state_sha")]
    require(all(hashes) and len(set(hashes)) == 1, f"Selected state identities disagree: {run['path']}")
    file_hashes = [manifest.get("selected_checkpoint_file_sha256"),
                   done.get("selected_checkpoint_file_sha256"),
                   summary.get("selected_checkpoint_file_sha256")]
    require(all(file_hashes) and len(set(file_hashes)) == 1,
            f"Selected checkpoint file identities disagree: {run['path']}")
    path = Path(done.get("checkpoint_path", manifest.get("checkpoint_path", ""))).resolve()
    require(path.is_relative_to(root), f"Checkpoint outside workspace: {path}")
    require(path.is_file(), f"Missing selected checkpoint: {path}")
    require(f.sha(path) == file_hashes[0], f"Selected checkpoint file changed: {path}")
    result = {"variant": run["variant"], "task": run["task"], "file_sha256_match": True,
              "state_content_checked": check_content}
    budget_path = Path(manifest.get('budget40_checkpoint_path', '')).resolve()
    require(budget_path.is_relative_to(root) and budget_path.is_file(),
            f'Missing/outside budget40 checkpoint: {budget_path}')
    require(f.sha(budget_path) == manifest.get('budget40_checkpoint_file_sha256'),
            f'Budget40 checkpoint file changed: {budget_path}')
    result['budget40_file_sha256_match'] = True
    if check_content:
        import torch
        # This is the local runner's own checkpoint, bound to its registered SHA.
        state = torch.load(path, map_location="cpu", weights_only=False)
        require(state.get("lock_sha256") == manifest["lock_sha256"], f"Checkpoint lock mismatch: {path}")
        require(state.get("initial_state_sha") == manifest.get("initial_state_sha"),
                f"Checkpoint initial state mismatch: {path}")
        require(state_hash(state["model"]) == hashes[0], f"Actual model tensor hash mismatch: {path}")
        require(int(state["epoch"]) == int(summary["best_epoch"]), f"Checkpoint not selected epoch: {path}")
        require(int(state["best_epoch"]) == int(summary["best_epoch"]), f"Best epoch metadata mismatch: {path}")
        result["selected_epoch"] = int(state["epoch"])
        del state
        budget = torch.load(budget_path, map_location='cpu', weights_only=False)
        history40 = f.read_csv(run['path'] / 'training_history.csv')[:40]
        selected40 = min(history40, key=lambda r: float(r['source_val_mape_percent']))
        require(budget.get('lock_sha256') == manifest['lock_sha256'], f'Budget40 lock mismatch: {budget_path}')
        require(int(budget['epoch']) == int(selected40['epoch']), f'Budget40 not validation minimum: {budget_path}')
        require(abs(float(selected40['source_val_mape_percent']) - float(summary['budget40_source_val_best'])) < 1e-6,
                f'Budget40 validation score mismatch: {budget_path}')
        result['budget40_selected_epoch'] = int(budget['epoch'])
        del budget
    return result


def verify_run_contract(run, lock):
    manifest, summary = run["manifest"], run["summary"]
    # Current code is checked against the active E02 lock. Immutable old evidence
    # is checked against its own registered source snapshot, never today's files.
    lock = run['effective_lock']
    contract = lock["source_contracts"][run["task"]]
    require(manifest.get("inner_used_for_training") is False, f"Inner training declaration absent: {run['path']}")
    require(manifest.get("inner_used_for_selection") is False, f"Inner selection declaration absent: {run['path']}")
    require(manifest.get("outer_evaluation_permitted") is False, f"Outer guard missing: {run['path']}")
    require(manifest.get("source_code_sha256") == lock["source_sha256"],
            f"Run has different code dependency hashes: {run['path']}")
    require(manifest.get("corpus_sha256") == contract["corpus_sha256"],
            f"Run uses different corpus: {run['path']}")
    for name in ("train_id_sha256", "val_id_sha256", "inner_id_sha256", "counts"):
        require(manifest["split_audit"].get(name) == contract["split_audit"].get(name),
                f"Split identity changed ({name}): {run['path']}")
    require(manifest["split_audit"].get("outer_target_accessed") is False,
            f"Outer data access declaration: {run['path']}")
    expected_stats = contract["source_train_statistics"]
    actual_stats = manifest.get("source_stats", {})
    require(set(actual_stats) == set(expected_stats), f"Statistics keys differ: {run['path']}")
    require(all(np.array_equal(np.asarray(actual_stats[k], np.float32),
                               np.asarray(expected_stats[k], np.float32)) for k in expected_stats),
            f"Source normalization statistics differ: {run['path']}")
    history = f.read_csv(run["path"] / "training_history.csv")
    orders = f.read_csv(run["path"] / "train_order_hashes.csv")
    epochs = [int(r["epoch"]) for r in history]
    require(epochs == list(range(1, len(history) + 1)), f"History epoch gaps/duplicates: {run['path']}")
    require([int(r["epoch"]) for r in orders] == epochs, f"Training order epoch mismatch: {run['path']}")
    require(len(history) == int(summary["epochs_completed"]), f"History/completed epoch mismatch: {run['path']}")
    require(40 <= len(history) <= 300, f"Training budget outside fixed limits: {run['path']}")
    selected = min(history, key=lambda r: float(r["source_val_mape_percent"]))
    require(int(selected["epoch"]) == int(summary["best_epoch"]), f"Selection not source-validation best: {run['path']}")
    require(abs(float(selected["source_val_mape_percent"]) - float(summary["source_val_mape_percent"])) < 1e-6,
            f"Selected validation score mismatch: {run['path']}")
    audit = f.read_json(run["path"] / "PARAMETER_AUDIT.json")
    require(int(audit["total"]) == int(summary["total_parameters"]), f"Total parameter count mismatch: {run['path']}")
    require(int(audit["active"]) == int(summary["active_parameters"]), f"Active parameter count mismatch: {run['path']}")
    require(0 <= int(audit["received_gradient_parameters"]) <= int(audit["total"]),
            f"Received-gradient parameter count invalid: {run['path']}")
    return history, orders


def common_paths_check(records, histories, orders, design):
    rows = []
    common_arms = ["B1_AUX_SADT", "C_POOL", "C_RESP", "P_IID", "P_ISO", "P_SHUFFLE", "P_FULL"]
    for task in design["screen"]["tasks"]:
        name = f.taskname(task)
        initialized = [(v, records[(v, name)]["manifest"].get("base_initial_state_sha"))
                       for v in design["variants"] if (v, name) in records]
        require(all(h for _, h in initialized), f"Missing initial base hash: {name}")
        require(len({h for _, h in initialized}) <= 1, f"Core base initialization differs: {name}")
        present = [v for v in common_arms if (v, name) in records]
        if present:
            common_epochs = min(len(histories[(v, name)]) for v in present)
            for epoch in range(common_epochs):
                values = {histories[(v, name)][epoch]["base_state_sha"] for v in present}
                require(len(values) == 1, f"Auxiliary arms base diverged at {name} epoch {epoch + 1}")
            rows.append({"task": name, "auxiliary_arms_compared": len(present),
                         "common_base_epochs": common_epochs, "common_base_state_hashes_match": True})
        # All neural arms use the same dedicated loader permutation, including strong references.
        present = [key for key in orders if key[1] == name]
        if present:
            common_epochs = min(len(orders[key]) for key in present)
            for epoch in range(common_epochs):
                values = {orders[key][epoch]["source_order_sha256"] for key in present}
                require(len(values) == 1, f"Training sample order differs: {name} epoch {epoch + 1}")
    return rows


def verify_ridge(root, design, lock_sha):
    checked = []
    for task in design["screen"]["tasks"]:
        path = root / "results/n46/S/RIDGE" / f.taskname(task) / f"seed{design['screen']['seed']}"
        if not (path / "DONE.json").exists():
            continue
        manifest, done = f.read_json(path / "run_manifest.json"), f.read_json(path / "DONE.json")
        require(manifest.get("status") == done.get("status") == "COMPLETE", f"Ridge not complete: {path}")
        require(manifest.get("lock_sha256") == done.get("lock_sha256") == lock_sha, f"Ridge lock mismatch: {path}")
        require(manifest.get("inner_used_for_selection") is False, f"Ridge inner selection guard: {path}")
        f.check_artifact_hashes(path, done)
        configs = f.read_csv(path / "config_validation.csv")
        require([float(r["alpha"]) for r in configs] == [.1, 1., 10., 100.],
                f"Ridge fixed alpha grid changed: {path}")
        selected = min(configs, key=lambda r: float(r["source_val_mape_percent"]))
        require(float(manifest["selected_alpha"]) == float(selected["alpha"]),
                f"Ridge selected alpha not source-validation minimum: {path}")
        checked.append({"task": f.taskname(task), "selected_alpha": float(selected["alpha"])})
    return checked


def verify_outer_closed(root, design):
    allowed_variants = set(design["variants"]) | set(f.FE_VARIANTS) | {"SOH_MLP", "RIDGE"}
    allowed_tasks = {f.taskname(t) for t in design["screen"]["tasks"]}
    for path in (root / "results/n46").rglob("run_manifest.json"):
        data = f.read_json(path)
        if data.get("smoke_only") is True or str(data.get("stage", "")).upper() in ("P0", "SMOKE"):
            continue
        require(data.get("stage") == "S", f"Unapproved N46 phase exists: {path}")
        task = data.get("task")
        name = f.taskname(task) if isinstance(task, dict) else task
        require(name in allowed_tasks and data.get("variant") in allowed_variants,
                f"Run outside fixed screen exists: {path}")
        require(int(data.get("seed", -1)) == int(design["screen"]["seed"]),
                f"Unapproved confirmation seed exists: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=f.ROOT)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--skip-state-content", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    report = root / f.REPORT_PATH
    try:
        lock = f.verify_lock(root)
        design = f.read_json(root / f.DESIGN_PATH)
        lock_sha = f.sha(f.active_lock_path(root))
        require(lock.get("design_sha256") == f.sha(root / f.DESIGN_PATH), "Design identity differs from execution lock")
        package = lock.get("package", {})
        for entry in package.get("files", []):
            path = root / "experiment_packages/n46_v0_1" / entry["path"]
            require(f.sha(path) == entry["sha256"], f"Original supplied package changed: {path}")
        verify_outer_closed(root, design)
        records, missing = f.collect_runs(root, design, lock)
        histories, orders, states = {}, {}, []
        for key, run in records.items():
            history, order = verify_run_contract(run, lock)
            histories[key], orders[key] = history, order
            states.append(checkpoint_check(root, run, not args.skip_state_content))
        common = common_paths_check(records, histories, orders, design)
        ridge = verify_ridge(root, design, lock_sha)
        summary = f.read_json(report / "SCREEN_SUMMARY.json")
        completed = sum(v in design["variants"] for v, _ in records)
        require(summary["core_completed"] == completed, "Summary core count differs from actual completed runs")
        require(summary["lock_sha256"] == lock_sha, "Summary lock SHA mismatch")
        if completed != design["screen"]["core_fit_count"]:
            require(summary["decision"] == "PARTIAL", "Incomplete core matrix issued a research verdict")
        if args.require_complete:
            require(not missing, f"Incomplete neural evidence matrix: {missing}")
            require(len(ridge) == len(design["screen"]["tasks"]), "Ridge tasks incomplete")
            require(summary["decision"] != "PARTIAL", "Final report is PARTIAL")
        require(summary.get("confirmation_automatically_authorized") is False, "Confirmation unexpectedly auto-authorized")
        require(summary.get("outer_evaluation_authorized") is False, "Outer evaluation unexpectedly authorized")
        manifest = f.read_json(report / "DELIVERY_MANIFEST.json")
        require(manifest.get("lock_sha256") == lock_sha, "Delivery manifest lock mismatch")
        for relative, expected in manifest["artifact_sha256"].items():
            path = f.safe_path(root, relative)
            require(path.is_file() and f.sha(path) == expected, f"Delivery artifact hash mismatch: {path}")
        # Recalculate seven gate comparisons from paired original battery records.
        # No predictions, model evaluation, training or dataset loading is performed.
        recomputed, tables, _, _ = f.build_screen(root)
        require(recomputed["decision"] == summary["decision"], "Recomputed gate decision differs")
        require(recomputed["gate_comparisons"] == summary["gate_comparisons"], "Gate thresholds/data changed")
        for name in ("SCREEN_PER_DOMAIN.csv", "SCREEN_AGGREGATE.csv", "SCREEN_PAIRED_BOOTSTRAP.csv",
                     "SCREEN_HORIZON_SEGMENTS.csv", "SCREEN_FE_CONFIG_SELECTION.csv"):
            actual = f.read_csv(report / name)
            expected = tables[name]
            require(len(actual) == len(expected), f"Summary table row count differs: {name}")
            for a, e in zip(actual, expected):
                for k, value in e.items():
                    if value is None:
                        require(a.get(k, "") == "", f"Missing value rendered as number: {name}: {k}")
                    elif isinstance(value, bool):
                        require(a[k] == str(value), f"Boolean mismatch: {name}: {k}")
                    elif isinstance(value, (float, int)):
                        require(abs(float(a[k]) - value) <= 1e-10 * max(1., abs(value)),
                                f"Recomputed number differs: {name}: {k}")
                    else:
                        require(a[k] == str(value), f"Recomputed value differs: {name}: {k}")
        saved_tables = {name: f.read_csv(report / name) for name in tables}
        expected_markdown = f.render_report(summary, saved_tables)
        require((report / "N46_RESEARCH_REPORT.md").read_text(encoding="utf-8") == expected_markdown,
                "Markdown does not follow saved machine-readable evidence")
        result = {"status": "PASS", "scope": "Artifact integrity, checkpoint identity, paired training paths and numeric/gate reproducibility only",
                  "phase": "S", "research_decision": summary["decision"], "core_complete": completed,
                  "neural_runs_checked": len(records), "ridge_tasks_checked": len(ridge),
                  "checkpoint_checks": states, "common_base_paths": common,
                  "artifact_count": len(manifest["artifact_sha256"]), "outer_evaluation_run": False,
                  "selected_state_content_checked": not args.skip_state_content,
                  'active_lock_path': f.active_lock_path(root).relative_to(root).as_posix(),
                  'accepted_prior_locks': sorted(lock.get('accepted_prior_locks', {})),
                  'prior_core_fits_reused_not_new': sum(r['reused_prior_lock'] for r in records.values()),
                  "require_complete": args.require_complete, "lock_sha256": lock_sha,
                  "tests_or_training_run": False}
        f.write_json(report / "DELIVERY_VERIFICATION.json", result)
        print(json.dumps({k: v for k, v in result.items() if k not in ("checkpoint_checks", "common_base_paths")},
                         ensure_ascii=False))
        return 0
    except Exception as exc:
        result = {"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc),
                  "tests_or_training_run": False}
        f.write_json(report / "DELIVERY_VERIFICATION.json", result)
        print(json.dumps(result, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

