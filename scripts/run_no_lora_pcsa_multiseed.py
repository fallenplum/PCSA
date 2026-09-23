"""Resume the matched No-LoRA PCSA seeds and cross-chemistry zero-shot cells."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, cell_dir, sha256


DATASETS = (
    "CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL",
    "Stanford_2", "Tongji", "UL_PUR",
)
SEEDS = (42, 2024, 3407)
TARGETS = ("Na-ion", "Zn-ion")
MODEL = "Moirai-NoLoRA-PCSA"
RESULTS = ROOT / "results/no_lora_pcsa_multiseed"
MANIFEST_PATH = RESULTS / "experiment_manifest.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def cpu_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "-1",
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
        "NUMEXPR_NUM_THREADS": str(threads),
        "OMP_WAIT_POLICY": "PASSIVE",
        "WANDB_MODE": "disabled",
        "PYTHONUNBUFFERED": "1",
        "NO_LORA_CPU_THREADS": str(threads),
    })
    return env


def gpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "0",
        "WANDB_MODE": "disabled",
        "PYTHONUNBUFFERED": "1",
    })
    return env


def process_exists(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        # Fail safe: if the process monitor is unavailable, keep the No-LoRA
        # heads queued rather than assume the baseline released the GPU.
        return True


def active_baseline_cell_process(active: list[Any]) -> bool:
    if not active:
        return False
    stage, dataset, model, seed = active[0]
    expected = f"outputs\\{stage}\\{dataset}\\{model}\\seed{seed}".lower()
    try:
        import psutil
        for process in psutil.process_iter(["name", "cmdline"]):
            if (process.info.get("name") or "").lower() != "python.exe":
                continue
            command = " ".join(process.info.get("cmdline") or []).lower()
            if expected in command:
                return True
    except Exception:
        # Do not start a duplicate baseline cell if process inspection is unavailable.
        return True
    return False


def launch_baseline_resume() -> int:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = ROOT / "logs" / f"selected_baselines_auto_resume_{timestamp}.stdout.log"
    error_path = ROOT / "logs" / f"selected_baselines_auto_resume_{timestamp}.stderr.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "scripts/run_selected_baselines_local.py",
        "--resume", "--stage", "all", "--gpus", "0",
    ]
    env = gpu_env()
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with log_path.open("a", encoding="utf-8") as stdout, error_path.open("a", encoding="utf-8") as stderr:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr,
            creationflags=flags,
        )
    print(f"RESTARTED_BASELINE_SCHEDULER pid={process.pid} log={log_path}", flush=True)
    return process.pid


def stage_paths(stage: str, dataset: str) -> tuple[Path, Path]:
    if stage == "li_lodo":
        return (
            ROOT / "cache/fold_corpora" / f"{dataset}.npz",
            DATA / "splits/li_lodo" / f"{dataset}.json",
        )
    return (
        ROOT / "cache/crosschem_corpora" / f"{dataset}.npz",
        DATA / "splits/crosschem" / f"{dataset}.json",
    )


def primary_artifact(root: Path, model: str) -> Path:
    if model == "Final":
        return root / "residual/test_per_cell.csv"
    return root / "test_predictions/test_per_cell.csv"


def check_test_cell(root: Path, *, stage: str, dataset: str, model: str, seed: int) -> dict[str, Any]:
    done_path = root / "DONE.json"
    artifact = primary_artifact(root, model)
    lock_path = root / "VALIDATION_LOCK.json"
    open_path = root / "TEST_OPENED.json"
    head_summary = root / "head/summary.json"
    for required in (done_path, artifact, lock_path, open_path, head_summary):
        if not required.is_file():
            raise RuntimeError(f"Required formal artifact missing: {required}")
    done = json_read(done_path)
    lock = json_read(lock_path)
    opened = json_read(open_path)
    head = json_read(head_summary)
    corpus, split = stage_paths(stage, dataset)
    failures = []
    if done.get("status") != "complete": failures.append("DONE status")
    if done.get("formal_table_eligible") is not True: failures.append("formal table eligibility")
    if done.get("dataset") != dataset or done.get("model") != model or done.get("seed") != seed:
        failures.append("cell identity")
    if done.get("data_sha256") != sha256(corpus): failures.append("corpus hash")
    if done.get("split_sha256") != sha256(split): failures.append("split hash")
    if done.get("primary_artifact_sha256") != sha256(artifact): failures.append("test artifact hash")
    if lock.get("test_accessed") is not False: failures.append("validation lock")
    if opened.get("selection_frozen") is not True: failures.append("test-open record")
    if head.get("test_status") != "sealed_not_evaluated": failures.append("selection-stage test seal")
    if failures:
        raise RuntimeError(f"Formal cell audit failed for {root}: {failures}")
    return {
        "status": "PASS",
        "root": str(root.relative_to(ROOT)).replace("\\", "/"),
        "done_sha256": sha256(done_path),
        "artifact_sha256": sha256(artifact),
        "corpus_sha256": sha256(corpus),
        "split_sha256": sha256(split),
    }


def command_from_train_log(path: Path) -> list[str]:
    if not path.is_file():
        raise RuntimeError(f"Training command log missing: {path}")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("COMMAND "):
            try:
                value = json.loads(line[len("COMMAND "):])
            except json.JSONDecodeError:
                continue
            if isinstance(value, list) and value:
                return [str(item) for item in value]
    raise RuntimeError(f"No recorded training command in {path}")


def normalize_head_command(command: list[str]) -> list[str]:
    result = list(command)
    index = 0
    while index < len(result):
        if result[index] in {"--feature-path", "--output-root"}:
            result[index + 1] = f"<path:{result[index]}>"
            index += 2
        else:
            index += 1
    return result


def compare_full_head(full_root: Path, no_lora_root: Path) -> dict[str, Any]:
    full_command = command_from_train_log(full_root / "train.log")
    no_lora_command = command_from_train_log(no_lora_root / "train.log")
    matched = normalize_head_command(full_command) == normalize_head_command(no_lora_command)
    if not matched:
        raise RuntimeError(
            f"Full and No-LoRA PCSA training commands differ beyond feature/output paths: "
            f"{full_root} vs {no_lora_root}"
        )
    return {
        "status": "PASS",
        "same_training_command_except_feature_and_output_paths": True,
        "full_log": str((full_root / "train.log").relative_to(ROOT)).replace("\\", "/"),
        "no_lora_log": str((no_lora_root / "train.log").relative_to(ROOT)).replace("\\", "/"),
    }


def preflight_full(stage: str, dataset: str, seed: int) -> dict[str, Any]:
    root = cell_dir(dataset, "Full", seed, stage)
    audit = check_test_cell(root, stage=stage, dataset=dataset, model="Full", seed=seed)
    head = json_read(root / "head/summary.json")
    if head.get("selection_metric") != "family_macro_mape_percent":
        raise RuntimeError(f"Full selection metric mismatch: {root}")
    return audit


def archive_invalid_seed42_crosschem() -> list[dict[str, Any]]:
    archived = []
    stamp = "20260923"
    for target in TARGETS:
        model_root = ROOT / "outputs/crosschem" / target / MODEL
        source = model_root / "seed42"
        if not source.exists():
            continue
        shared_manifest = ROOT / "outputs/crosschem" / target / "_shared/seed42/features/moirai_features.manifest.json"
        old_manifest = json_read(shared_manifest) if shared_manifest.is_file() else {}
        lora = old_manifest.get("battery_lora") or {}
        destination = model_root / "_invalid_archive" / f"seed42_lora_feature_cache_{stamp}"
        if destination.exists():
            raise RuntimeError(f"Refusing to overwrite existing invalid-result archive: {destination}")
        resolved_source = source.resolve()
        resolved_parent = model_root.resolve()
        if not resolved_source.is_relative_to(resolved_parent):
            raise RuntimeError(f"Archive source escaped its model output directory: {source}")
        if not old_manifest or old_manifest.get("battery_lora") is None:
            raise RuntimeError(f"Expected LoRA-backed cache evidence was not found; refusing to archive {source}")
        old_log = source / "train.log"
        if not old_log.is_file() or "_shared" not in old_log.read_text(encoding="utf-8", errors="replace"):
            raise RuntimeError(f"Expected shared-feature provenance was not found; refusing to archive {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        record = {
            "status": "INVALID_INPUT_ARCHIVED",
            "target": target,
            "original_output": str(source.relative_to(ROOT)).replace("\\", "/"),
            "archive_path": str(destination.relative_to(ROOT)).replace("\\", "/"),
            "reason": "The old No-LoRA-labelled cell used the shared Full/LoRA feature cache.",
            "feature_manifest": str(shared_manifest.relative_to(ROOT)).replace("\\", "/"),
            "feature_manifest_sha256": sha256(shared_manifest) if shared_manifest.is_file() else None,
            "feature_lora_checkpoint": lora.get("checkpoint"),
            "feature_lora_checkpoint_sha256": lora.get("checkpoint_sha256"),
            "archived_at": utc_now(),
        }
        atomic_json_write(destination / "INVALID_INPUT_AUDIT.json", record)
        archived.append(record)
    return archived


def task_list() -> list[dict[str, str | int]]:
    tasks: list[dict[str, str | int]] = []
    for seed in (2024, 3407):
        for dataset in DATASETS:
            tasks.append({"stage": "li_lodo", "dataset": dataset, "seed": seed})
    for target in TARGETS:
        for seed in SEEDS:
            tasks.append({"stage": "crosschem", "dataset": target, "seed": seed})
    return tasks


def task_key(task: dict[str, str | int]) -> str:
    return f"{task['stage']}/{task['dataset']}/{MODEL}/seed{task['seed']}"


def execute_task(task: dict[str, str | int], threads: int, log_root: Path) -> dict[str, Any]:
    stage, dataset, seed = str(task["stage"]), str(task["dataset"]), int(task["seed"])
    corpus, split = stage_paths(stage, dataset)
    root = cell_dir(dataset, MODEL, seed, stage)
    if not corpus.is_file() or not split.is_file():
        raise RuntimeError(f"Locked corpus or split missing for {task_key(task)}")
    preflight_full(stage, dataset, seed)
    command = [
        sys.executable, "scripts/run_paper_cell.py", "--stage", stage,
        "--dataset", dataset, "--model", MODEL, "--seed", str(seed),
        "--corpus", str(corpus), "--split-manifest", str(split),
    ]
    log = log_root / f"{stage}_{dataset}_seed{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\nCOMMAND " + json.dumps(command) + "\n")
        handle.flush()
        result = subprocess.run(
            command, cwd=ROOT, env=gpu_env(),
            stdout=handle, stderr=subprocess.STDOUT, check=False,
        )
    if result.returncode:
        raise RuntimeError(f"{task_key(task)} failed with exit code {result.returncode}; log={log}")
    audit = check_test_cell(root, stage=stage, dataset=dataset, model=MODEL, seed=seed)
    audit["paired_full_head_command"] = compare_full_head(
        cell_dir(dataset, "Full", seed, stage), root
    )
    feature_path = ROOT / "artifacts/no_lora/seed42" / dataset / "features/moirai_features.npz"
    feature_info = json_read(feature_path.with_suffix(".manifest.json"))
    if feature_info.get("battery_lora") is not None:
        raise RuntimeError(f"Paired cell feature manifest unexpectedly includes LoRA: {feature_path}")
    audit["feature_manifest_sha256"] = sha256(feature_path.with_suffix(".manifest.json"))
    audit["feature_sha256"] = feature_info.get("output_sha256")
    audit["feature_checkpoint_hash_recorded"] = bool(feature_info.get("backbone_checkpoint_audit"))
    audit["feature_checkpoint_sha256"] = (feature_info.get("backbone_checkpoint_audit") or {}).get("aggregate_sha256")
    audit["log"] = str(log.relative_to(ROOT)).replace("\\", "/")
    return audit


def prepare_no_lora_features() -> list[dict[str, Any]]:
    # Existing Li features are seed-invariant and already audited. Extract the
    # only missing corpora, Na-ion and Zn-ion, on CPU while the baseline owns GPU 0.
    from run_paper_cell import ensure_no_lora_feature

    prepared: list[dict[str, Any]] = []
    for dataset in DATASETS:
        corpus, _ = stage_paths("li_lodo", dataset)
        feature, audit = ensure_no_lora_feature(dataset, corpus)
        prepared.append({"dataset": dataset, "status": "verified_existing", **audit})
    for target in TARGETS:
        corpus, _ = stage_paths("crosschem", target)
        feature, audit = ensure_no_lora_feature(target, corpus)
        prepared.append({"dataset": target, "status": "extracted_or_verified_cpu", **audit})
    return prepared


def wait_for_baseline(manifest: dict[str, Any]) -> None:
    status_path = ROOT / "results/SELECTED_BASELINES_LOCAL_STATUS.json"
    last_report = None
    manifest["status"] = "WAITING_FOR_BASELINE_GPU"
    manifest["baseline_wait_started_at"] = utc_now()
    atomic_json_write(MANIFEST_PATH, manifest)
    while True:
        if not status_path.is_file():
            raise RuntimeError(f"Baseline status file missing while waiting: {status_path}")
        status = json_read(status_path)
        signature = (
            status.get("status"), status.get("completed"), status.get("total"),
            status.get("pending"), tuple(tuple(row) for row in status.get("active", [])),
        )
        if signature != last_report:
            print(
                f"WAIT_BASELINE status={status.get('status')} "
                f"completed={status.get('completed')}/{status.get('total')} "
                f"pending={status.get('pending')} active={status.get('active')}",
                flush=True,
            )
            last_report = signature
        if (
            status.get("status") == "COMPLETE"
            and status.get("completed") == status.get("total")
            and status.get("pending") == 0
            and not status.get("active")
            and status.get("error") is None
        ):
            pid = status.get("orchestrator_pid")
            if not pid or not process_exists(int(pid)):
                manifest["baseline_completion"] = {
                    "status": status.get("status"),
                    "completed": status.get("completed"),
                    "total": status.get("total"),
                    "updated_at": status.get("updated_at"),
                }
                manifest["status"] = "RUNNING"
                manifest["baseline_wait_finished_at"] = utc_now()
                atomic_json_write(MANIFEST_PATH, manifest)
                return
        if status.get("error"):
            manifest["status"] = "BLOCKED_BASELINE_FAILURE"
            manifest["baseline_error"] = status["error"]
            atomic_json_write(MANIFEST_PATH, manifest)
            raise RuntimeError(f"Baseline reported failure; No-LoRA heads remain queued: {status['error']}")
        pid = status.get("orchestrator_pid")
        if pid and not process_exists(int(pid)):
            if active_baseline_cell_process(status.get("active", [])):
                time.sleep(120)
                continue
            # Allow the just-finished per-cell wrapper to flush DONE.json and
            # let the status file settle before restarting the scheduler.
            time.sleep(30)
            if active_baseline_cell_process(status.get("active", [])):
                continue
            restart_count = int(manifest.get("baseline_scheduler_restarts", 0))
            if restart_count >= 3:
                manifest["status"] = "BLOCKED_BASELINE_ORCHESTRATOR_RESTART_LIMIT"
                manifest["baseline_status_snapshot"] = status
                atomic_json_write(MANIFEST_PATH, manifest)
                raise RuntimeError("Baseline scheduler exited repeatedly; stopping before GPU head work")
            restarted_pid = launch_baseline_resume()
            manifest["baseline_scheduler_restarts"] = restart_count + 1
            manifest["baseline_restart_pid"] = restarted_pid
            manifest["baseline_status_snapshot"] = status
            atomic_json_write(MANIFEST_PATH, manifest)
        time.sleep(120)


def require_baseline_paused() -> dict[str, Any]:
    status_path = ROOT / "results/SELECTED_BASELINES_LOCAL_STATUS.json"
    if not status_path.is_file():
        raise RuntimeError(f"Baseline status file missing: {status_path}")
    status = json_read(status_path)
    if (
        status.get("status") != "PAUSED"
        or status.get("active")
        or status.get("error") is not None
    ):
        raise RuntimeError(
            "Cross-chemistry priority mode requires an explicit PAUSED baseline "
            "status with no active cells"
        )
    pid = status.get("orchestrator_pid")
    if pid and process_exists(int(pid)):
        raise RuntimeError(f"Baseline orchestrator is still alive: PID {pid}")
    if int(status.get("completed", 0)) >= int(status.get("total", 0)):
        raise RuntimeError("Baseline status is complete; refusing paused-priority mode")
    return status


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Reuse audited completed cells")
    parser.add_argument("--skip-archive", action="store_true", help="Use only after invalid seed42 outputs were already archived")
    parser.add_argument(
        "--crosschem-only", action="store_true",
        help="Run Na/Zn No-LoRA cells first while the local baseline queue is paused",
    )
    parser.add_argument(
        "--baseline-paused", action="store_true",
        help="Require a recorded PAUSED baseline and skip the baseline wait/restart logic",
    )
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.cpu_threads > 4:
        raise SystemExit("--cpu-threads must be between 1 and 4 to protect concurrent baseline CPU work")
    if args.crosschem_only and not args.baseline_paused:
        raise SystemExit("--crosschem-only requires --baseline-paused")

    RESULTS.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.is_file():
        manifest = json_read(MANIFEST_PATH)
        if manifest.get("protocol", {}).get("model") != MODEL:
            raise SystemExit("Existing multi-seed manifest has a different experiment lock")
    else:
        manifest = {
            "status": "RUNNING",
            "experiment": "PCSA_NO_LORA_LI_LODO_AND_LI_ONLY_CROSSCHEM",
            "created_at": utc_now(),
            "protocol": {
                "model": MODEL,
                "head_config": "same Full PCSA config; only upstream Battery-LoRA disabled",
                "head_config_sha256": sha256(ROOT / "configs/paper_models.json"),
                "li_protocol_sha256": sha256(ROOT / "configs/protocol/li_lodo_k100.yaml"),
                "crosschem_protocol_sha256": sha256(ROOT / "configs/protocol/crosschem_k100.yaml"),
                "seeds": list(SEEDS),
                "li_datasets": list(DATASETS),
                "crosschem_targets": list(TARGETS),
                "feature_cache_head_seed_independent": True,
                "shared_feature_cache_seed": 42,
                "test_policy": "sealed during fitting; one final evaluation after validation lock",
                "normalization": "fit on train split only",
            },
            "invalid_prior_crosschem_seed42": [],
            "invalid_runtime_attempts": [],
            "cells": {},
            "started_at": utc_now(),
            "finished_at": None,
        }
        atomic_json_write(MANIFEST_PATH, manifest)

    manifest.setdefault("invalid_runtime_attempts", [])
    stopped_attempt = ROOT / (
        "outputs/li_lodo/CALCE/Moirai-NoLoRA-PCSA/"
        "_invalid_archive/seed2024_gpu_overlap_stopped_20260923/INVALID_RUNTIME_AUDIT.json"
    )
    if stopped_attempt.is_file() and not any(
        row.get("archive_path", "").endswith("seed2024_gpu_overlap_stopped_20260923")
        for row in manifest["invalid_runtime_attempts"]
    ):
        manifest["invalid_runtime_attempts"].append({
            "cell": "li_lodo/CALCE/Moirai-NoLoRA-PCSA/seed2024",
            "archive_path": "outputs/li_lodo/CALCE/Moirai-NoLoRA-PCSA/_invalid_archive/seed2024_gpu_overlap_stopped_20260923",
            **json_read(stopped_attempt),
        })
        atomic_json_write(MANIFEST_PATH, manifest)

    if args.skip_archive and not manifest.get("invalid_prior_crosschem_seed42"):
        stale = [str(ROOT / "outputs/crosschem" / target / MODEL / "seed42") for target in TARGETS
                 if (ROOT / "outputs/crosschem" / target / MODEL / "seed42").exists()]
        if stale:
            raise SystemExit(f"Refusing to run seed42 crosschem cells before invalid outputs are archived: {stale}")
    if not args.skip_archive and not manifest.get("invalid_prior_crosschem_seed42"):
        manifest["invalid_prior_crosschem_seed42"] = archive_invalid_seed42_crosschem()
        atomic_json_write(MANIFEST_PATH, manifest)
    elif not args.skip_archive:
        # Existing record is the durable indication that previous outputs were archived.
        pass

    if manifest.get("preparation", {}).get("status") != "COMPLETE":
        print("PREPARE No-LoRA feature caches on CPU", flush=True)
        manifest["status"] = "PREPARING_FEATURES_CPU"
        manifest["updated_at"] = utc_now()
        atomic_json_write(MANIFEST_PATH, manifest)
        try:
            prepared = prepare_no_lora_features()
        except Exception as exc:
            manifest["status"] = "PREPARATION_FAILED"
            manifest["preparation_error"] = str(exc)
            manifest["updated_at"] = utc_now()
            atomic_json_write(MANIFEST_PATH, manifest)
            raise
        manifest["preparation"] = {
            "status": "COMPLETE", "finished_at": utc_now(), "features": prepared,
            "device": "cpu", "cpu_threads": args.cpu_threads,
        }
        atomic_json_write(MANIFEST_PATH, manifest)
    if args.baseline_paused:
        baseline = require_baseline_paused()
        manifest["baseline_pause_snapshot"] = baseline
        manifest["baseline_wait_finished_at"] = utc_now()
        atomic_json_write(MANIFEST_PATH, manifest)
    else:
        wait_for_baseline(manifest)

    tasks = task_list()
    if args.crosschem_only:
        tasks = [task for task in tasks if task["stage"] == "crosschem"]
    logs = RESULTS / "logs"
    for index, task in enumerate(tasks, start=1):
        key = task_key(task)
        state = manifest.setdefault("cells", {}).get(key, {})
        if args.resume and state.get("status") == "complete":
            try:
                stage, dataset, seed = str(task["stage"]), str(task["dataset"]), int(task["seed"])
                checked = check_test_cell(cell_dir(dataset, MODEL, seed, stage), stage=stage, dataset=dataset, model=MODEL, seed=seed)
                manifest["cells"][key].update(checked)
                print(f"SKIP {key}", flush=True)
                continue
            except Exception:
                state["status"] = "pending"
        print(f"START {index}/{len(tasks)} {key} device=cuda:0", flush=True)
        state.pop("error", None)
        state["attempts"] = int(state.get("attempts", 0)) + 1
        state.update({"status": "running", "started_at": utc_now()})
        manifest["cells"][key] = state
        manifest["status"] = "RUNNING"
        atomic_json_write(MANIFEST_PATH, manifest)
        try:
            audit = execute_task(task, args.cpu_threads, logs)
        except Exception as exc:
            state.update({"status": "failed", "error": str(exc), "finished_at": utc_now()})
            manifest["cells"][key] = state
            manifest["status"] = "PARTIAL_FAILURE"
            atomic_json_write(MANIFEST_PATH, manifest)
            raise
        state.update({"status": "complete", "finished_at": utc_now(), **audit})
        manifest["cells"][key] = state
        manifest["updated_at"] = utc_now()
        atomic_json_write(MANIFEST_PATH, manifest)
        print(f"COMPLETE {key}", flush=True)

        # The requested Li LODO three-seed summary is emitted as soon as it is ready,
        # before the separately queued Na/Zn zero-shot cells.
        if not args.crosschem_only and index == 20:
            result = subprocess.run(
                [sys.executable, "scripts/summarize_no_lora_pcsa_multiseed.py", "--scope", "li"],
                cwd=ROOT, env=cpu_env(args.cpu_threads), check=False,
            )
            if result.returncode:
                raise RuntimeError("Li LODO aggregation failed; see summarizer output")

    if args.crosschem_only:
        result = subprocess.run(
            [sys.executable, "scripts/summarize_no_lora_pcsa_multiseed.py", "--scope", "crosschem"],
            cwd=ROOT, env=cpu_env(args.cpu_threads), check=False,
        )
        if result.returncode:
            raise RuntimeError("Na/Zn cross-chemistry aggregation failed; inspect the audit and cell logs")
        manifest["status"] = "CROSSCHEM_COMPLETE_WAITING_FOR_LI_LODO"
        manifest["crosschem_finished_at"] = utc_now()
        atomic_json_write(MANIFEST_PATH, manifest)
        print("COMPLETE Na/Zn No-LoRA cells; Li LODO seed aggregation remains pending", flush=True)
        return 0

    result = subprocess.run(
        [sys.executable, "scripts/summarize_no_lora_pcsa_multiseed.py", "--scope", "all"],
        cwd=ROOT, env=cpu_env(args.cpu_threads), check=False,
    )
    if result.returncode:
        raise RuntimeError("Final Li LODO and cross-chemistry aggregation failed")
    manifest["status"] = "COMPLETE"
    manifest["finished_at"] = utc_now()
    atomic_json_write(MANIFEST_PATH, manifest)
    print("COMPLETE No-LoRA seed aggregation and Na/Zn zero-shot", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
