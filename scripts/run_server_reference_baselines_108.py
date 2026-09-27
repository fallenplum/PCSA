from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, OUTPUTS, ROOT, SEEDS, read_json, sha256, visible_gpus, write_json

sys.path.insert(0, str(ROOT / "scripts"))
import run_selected_baselines_local as baseline  # noqa: E402


MODELS = ("PatchTST", "CPMLP", "DLinear")
STAGES = ("li_lodo", "crosschem")
TARGETS = ("Na-ion", "Zn-ion")
STATUS_PATH = ROOT / "results/SERVER_REFERENCE_BASELINES_108_STATUS.json"
FAILURES_PATH = ROOT / "results/SERVER_REFERENCE_BASELINES_108_FAILURES.json"
LOG_ROOT = ROOT / "logs/server_reference_baselines_108"
MAX_CELL_ATTEMPTS = 2


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def datasets(stage: str) -> list[str]:
    return baseline.datasets("li_lodo") if stage == "li_lodo" else list(TARGETS)


def corpus_and_split(stage: str, dataset: str) -> tuple[Path, Path]:
    return baseline.corpus_and_split(stage, dataset)


def tasks_for_stage(stage: str) -> list[tuple[str, str, str, int]]:
    return [
        (stage, dataset, model, seed)
        for dataset in datasets(stage)
        for model in MODELS
        for seed in SEEDS
    ]


def all_tasks() -> list[tuple[str, str, str, int]]:
    tasks = [task for stage in STAGES for task in tasks_for_stage(stage)]
    if len(tasks) != 108 or len(set(tasks)) != 108:
        raise RuntimeError(f"Locked matrix cardinality changed: {len(tasks)}")
    return tasks


def key(task: tuple[str, str, str, int]) -> str:
    return f"{task[0]}/{task[1]}/{task[2]}/seed{task[3]}"


def done(task: tuple[str, str, str, int]) -> bool:
    return baseline.is_done(*task)


def interrupted_after_test_open(tasks: list[tuple[str, str, str, int]]) -> list[str]:
    interrupted = []
    for stage, dataset, model, seed in tasks:
        root = OUTPUTS / stage / dataset / model / f"seed{seed}"
        if (root / "TEST_OPENED.json").is_file() and not done((stage, dataset, model, seed)):
            interrupted.append(key((stage, dataset, model, seed)))
    return interrupted


def protocol_lock() -> dict[str, Any]:
    return {
        "visible_cycles": 100,
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "stages": list(STAGES),
        "protocol_sha256": {
            stage: sha256(baseline.protocol_path(stage)) for stage in STAGES
        },
        "baseline_config_sha256": sha256(ROOT / "configs/baselines.json"),
        "execution_order": "all 90 Li LODO cells, then all 18 crosschemistry cells",
    }


def payload(
    state: str,
    tasks: list[tuple[str, str, str, int]],
    completed: set[tuple[str, str, str, int]],
    active: list[tuple[str, str, str, int]] | None = None,
    failures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    return {
        "status": state,
        "updated_at": utc_now(),
        "orchestrator_pid": os.getpid(),
        "protocol_scope": protocol_lock(),
        "total": len(tasks),
        "completed": len(completed),
        "pending": len(tasks) - len(completed),
        "active": [list(row) for row in (active or [])],
        "free_disk_gib": round(free_gib, 3),
        "failures": failures or [],
        "error": None,
    }


def save_status(
    state: str,
    tasks: list[tuple[str, str, str, int]],
    completed: set[tuple[str, str, str, int]],
    active: list[tuple[str, str, str, int]] | None = None,
    failures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    value = payload(state, tasks, completed, active, failures)
    write_json(STATUS_PATH, value)
    print(
        f"STATUS {state} completed={value['completed']}/{value['total']} "
        f"pending={value['pending']} active={value['active']}",
        flush=True,
    )
    return value


def command_for(task: tuple[str, str, str, int]) -> list[str]:
    stage, dataset, model, seed = task
    command = [
        sys.executable, "scripts/run_paper_cell.py", "--stage", stage,
        "--dataset", dataset, "--model", model, "--seed", str(seed),
    ]
    if stage == "crosschem":
        corpus, split = corpus_and_split(stage, dataset)
        command.extend(["--corpus", str(corpus), "--split-manifest", str(split)])
    return command


def child_env(gpu: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["WANDB_MODE"] = "disabled"
    return env


def verify_run_gate(local_mode: bool = False) -> None:
    if local_mode:
        # The server hardware audit is intentionally not reused for a local
        # checkout.  Keep a lower, explicit floor so a local recovery run
        # cannot silently consume the remaining system disk.
        free_gib = shutil.disk_usage(ROOT).free / 1024**3
        if free_gib < 20:
            raise RuntimeError(f"Local matrix requires at least 20 GiB free disk; found {free_gib:.2f} GiB")
    else:
        hardware_path = ROOT / "audit/SERVER_HARDWARE.json"
        if not hardware_path.is_file() or read_json(hardware_path).get("status") != "PASS":
            raise RuntimeError("Run scripts/audit_server_hardware.py first and require PASS")
        hardware = read_json(hardware_path)
        if float(hardware.get("disk_free_gb", 0)) < 100:
            raise RuntimeError("Server matrix requires at least 100 GB free disk")
        if not hardware.get("gpus"):
            raise RuntimeError("Server hardware audit found no GPU")
    preflight_path = ROOT / "audit/PREFLIGHT_PAPER_MATRIX.json"
    if not preflight_path.is_file() or read_json(preflight_path).get("status") != "READY-FOR-LI-LODO":
        raise RuntimeError("Run scripts/preflight_paper_matrix.py --mode server and require PASS")
    baseline.validate_protocols(STAGES)
    config = read_json(ROOT / "configs/baselines.json")
    missing = [model for model in MODELS if model not in config]
    if missing:
        raise RuntimeError(f"Locked baseline config is missing {missing}")
    manifest = read_json(DATA / "MANIFEST.json")
    if manifest.get("status") != "complete" or manifest.get("corpus_sha256") != sha256(DATA / "corpus.npz"):
        raise RuntimeError("Canonical battery corpus does not pass its checksum gate")
    if tuple(SEEDS) != (42, 2024, 3407):
        raise RuntimeError(f"Paper seeds changed unexpectedly: {SEEDS}")


def run_phase(
    stage: str,
    tasks: list[tuple[str, str, str, int]],
    gpus: list[int],
    all_matrix_tasks: list[tuple[str, str, str, int]],
    completed: set[tuple[str, str, str, int]],
    failures: list[dict[str, Any]],
) -> None:
    queue = deque(task for task in tasks if task not in completed)
    attempts: dict[tuple[str, str, str, int], int] = {}
    active: dict[int, tuple[subprocess.Popen[bytes], tuple[str, str, str, int], int, Any, Path]] = {}
    while queue or active:
        for gpu in gpus:
            if gpu in active or not queue:
                continue
            task = queue.popleft()
            if done(task):
                completed.add(task)
                continue
            if shutil.disk_usage(ROOT).free < 20 * 1024**3:
                raise RuntimeError("Free disk fell below the 20 GB runtime floor")
            attempt = attempts.get(task, 0) + 1
            attempts[task] = attempt
            LOG_ROOT.mkdir(parents=True, exist_ok=True)
            log_path = LOG_ROOT / f"{task[0]}_{task[1]}_{task[2]}_seed{task[3]}.log"
            handle = log_path.open("a", encoding="utf-8")
            command = command_for(task)
            handle.write(f"\nATTEMPT {attempt} {utc_now()}\nCOMMAND {json.dumps(command)}\n")
            handle.flush()
            env = child_env(gpu)
            print(f"START gpu={gpu} attempt={attempt} {key(task)}", flush=True)
            kwargs: dict[str, Any] = {}
            if os.name != "nt":
                kwargs["start_new_session"] = True
            process = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                **kwargs,
            )
            active[gpu] = (process, task, attempt, handle, log_path)
        save_status(
            "RUNNING", all_matrix_tasks, completed,
            [item[1] for item in active.values()], failures,
        )
        time.sleep(2)
        for gpu, (process, task, attempt, handle, log_path) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            del active[gpu]
            handle.close()
            if code == 0 and done(task):
                completed.add(task)
                print(f"DONE gpu={gpu} {key(task)}", flush=True)
            elif attempt < MAX_CELL_ATTEMPTS:
                print(f"RETRY gpu={gpu} {key(task)} exit={code}; log={log_path}", flush=True)
                queue.appendleft(task)
            else:
                failure = {
                    "cell": key(task), "exit_code": code,
                    "attempts": attempt, "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
                    "failed_at": utc_now(),
                }
                failures.append(failure)
                write_json(FAILURES_PATH, {"failures": failures, "updated_at": utc_now()})
                print(f"FAILED {key(task)} exit={code}; other cells continue; log={log_path}", flush=True)
        save_status(
            "RUNNING", all_matrix_tasks, completed,
            [item[1] for item in active.values()], failures,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the locked 3-model, 108-cell baseline reference matrix")
    parser.add_argument("--resume", action="store_true", help="Required for formal runs; skips cells with valid DONE hashes")
    parser.add_argument("--gpus", default="auto", help="GPU IDs, comma-separated, or auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--local", action="store_true", help="Use the local recovery gate (20 GiB floor) instead of the server gate")
    args = parser.parse_args()
    tasks = all_tasks()
    baseline.validate_protocols(STAGES)
    config = read_json(ROOT / "configs/baselines.json")
    if any(model not in config for model in MODELS):
        raise SystemExit("One or more requested models are absent from configs/baselines.json")
    if not (args.status or args.dry_run):
        if not args.resume:
            raise SystemExit("Formal matrix requires explicit --resume")
        verify_run_gate(local_mode=args.local)
        subprocess.run([sys.executable, "scripts/build_crosschem_splits.py"], cwd=ROOT, check=True)
    missing_inputs = []
    for task in tasks:
        corpus, split = corpus_and_split(task[0], task[1])
        if not corpus.is_file() or not split.is_file():
            missing_inputs.append(f"{task[0]}/{task[1]}")
    if missing_inputs:
        raise SystemExit(f"Missing locked corpus/split inputs: {sorted(set(missing_inputs))}")
    completed = {task for task in tasks if done(task)}
    interrupted = interrupted_after_test_open(tasks)
    status_payload = payload("STATUS", tasks, completed)
    status_payload["interrupted_after_test_open"] = interrupted
    if args.status or args.dry_run:
        status_payload["dry_run"] = bool(args.dry_run)
        status_payload["first_tasks"] = [list(task) for task in tasks[:6]]
        print(json.dumps(status_payload, ensure_ascii=False, indent=2))
        return 0 if not interrupted else 2
    if interrupted:
        raise SystemExit(f"Refusing to reopen a test after an interrupted one-shot evaluation: {interrupted}")
    gpus = visible_gpus() if args.gpus == "auto" else [int(x) for x in args.gpus.split(",")]
    if not gpus:
        raise SystemExit("No GPU detected")
    failures: list[dict[str, Any]] = []
    if FAILURES_PATH.is_file():
        failures = read_json(FAILURES_PATH).get("failures", [])
    print(json.dumps({"status": "STARTING", "task_count": len(tasks), "gpus": gpus,
                      "models": MODELS, "seeds": SEEDS}, ensure_ascii=False), flush=True)
    for stage in STAGES:
        phase_tasks = tasks_for_stage(stage)
        run_phase(stage, phase_tasks, gpus, tasks, completed, failures)
        if stage == "li_lodo":
            li_tasks = tasks_for_stage("li_lodo")
            li_complete = sum(task in completed or done(task) for task in li_tasks)
            if li_complete != 90:
                raise RuntimeError(f"Cross-chemistry gate requires all selected Li LODO cells: {li_complete}/90")
            print("LI_LODO_PHASE_COMPLETE 90/90; starting cross-chemistry phase", flush=True)
    final_state = "COMPLETE" if len(completed) == 108 else "INCOMPLETE"
    final = save_status(final_state, tasks, completed, [], failures)
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)
    return 0 if final_state == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
