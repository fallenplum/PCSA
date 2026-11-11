"""Bounded evaluation-only scheduler for120 adapted models and30 Samba models.

The source phase can overlap completed fits. The explicit target phase requires
the merged120 source seal and the original30 Samba-FP64 source seal. Existing
evaluation receipts are authenticated before reuse. This file never trains.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


GIB = 1024 ** 3
MERGED_PACKAGE = "scripts.viq10lodo_merged_adaptation"
SOURCE_PACKAGES = ("scripts.viq10lodo_source_adaptation", "scripts.viq10lodo_time_batched_v2", MERGED_PACKAGE)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def argument(command, flag):
    indices = [index for index, value in enumerate(command) if value == flag]
    return command[indices[0] + 1] if len(indices) == 1 and indices[0] + 1 < len(command) else None


def parse_command(command, registrations, samba_units, launcher):
    module = argument(command, "-m")
    if command.count("-m") == 1 and module in tuple(name + ".evaluate" for name in SOURCE_PACKAGES):
        if "--seal-source" in command:
            return None
        phase = "source" if "--source-only" in command else "target"
        if phase == "target" and module != MERGED_PACKAGE + ".evaluate":
            return None
        coordinates = tuple(argument(command, flag) for flag in ("--arm", "--fold", "--seed"))
        for registration in registrations:
            unit = registration["unit"]
            if coordinates == (unit["arm"], unit["fold"], str(unit["seed"])):
                return dict(kind="ADAPTED", phase=phase, unit=unit, registration=registration)
    if len(command) >= 2:
        candidates = [value for value in command[1:3] if not value.startswith("-")]
        if candidates and Path(candidates[0]).resolve() == launcher.resolve():
            name = argument(command, "--name")
            for unit in samba_units:
                if unit["name"] == name:
                    return dict(kind="SAMBA", phase="target", unit=unit)
    return None


def process_identity(path, project, registrations, samba_units, launcher):
    try:
        fields = (path / "stat").read_text().rsplit(") ", 1)[1].split()
        if fields[0] in ("Z", "X") or (path / "cwd").resolve(strict=True) != project.resolve():
            return None
        birth = int(fields[19])
        command = [value.decode("utf-8", "surrogateescape") for value in
                   (path / "cmdline").read_bytes().split(b"\0") if value]
        task = parse_command(command, registrations, samba_units, launcher)
        if task is None:
            return None
        environment = dict(value.split(b"=", 1) for value in (path / "environ").read_bytes().split(b"\0") if b"=" in value)
        gpu = environment.get(b"CUDA_VISIBLE_DEVICES", b"").decode("ascii")
        if not gpu.isdecimal() or int(gpu) not in range(8):
            return None
        final = (path / "stat").read_text().rsplit(") ", 1)[1].split()
        if final[0] in ("Z", "X") or int(final[19]) != birth:
            return None
        return dict(task, pid=int(path.name), start_ticks=birth, gpu=int(gpu))
    except (OSError, ValueError, IndexError, UnicodeError):
        return None


def identities(project, registrations, samba_units, launcher):
    return [identity for path in Path("/proc").iterdir() if path.name.isdecimal()
            for identity in [process_identity(path, project, registrations, samba_units, launcher)] if identity is not None]


def gpu_free():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    return {int(line.split(",")[0]): int(line.split(",")[1]) * 1024 ** 2
            for line in result.stdout.splitlines() if line.strip()}


def host_free():
    values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(values["MemAvailable"].split()[0]) * 1024


def task_key(task):
    return task["kind"] + "/" + task["phase"] + "/" + task["unit"]["name"]


def command_for(task, project, launcher):
    if task["kind"] == "SAMBA":
        return [sys.executable, "-u", str(launcher), "--project", str(project),
                "--name", task["unit"]["name"], "--device", "cuda:0"]
    unit = task["unit"]
    result = [sys.executable, "-u", "-m", MERGED_PACKAGE + ".evaluate", "--arm", unit["arm"],
              "--fold", unit["fold"], "--seed", str(unit["seed"]), "--device", "cuda:0"]
    return result + (["--source-only"] if task["phase"] == "source" else [])


def adapted_complete(task, merged, source_sha):
    registration, unit = task["registration"], task["unit"]
    owner = merged.c.owner(registration)
    module = merged.evaluator(registration)
    fit_path = owner.PUBLIC / "fits" / (unit["name"] + ".json")
    if not fit_path.is_file():
        return False
    fit = module.fit_receipt(unit)
    if task["phase"] == "source":
        path = owner.PUBLIC / "source_replay_receipts" / (unit["name"] + ".json")
        if not path.is_file():
            return False
        module.verified_source_replay(unit, fit)
        return True
    path = owner.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json")
    if not path.is_file():
        return False
    receipt = owner.read(path)
    require(receipt.get("status") == "COMPLETE" and receipt.get("unit") == unit
            and receipt.get("lock_sha256") == fit["lock_sha256"]
            and receipt.get("fit_receipt_sha256") == owner.sha(fit_path)
            and receipt.get("source_selection_seal_sha256") == source_sha
            and receipt.get("execution_stage") == owner.STAGE
            and receipt.get("merged_source_matrix_lock_sha256") == merged.c.sha(merged.c.lock_path())
            and receipt.get("merged_evaluation_adapter_sha256") == merged.c.sha(Path(merged.__file__))
            and receipt.get("evaluator_sha256") == owner.sha(owner.ROOT / "scripts/viq10lodo_source_adaptation/evaluate.py")
            and receipt.get("target_scored") is True, "EXISTING_ADAPTED_TARGET_IDENTITY_CHANGED")
    replay, _ = module.verified_source_replay(unit, fit)
    require(receipt["selected_model_state_sha256"] == replay["selected_model_state_sha256"],
            "TARGET_SELECTED_STATE_DIFFERS_FROM_SOURCE_SEAL")
    for role in ("source", "target"):
        archive = owner.PRIVATE / "evaluations" / unit["name"] / (role + ".npz")
        require(owner.sha(archive) == receipt["outputs"][role]["archive_sha256"], "EXISTING_TARGET_ARRAY_SHA_CHANGED")
    return True


def samba_complete(task, runtime, launcher, adapter_sha, source_sha):
    path = runtime.PUBLIC / "target_receipts" / (task["unit"]["name"] + ".json")
    if not path.is_file():
        return False
    receipt, _ = runtime.verify_completed(task["unit"], "target", runtime.verify_execution())
    require(receipt.get("merged_target_gate_adapter_sha256") == adapter_sha
            and receipt.get("merged_target_launcher_sha256") == runtime.sha(launcher)
            and receipt["target_release_seals"]["adapted120_source_seal_sha256"] == source_sha,
            "EXISTING_SAMBA_TARGET_ADAPTER_OR_SOURCE_SEAL_CHANGED")
    return True


def run(args):
    args.project, args.tmpdir = args.project.resolve(), args.tmpdir.resolve()
    args.backend_site, args.samba_launcher = args.backend_site.resolve(), args.samba_launcher.resolve()
    args.tmpdir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.project))
    merged = importlib.import_module(MERGED_PACKAGE + ".evaluate")
    merged.c.require(merged.c.ROOT.resolve() == args.project, "EXACT_EVALUATION_PROJECT_REQUIRED")
    merged.c.verify_lock()
    registrations = merged.c.registrations()
    require(len(registrations) == 120, "EXACT120_MERGED_EVALUATION_UNITS_REQUIRED")
    backend_files = [args.backend_site / "mamba_ssm/ops/selective_scan_interface.py"]
    extensions = list((args.backend_site.parent / "extension").glob("selective_scan_cuda*.so"))
    require(len(extensions) == 1 and backend_files[0].is_file(), "REGISTERED_CUDA_BACKEND_REQUIRED")
    backend_files += extensions
    backend_sha = {str(path): merged.c.sha(path) for path in backend_files}
    tasks = [dict(kind="ADAPTED", phase=args.phase, unit=row["unit"], registration=row) for row in registrations]
    samba = samba_launcher = None
    samba_units = []
    adapter_sha = source_sha = None
    numerical_samba_failure = False
    if args.phase == "target":
        source_sha = merged.verify_all_source_gate()
        spec = importlib.util.spec_from_file_location("_pcsa_batch_samba_merged_target", args.samba_launcher)
        samba_launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(samba_launcher)
        samba = samba_launcher.load_runtime(args.project)
        numerical_samba_failure = bool(list((samba.PUBLIC / "failures").glob("*.json")))
        if not numerical_samba_failure:
            samba_launcher.prepare(samba)
            adapter_sha = samba_launcher.verify_adapter(samba)
        samba_units = samba.units()
        require(len(samba_units) == 30, "EXACT30_SAMBA_TARGET_UNITS_REQUIRED")
        tasks += [dict(kind="SAMBA", phase="target", unit=unit) for unit in samba_units]
    runtime_root = merged.c.PRIVATE / "evaluation_runtime" / args.phase
    runtime_root.mkdir(parents=True, exist_ok=True)
    process_handles = {}
    completed = set()
    previously_adopted = {}

    def done(task):
        if task["kind"] == "SAMBA":
            return samba_complete(task, samba, args.samba_launcher, adapter_sha, source_sha)
        return adapted_complete(task, merged, source_sha)

    def launch(task, gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", TMPDIR=str(args.tmpdir), TMP=str(args.tmpdir), TEMP=str(args.tmpdir))
        env["PYTHONPATH"] = os.pathsep.join((str(args.backend_site), str(args.backend_site.parent / "extension"),
                                             str(args.project), env.get("PYTHONPATH", "")))
        log = runtime_root / "logs" / (task["unit"]["name"] + "__" + task["kind"] + "__" + str(time.time_ns()) + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("a", buffering=1)
        command = command_for(task, args.project, args.samba_launcher)
        process = subprocess.Popen(command, cwd=args.project, env=env, stdout=handle, stderr=subprocess.STDOUT)
        process_handles[process.pid] = dict(process=process, handle=handle, task=task, log=log, gpu=gpu)
        merged.c.write(runtime_root / "launches" / (str(time.time_ns()) + ".json"),
                       dict(task=task, pid=process.pid, gpu=gpu, command=command, new_optimizer_updates=0,
                            source_seal_sha256=source_sha, batch_driver_sha256=merged.c.sha(Path(__file__))))

    with merged.c.process_lock(runtime_root / "batch_driver.lock"):
        while True:
            require(all(merged.c.sha(path) == backend_sha[str(path)] for path in backend_files), "CUDA_BACKEND_CHANGED_DURING_EVALUATION")
            if samba is not None and list((samba.PUBLIC / "failures").glob("*.json")):
                numerical_samba_failure = True
            for pid, child in list(process_handles.items()):
                code = child["process"].poll()
                if code is None:
                    continue
                child["handle"].close()
                if code:
                    tail = child["log"].read_text(errors="replace")[-32768:]
                    lock_busy = "BlockingIOError" in tail and "flock" in tail
                    merged.c.write(runtime_root / "incidents" / (str(time.time_ns()) + ".json"),
                        dict(task=child["task"], exit_code=code, log=str(child["log"]), lock_conflict=lock_busy,
                             automatic_numerical_retries=0, new_optimizer_updates=0))
                    if not lock_busy:
                        if child["task"]["kind"] == "SAMBA" and list((samba.PUBLIC / "failures").glob("*.json")):
                            numerical_samba_failure = True
                        else:
                            raise RuntimeError("EVALUATION_CHILD_FAILED_NO_AUTOMATIC_RETRY_" + task_key(child["task"]))
                elif (not (child["task"]["kind"] == "SAMBA" and numerical_samba_failure)
                      and not done(child["task"])):
                    raise RuntimeError("EVALUATION_CHILD_EXITED_WITHOUT_CERTIFIED_RECEIPT_" + task_key(child["task"]))
                del process_handles[pid]
            live = [row for row in identities(args.project, registrations, samba_units, args.samba_launcher)
                    if row["phase"] == args.phase]
            live_pids = {(row["pid"], row["start_ticks"]) for row in live}
            for identity, task in list(previously_adopted.items()):
                if identity in live_pids:
                    continue
                if not (task["kind"] == "SAMBA" and numerical_samba_failure) and not done(task):
                    raise RuntimeError("ADOPTED_EVALUATOR_EXITED_WITHOUT_CERTIFIED_RECEIPT_NO_AUTOMATIC_RETRY_" + task_key(task))
                del previously_adopted[identity]
            for row in live:
                if row["pid"] not in process_handles:
                    previously_adopted[(row["pid"], row["start_ticks"])] = row
            active = {task_key(row) for row in live}
            active.update(task_key(row["task"]) for row in process_handles.values())
            for task in tasks:
                key = task_key(task)
                if key in completed or key in active or (numerical_samba_failure and task["kind"] == "SAMBA"):
                    continue
                if done(task):
                    completed.add(key)
            adapted_count = sum(key.startswith("ADAPTED/") for key in completed)
            samba_count = sum(key.startswith("SAMBA/") for key in completed)
            status = "RUNNING_" + args.phase.upper()
            if args.phase == "source" and adapted_count == 120 and not active:
                merged.seal_all_source()
                status = "ALL120_MERGED_SOURCE_SEALED"
            elif args.phase == "target" and adapted_count == 120 and not active and (samba_count == 30 or numerical_samba_failure):
                status = "ALL150_TARGET_COMPLETE" if samba_count == 30 else "ADAPTED120_COMPLETE_SAMBA_ARM_EXCLUDED_NUMERICAL_FAILURE"
            progress = dict(status=status, phase=args.phase, adapted_units_complete=adapted_count,
                samba_units_complete=samba_count, registered_adapted_units=120,
                registered_samba_units=len(samba_units), source_seal_sha256=source_sha,
                active=live, new_training_jobs=0, new_optimizer_updates=0,
                target_used_for_selection=False, samba_arm_excluded=numerical_samba_failure,
                driver_sha256=merged.c.sha(Path(__file__)), unix=time.time())
            merged.c.write(runtime_root / "PROGRESS.json", progress)
            if status.startswith("ALL120_") or status.startswith("ALL150_") or status.startswith("ADAPTED120_COMPLETE_"):
                return 0 if not numerical_samba_failure else 2
            ready = []
            for task in tasks:
                if task_key(task) in completed or task_key(task) in active or (numerical_samba_failure and task["kind"] == "SAMBA"):
                    continue
                if args.phase == "source":
                    owner = merged.c.owner(task["registration"])
                    if not (owner.PUBLIC / "fits" / (task["unit"]["name"] + ".json")).is_file():
                        continue
                ready.append(task)
            free = gpu_free()
            own = Counter(row["gpu"] for row in live)
            for pid, child in process_handles.items():
                if pid not in {row["pid"] for row in live}:
                    own[child["gpu"]] += 1
            available_host = host_free()
            available_disk = min(shutil.disk_usage(merged.c.PRIVATE).free, shutil.disk_usage(args.tmpdir).free)
            for slot in range(args.workers_per_gpu):
                for gpu in args.gpus:
                    if not ready or own[gpu] > slot or own[gpu] >= args.workers_per_gpu:
                        continue
                    if free.get(gpu, 0) < args.minimum_gpu_gib * GIB or available_host < 12 * GIB or available_disk < 6 * GIB:
                        continue
                    task = ready.pop(0)
                    if args.phase == "target":
                        require(merged.verify_all_source_gate() == source_sha, "MERGED_SOURCE_SEAL_CHANGED_BEFORE_TARGET_LAUNCH")
                    launch(task, gpu)
                    own[gpu] += 1
                    free[gpu] -= args.minimum_gpu_gib * GIB
                    available_host -= 4 * GIB
                    available_disk -= GIB // 4
            time.sleep(args.poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--phase", choices=("source", "target"), required=True)
    parser.add_argument("--backend-site", type=Path, required=True)
    parser.add_argument("--tmpdir", type=Path, required=True)
    parser.add_argument("--samba-launcher", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--workers-per-gpu", type=int, choices=(1, 2), default=1)
    parser.add_argument("--minimum-gpu-gib", type=float, default=5)
    parser.add_argument("--poll-seconds", type=float, default=30)
    args = parser.parse_args()
    require(args.poll_seconds > 0 and args.minimum_gpu_gib >= 5
            and len(args.gpus) == len(set(args.gpus)) and all(gpu in range(8) for gpu in args.gpus),
            "EXPLICIT_DISTINCT_GPU_AND_RESOURCE_FLOORS_REQUIRED")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
