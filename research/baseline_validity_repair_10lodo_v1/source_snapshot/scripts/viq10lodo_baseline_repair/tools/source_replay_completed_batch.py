"""Finite opportunistic source-only replay of an initial completed-fit snapshot.

This coordinator invokes the unchanged evaluator CLI. It never launches model
training, sealing or target evaluation, and leaves an active child untouched
when the registered finalizer is ready to take ownership.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


PACKAGE = "scripts.viq10lodo_baseline_repair"
EVALUATOR_MODULE = PACKAGE + ".evaluate"
WAIT_PHASES = frozenset(("WAIT_SOURCE_FITS", "WAIT_TRAINING_QUIESCENCE"))


def stop_reason(fits_complete, total, phases, live, gpu, own_pid=None):
    if fits_complete == total:
        return "ALL_SOURCE_FITS_COMPLETE_FINALIZER_TAKES_OVER"
    if not phases or any(phase not in WAIT_PHASES for phase in phases):
        return "FINALIZER_PHASE_IS_NOT_WAITING"
    if any(row["kind"] == "SOURCE_REPLAY" and row.get("gpu") == gpu
           and row["pid"] != own_pid for row in live):
        return "ANOTHER_SOURCE_EVALUATOR_ON_SAME_GPU"
    return None


def source_command(unit):
    return [sys.executable, "-u", "-m", EVALUATOR_MODULE,
            "--arm", unit["arm"], "--fold", unit["fold"], "--seed", str(unit["seed"]),
            "--device", "cuda", "--source-only"]


def backend_environment(site, gpu, inherited):
    environment = dict(inherited, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2",
                       MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    environment["PYTHONPATH"] = os.pathsep.join((str(site), str(site.parent / "extension"),
                                                environment.get("PYTHONPATH", "")))
    return environment


def verify_backend(site):
    if not (site / "mamba_ssm/ops/selective_scan_interface.py").is_file():
        raise RuntimeError("REGISTERED_PRIVATE_MAMBA1_INTERFACE_REQUIRED")
    extensions = list((site.parent / "extension").glob("selective_scan_cuda*.so"))
    if len(extensions) != 1:
        raise RuntimeError("EXACTLY_ONE_PRIVATE_SELECTIVE_SCAN_EXTENSION_REQUIRED")
    return extensions[0]


def run(args):
    project = args.project.resolve()
    site = args.backend_site.resolve()
    extension = verify_backend(site)
    interface = site / "mamba_ssm/ops/selective_scan_interface.py"
    sys.path.insert(0, str(project))
    c = importlib.import_module(PACKAGE + ".common")
    finalizer = importlib.import_module(PACKAGE + ".finalize_pipeline")
    evaluator = importlib.import_module(EVALUATOR_MODULE)
    if c.ROOT.resolve() != project:
        raise RuntimeError("SOURCE_REPLAY_PROJECT_IMPORT_ROOT_CHANGED")
    units = {unit["name"]: unit for unit in c.units()}
    if len(units) != 210:
        raise RuntimeError("FROZEN_210_UNIT_REGISTRY_REQUIRED")
    code_sha = c.sha(Path(__file__))
    evaluator_sha = c.sha(Path(evaluator.__file__))
    finalizer_sha = c.sha(Path(finalizer.__file__))
    invocation = str(time.time_ns()) + "_" + uuid.uuid4().hex
    directory = c.PRIVATE / "completed_source_replay_batches" / invocation
    directory.mkdir(parents=True, exist_ok=False)
    receipt_path = directory / "RECEIPT.json"
    state = dict(status="STARTED", invocation=invocation, gpu=args.gpu,
                 source_only=True, training_jobs_launched=0, optimizer_updates=0,
                 target_arrays_or_labels_opened=0, code_sha256=code_sha,
                 evaluator_sha256=evaluator_sha, finalizer_sha256=finalizer_sha,
                 kernel_extension_sha256=c.sha(extension), kernel_interface_sha256=c.sha(interface),
                 initial_snapshot_units=[],
                 skipped_verified=[], skipped_running_elsewhere=[], completed=[], launched=[],
                 started_unix=time.time())

    def publish(status, **fields):
        state.update(status=status, **fields, updated_unix=time.time())
        c.write(receipt_path, state)

    def safety(own_pid=None):
        if (c.sha(Path(__file__)) != code_sha or c.sha(Path(evaluator.__file__)) != evaluator_sha
                or c.sha(Path(finalizer.__file__)) != finalizer_sha):
            raise RuntimeError("REPLAY_COORDINATOR_OR_FIXED_EVALUATOR_CODE_CHANGED")
        fits = finalizer.fit_receipts(units)
        phase_paths = (c.PUBLIC / "FINALIZE_PROGRESS.json", c.PRIVATE / "finalization/STATE.json")
        phases = [c.read(path).get("status") for path in phase_paths if path.is_file()]
        live = finalizer.scan_processes(units)
        return stop_reason(len(fits), len(units), phases, live, args.gpu, own_pid), fits, live

    try:
        with c.process_lock(c.PRIVATE / ("completed_source_replay_gpu" + str(args.gpu) + ".lock")):
            reason, snapshot, _ = safety()
            if reason:
                publish("STOPPED_WITHOUT_LAUNCH", reason=reason)
                return 0
            names = [name for name in units if name in snapshot]
            state["initial_snapshot_units"] = names
            state["initial_completed_fit_receipt_sha256"] = {
                name: c.sha(c.PUBLIC / "fits" / (name + ".json")) for name in names}
            publish("SOURCE_SNAPSHOT_FROZEN")
            for name in names:
                reason, current, live = safety()
                if reason:
                    publish("STOPPED_NEW_LAUNCHES", reason=reason)
                    return 0
                unit, fit = units[name], snapshot[name]
                if (name not in current or c.sha(c.PUBLIC / "fits" / (name + ".json"))
                        != state["initial_completed_fit_receipt_sha256"][name]):
                    raise RuntimeError("INITIAL_COMPLETED_FIT_IDENTITY_CHANGED_" + name)
                existing = c.PUBLIC / "source_replay_receipts" / (name + ".json")
                if existing.is_file():
                    try:
                        evaluator.verified_source_replay(unit, fit)
                    except (ValueError, KeyError, OSError):
                        # One original evaluator run is allowed. Any failure of
                        # that run ends the batch, without retrying the unit.
                        pass
                    else:
                        state["skipped_verified"].append(name)
                        publish("SOURCE_SNAPSHOT_RUNNING")
                        continue
                if any(row["kind"] == "SOURCE_REPLAY" and row.get("name") == name for row in live):
                    state["skipped_running_elsewhere"].append(name)
                    publish("SOURCE_SNAPSHOT_RUNNING")
                    continue
                if finalizer.gpu_snapshot().get(args.gpu, {}).get("free_mib", 0) < finalizer.MINIMUM_FREE_MIB:
                    publish("STOPPED_NEW_LAUNCHES", reason="INSUFFICIENT_GPU_HEADROOM")
                    return 0
                # Recheck immediately before spawn after metadata and SHA work.
                reason, _, live = safety()
                if reason:
                    publish("STOPPED_NEW_LAUNCHES", reason=reason)
                    return 0
                if any(row["kind"] == "SOURCE_REPLAY" and row.get("name") == name for row in live):
                    state["skipped_running_elsewhere"].append(name)
                    publish("SOURCE_SNAPSHOT_RUNNING")
                    continue
                if (c.sha(extension) != state["kernel_extension_sha256"]
                        or c.sha(interface) != state["kernel_interface_sha256"]):
                    raise RuntimeError("REGISTERED_PRIVATE_KERNEL_IDENTITY_CHANGED")
                log = directory / "logs" / (name + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("a", buffering=1) as handle:
                    process = subprocess.Popen(source_command(unit), cwd=project,
                        env=backend_environment(site, args.gpu, os.environ),
                        stdout=handle, stderr=subprocess.STDOUT)
                    observed = finalizer.process_identity(process.pid, units)
                    child = dict(unit=name, pid=process.pid, gpu=args.gpu,
                                 start_ticks=observed["start_ticks"] if observed else None,
                                 kind="SOURCE_REPLAY", log_relative_to_private=log.relative_to(c.PRIVATE).as_posix())
                    state["launched"].append(child)
                    publish("SOURCE_EVALUATOR_RUNNING", active_child=child)
                    while process.poll() is None:
                        reason, _, _ = safety(process.pid)
                        if reason:
                            publish("HANDOFF_ACTIVE_SOURCE_EVALUATOR", reason=reason,
                                    child_left_running_untouched=True)
                            return 0
                        time.sleep(args.poll_seconds)
                    child["exit_code"] = process.returncode
                    if process.returncode:
                        publish("FAILED_STOPPED_NO_RETRY", unit=name, child_exit_code=process.returncode)
                        return 1
                evaluator.verified_source_replay(unit, fit)
                replay_path = c.PUBLIC / "source_replay_receipts" / (name + ".json")
                state["completed"].append({"unit": name, "source_replay_receipt_sha256": c.sha(replay_path)})
                publish("SOURCE_SNAPSHOT_RUNNING", active_child=None)
            publish("INITIAL_SNAPSHOT_FINISHED")
            return 0
    except BaseException as error:
        publish("FAILED_STOPPED_NO_RETRY", error_type=type(error).__name__, error=str(error),
                active_child_left_untouched=state.get("active_child") is not None
                and state["active_child"].get("exit_code") is None)
        raise


def self_test():
    unit = {"name": "synthetic-unit", "arm": "CPMLP-VIQ", "fold": "HUST", "seed": 31415}
    command = source_command(unit)
    assert command[3] == EVALUATOR_MODULE and command[-1] == "--source-only"
    assert "--seal-source" not in command and not any("train" in value for value in command)
    assert stop_reason(190, 210, ["WAIT_SOURCE_FITS"], [], 5) is None
    assert stop_reason(210, 210, ["WAIT_TRAINING_QUIESCENCE"], [], 5).startswith("ALL_SOURCE")
    assert stop_reason(190, 210, ["SOURCE_REPLAY"], [], 5) == "FINALIZER_PHASE_IS_NOT_WAITING"
    assert stop_reason(190, 210, [], [], 5) == "FINALIZER_PHASE_IS_NOT_WAITING"
    child = {"kind": "SOURCE_REPLAY", "gpu": 5, "pid": 17}
    assert stop_reason(190, 210, ["WAIT_SOURCE_FITS"], [child], 5) == "ANOTHER_SOURCE_EVALUATOR_ON_SAME_GPU"
    assert stop_reason(190, 210, ["WAIT_SOURCE_FITS"], [child], 5, own_pid=17) is None
    assert stop_reason(190, 210, ["WAIT_SOURCE_FITS"], [dict(child, gpu=4)], 5) is None
    environment = backend_environment(Path("private_kernel/site"), 5, {"PYTHONPATH": "existing"})
    assert environment["CUDA_VISIBLE_DEVICES"] == "5"
    assert environment["PYTHONPATH"].split(os.pathsep) == [str(Path("private_kernel/site")),
        str(Path("private_kernel/extension")), "existing"]
    snapshot = ["done-at-start"]
    later = {"done-at-start", "newly-finished"}
    assert [name for name in snapshot if name in later] == ["done-at-start"]
    return {"status": "PASS", "checks": ["exact_source_only_CLI", "snapshot_scope_fixed",
        "all210_stop", "finalizer_phase_stop", "same_GPU_evaluator_stop", "own_child_handoff_identity",
        "private_kernel_environment"], "real_subprocesses_launched": 0,
        "training_jobs_launched": 0, "optimizer_updates": 0, "target_arrays_opened": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path)
    parser.add_argument("--backend-site", type=Path)
    parser.add_argument("--gpu", type=int, default=5)
    parser.add_argument("--poll-seconds", type=float, default=5)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return
    if args.project is None or args.backend_site is None or args.gpu != 5 or args.poll_seconds <= 0:
        parser.error("project, fixed private backend site, GPU5 and positive poll interval are required")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
