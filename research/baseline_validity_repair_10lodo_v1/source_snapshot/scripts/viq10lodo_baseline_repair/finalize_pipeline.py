"""Resume source replay, source sealing and target evaluation after training.

This coordinator never launches training or Git publication. Its children are
the fixed evaluator's source-only, seal-source and target CLI invocations.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import os
from pathlib import Path
import subprocess
import sys
import time

from . import common as c
from .controller import gpu_snapshot


EVALUATOR_MODULE = "scripts.viq10lodo_baseline_repair.evaluate"
TRAIN_MODULES = {
    "scripts.viq10lodo_baseline_repair.run_unit",
    "scripts.viq10lodo_baseline_repair.run_rul_unit",
    "scripts.viq10lodo_baseline_repair.run_rul_unit_numerical_compat",
    "scripts.viq10lodo_baseline_repair.controller",
}
MINIMUM_FREE_MIB = 14000
LAUNCH_RESERVATION_MIB = 6000


def phase_from_counts(total, fits, sources, seal_valid, targets, training_active):
    """Stored phase names never authorize target access by themselves."""
    if fits != total:
        return "WAIT_SOURCE_FITS"
    if training_active:
        return "WAIT_TRAINING_QUIESCENCE"
    if sources != total:
        return "SOURCE_REPLAY"
    if not seal_valid:
        return "SEAL_SOURCE"
    if targets != total:
        return "TARGET_EVALUATION"
    return "COMPLETE"


def argument(command, flag):
    positions = [index for index, value in enumerate(command) if value == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(command):
        return None
    return command[positions[0] + 1]


def identify_command(command, units):
    module = argument(command, "-m")
    if module in TRAIN_MODULES:
        if module.endswith(".controller"):
            return {"kind": "training", "name": None, "unit": None}
        name = argument(command, "--name")
        if name in units:
            return {"kind": "training", "name": name, "unit": units[name]}
        return None
    if module != EVALUATOR_MODULE:
        return None
    if "--seal-source" in command:
        return {"kind": "SEAL_SOURCE", "name": "__seal_source__", "unit": None}
    arm, fold, seed = (argument(command, flag) for flag in ("--arm", "--fold", "--seed"))
    for unit in units.values():
        if (arm, fold, seed) == (unit["arm"], unit["fold"], str(unit["seed"])):
            return {"kind": "SOURCE_REPLAY" if "--source-only" in command else "TARGET_EVALUATION",
                    "name": unit["name"], "unit": unit}
    return None


def process_identity(pid, units):
    """Read only this checkout's exact module/arguments and Linux start time."""
    process = Path("/proc") / str(pid)
    try:
        command = [value.decode("utf-8", errors="replace")
                   for value in (process / "cmdline").read_bytes().split(b"\0") if value]
        stat = (process / "stat").read_text().rsplit(") ", 1)[1].split()
        if stat[0] == "Z" or (process / "cwd").resolve() != c.ROOT.resolve():
            return None
        identity = identify_command(command, units)
        if identity is None:
            return None
        identity.update(pid=int(pid), start_ticks=stat[19], state=stat[0])
        if identity["kind"] != "training":
            if argument(command, "--device") == "cpu" or identity["kind"] == "SEAL_SOURCE":
                identity["gpu"] = -1
            else:
                environment = (process / "environ").read_bytes().split(b"\0")
                visible = next((value.split(b"=", 1)[1] for value in environment
                                if value.startswith(b"CUDA_VISIBLE_DEVICES=")), b"")
                identity["gpu"] = int(visible) if visible.isdigit() else None
        return identity
    except (OSError, ValueError, IndexError):
        return None


def scan_processes(units):
    if not Path("/proc").is_dir():
        raise RuntimeError("FINALIZATION_COORDINATOR_REQUIRES_LINUX_PROC")
    rows = []
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            identity = process_identity(int(path.name), units)
            if identity is not None:
                rows.append(identity)
    return rows


def eligible_slots(snapshot, running, gpus, jobs_per_gpu):
    counts = {gpu: 0 for gpu in gpus}
    for entry in running.values():
        gpu = entry["identity"].get("gpu")
        if gpu in counts:
            counts[gpu] += 1
    return [gpu for index in range(jobs_per_gpu) for gpu in gpus
            if index >= counts[gpu] and snapshot.get(gpu, {}).get("free_mib", 0) >= MINIMUM_FREE_MIB]


def evaluation_command(kind, unit=None):
    command = [sys.executable, "-u", "-m", EVALUATOR_MODULE]
    if kind == "SEAL_SOURCE":
        return command + ["--seal-source"]
    command += ["--arm", unit["arm"], "--fold", unit["fold"],
                "--seed", str(unit["seed"]), "--device", "cuda"]
    return command + (["--source-only"] if kind == "SOURCE_REPLAY" else [])


def fit_receipts(units):
    rows = {}
    for unit in units.values():
        path = c.PUBLIC / "fits" / (unit["name"] + ".json")
        if not path.exists():
            continue
        row = c.read(path)
        if row.get("status") not in ("COMPLETE", "AUTHENTICATED_REUSE"):
            continue
        if (row.get("unit") != unit or row.get("target_scored") is not False
                or int(row.get("selected_update", 0)) <= 0
                or row.get("lock_sha256") != c.sha(c.arm_lock_path(unit["arm"]))):
            raise ValueError("COMPLETED_FIT_IDENTITY_CHANGED_" + unit["name"])
        rows[unit["name"]] = row
    return rows


def source_valid(unit, receipt, evaluator, cache):
    path = c.PUBLIC / "source_replay_receipts" / (unit["name"] + ".json")
    if not path.exists():
        return False
    fingerprint = (c.sha(path), c.sha(c.PUBLIC / "fits" / (unit["name"] + ".json")),
                   c.sha(c.arm_lock_path(unit["arm"])), c.sha(Path(evaluator.__file__)))
    if cache.get(unit["name"]) == fingerprint:
        return True
    try:
        evaluator.verified_source_replay(unit, receipt)
    except (ValueError, KeyError, OSError):
        return False
    cache[unit["name"]] = fingerprint
    return True


def target_valid(unit, fit, seal_sha, evaluator_sha, cache, force=False):
    if seal_sha is None:
        raise RuntimeError("TARGET_RECEIPT_ACCESS_REQUIRES_COMPLETE_SOURCE_SEAL")
    path = c.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json")
    if not path.exists():
        return False
    fingerprint = (c.sha(path), c.sha(c.PUBLIC / "fits" / (unit["name"] + ".json")), seal_sha)
    if not force and cache.get(unit["name"]) == fingerprint:
        return True
    row = c.read(path)
    if (row.get("status") != "COMPLETE" or row.get("unit") != unit
            or row.get("lock_sha256") != fit["lock_sha256"]
            or row.get("fit_receipt_sha256") != fingerprint[1]
            or row.get("source_selection_seal_sha256") != seal_sha
            or row.get("selected_checkpoint_sha256") != fit["selected_checkpoint_sha256"]
            or row.get("evaluator_sha256") != evaluator_sha
            or row.get("target_used_for_selection") is not False
            or row.get("target_scored") is not True
            or row.get("new_optimizer_updates") != 0
            or set(row.get("outputs", {})) != {"source", "target"}):
        return False
    try:
        binding = None
        for role, output in row["outputs"].items():
            if output.get("archive_reused_in_place", False):
                if binding is None:
                    binding = c.read(c.PRIVATE / "REUSE_BINDINGS.json")[unit["name"]]
                archive = Path(binding[output["archive_binding_key"]])
            else:
                archive = c.PRIVATE / "evaluations" / unit["name"] / (role + ".npz")
            if c.sha(archive) != output["archive_sha256"]:
                return False
    except (OSError, KeyError):
        return False
    cache[unit["name"]] = fingerprint
    return True


def self_test():
    total = 210
    cases = [(209, 210, True, 210, False, "WAIT_SOURCE_FITS"),
             (210, 210, True, 210, True, "WAIT_TRAINING_QUIESCENCE"),
             (210, 209, True, 210, False, "SOURCE_REPLAY"),
             (210, 210, False, 210, False, "SEAL_SOURCE"),
             (210, 210, True, 209, False, "TARGET_EVALUATION"),
             (210, 210, True, 210, False, "COMPLETE")]
    for fits, sources, seal, targets, training, expected in cases:
        assert phase_from_counts(total, fits, sources, seal, targets, training) == expected
    unit = {"name": "fixture", "arm": "CPMLP-VIQ", "fold": "HUST", "seed": 31415}
    units = {"fixture": unit}
    source = evaluation_command("SOURCE_REPLAY", unit)
    target = evaluation_command("TARGET_EVALUATION", unit)
    assert identify_command(source, units)["kind"] == "SOURCE_REPLAY"
    assert identify_command(target, units)["kind"] == "TARGET_EVALUATION"
    assert identify_command(evaluation_command("SEAL_SOURCE"), units)["kind"] == "SEAL_SOURCE"
    assert identify_command(["python", "-m", EVALUATOR_MODULE + "_wrong"], units) is None
    assert identify_command(["python", "-m", next(iter(TRAIN_MODULES -
                             {"scripts.viq10lodo_baseline_repair.controller"})), "--name", "fixture"], units)["kind"] == "training"
    snapshot = {1: {"free_mib": 13999}, 2: {"free_mib": 14000}, 4: {"free_mib": 47000}}
    running = {1: {"identity": {"gpu": 4}}}
    assert eligible_slots(snapshot, running, [1, 2, 4], 1) == [2]
    return {"status": "PASS", "phase_cases": len(cases), "exact_command_checks": 5,
            "gpu_threshold_and_slot_check": "PASS", "target_arrays_opened": 0,
            "training_jobs_launched": 0, "optimizer_updates": 0}


def run(args):
    from . import evaluate as evaluator

    units = {unit["name"]: unit for unit in c.units()}
    if len(units) != 210:
        raise ValueError("EXPECTED_210_FIXED_FINALIZATION_UNITS")
    private_state = c.PRIVATE / "finalization" / "STATE.json"
    public_state = c.PUBLIC / "FINALIZE_PROGRESS.json"
    c.PRIVATE.mkdir(parents=True, exist_ok=True)
    failures = {}
    attempts = {}
    if private_state.exists():
        previous = c.read(private_state)
        failures.update(previous.get("consecutive_failures", {}))
        attempts.update(previous.get("launch_attempts", {}))
    attempt_path = c.PRIVATE / "finalization" / "LAUNCH_ATTEMPTS.json"
    if attempt_path.exists():
        for key, count in c.read(attempt_path).items():
            attempts[key] = max(attempts.get(key, 0), int(count))
    if args.reset_retries:
        c.write(c.PRIVATE / "finalization" / "retry_resets" / (str(time.time_ns()) + ".json"),
                dict(previous_consecutive_failures=failures, launch_attempts=attempts,
                     reset_authorized_by_cli=True, optimizer_updates=0))
        failures = {}
    running = {}
    source_cache, target_cache = {}, {}
    code_sha = c.sha(Path(__file__))
    evaluator_sha = c.sha(Path(evaluator.__file__))
    started = time.time()
    last_phase = None
    last_snapshot = {}

    def publish(phase, fits, sources=0, targets=0, training=None, seal_sha=None, reason=None):
        nonlocal last_phase
        rows = [entry["identity"] for entry in running.values()]
        record = dict(status=phase, fits_complete=len(fits), source_replays_complete=sources,
                      target_evaluations_complete=targets, total=210,
                      running=rows, training_processes=training or [],
                      consecutive_failures=failures, launch_attempts=attempts,
                      source_selection_seal_sha256=seal_sha, finalizer_sha256=code_sha,
                      evaluator_sha256=evaluator_sha, reason=reason,
                      last_gpu_snapshot=last_snapshot,
                      unix=time.time(), seconds_this_invocation=time.time() - started,
                      training_jobs_launched=0, new_optimizer_updates=0)
        c.write(private_state, record)
        c.write(public_state, record)
        if phase != last_phase:
            print("FINALIZATION_PHASE", phase, "fits", len(fits), "sources", sources,
                  "targets", targets, flush=True)
            last_phase = phase
        return record

    def launch(kind, unit, gpu):
        name = unit["name"] if unit else "__seal_source__"
        key = kind + "/" + name
        attempts[key] = attempts.get(key, 0) + 1
        c.write(attempt_path, attempts)
        environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                           CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu))
        if args.backend_site is not None:
            environment["PYTHONPATH"] = os.pathsep.join(
                (str(args.backend_site), str(args.backend_site.parent / "extension"),
                 environment.get("PYTHONPATH", "")))
        log = c.PRIVATE / "finalization_logs" / kind / (name + f"__attempt_{attempts[key]:03d}.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("a", buffering=1)
        try:
            process = subprocess.Popen(evaluation_command(kind, unit), cwd=c.ROOT, env=environment,
                                       stdout=handle, stderr=subprocess.STDOUT)
        except BaseException:
            handle.close()
            raise
        identity = {"pid": process.pid, "start_ticks": None, "kind": kind, "name": name,
                    "unit": unit, "gpu": gpu if gpu is not None else -1,
                    "log_relative_to_private": log.relative_to(c.PRIVATE).as_posix()}
        observed = process_identity(process.pid, units)
        if observed is not None:
            identity["start_ticks"] = observed["start_ticks"]
        running[process.pid] = dict(identity=identity, process=process, handle=handle)
        print("FINALIZATION_LAUNCH", kind, name, "gpu", gpu, "pid", process.pid, flush=True)

    with c.process_lock(c.PRIVATE / "finalization.lock"):
        while True:
            if c.sha(Path(__file__)) != code_sha or c.sha(Path(evaluator.__file__)) != evaluator_sha:
                publish("RESUMABLE_FAILURE", {}, reason="FINALIZER_OR_EVALUATOR_CHANGED_DURING_INVOCATION")
                return 1
            fits = fit_receipts(units)
            live = scan_processes(units)
            live_by_pid = {row["pid"]: row for row in live}
            training = [row for row in live if row["kind"] == "training"]
            for pid, row in live_by_pid.items():
                if row["kind"] != "training" and pid not in running:
                    running[pid] = dict(identity=row, process=None, handle=None)
                    c.write(c.PRIVATE / "finalization" / "adoptions" / (str(time.time_ns()) + ".json"),
                            dict(worker=row, process_interrupted=False))
            for pid, entry in list(running.items()):
                identity = entry["identity"]
                process = entry["process"]
                current = live_by_pid.get(pid)
                same = current is not None and (identity.get("start_ticks") is None
                        or current["start_ticks"] == identity["start_ticks"])
                if process is not None:
                    exit_code = process.poll()
                    if exit_code is None:
                        continue
                elif same:
                    continue
                else:
                    exit_code = None
                if entry["handle"] is not None:
                    entry["handle"].close()
                key = identity["kind"] + "/" + identity["name"]
                if identity["kind"] == "SOURCE_REPLAY":
                    good = identity["name"] in fits and source_valid(identity["unit"], fits[identity["name"]],
                                                                      evaluator, source_cache)
                elif identity["kind"] == "SEAL_SOURCE":
                    try:
                        evaluator.verify_all_source_gate()
                        good = True
                    except (OSError, KeyError, ValueError):
                        good = False
                else:
                    try:
                        seal_sha = evaluator.verify_all_source_gate()
                        good = target_valid(identity["unit"], fits[identity["name"]], seal_sha,
                                            evaluator_sha, target_cache, force=True)
                    except (OSError, KeyError, ValueError):
                        good = False
                if exit_code not in (None, 0):
                    good = False
                if good:
                    failures[key] = 0
                else:
                    failures[key] = failures.get(key, 0) + 1
                    c.write(c.PRIVATE / "finalization" / "incidents" / (str(time.time_ns()) + ".json"),
                            dict(worker=identity, exit_code=exit_code,
                                 receipt_validation_passed=good, consecutive_failures=failures[key],
                                 retry_limit=args.max_attempts, process_identity_changed=not same))
                del running[pid]
            if len(fits) < 210 or training:
                phase = phase_from_counts(210, len(fits), 0, False, 0, bool(training))
                publish(phase, fits, training=training)
                time.sleep(args.poll_seconds)
                continue
            sources = {name for name, unit in units.items()
                       if source_valid(unit, fits[name], evaluator, source_cache)}
            seal_sha = None
            if len(sources) == 210:
                try:
                    seal_sha = evaluator.verify_all_source_gate()
                except (OSError, KeyError, ValueError):
                    seal_sha = None
            targets = set()
            if seal_sha is not None:
                targets = {name for name, unit in units.items()
                           if target_valid(unit, fits[name], seal_sha, evaluator_sha, target_cache)}
            phase = phase_from_counts(210, len(fits), len(sources), seal_sha is not None,
                                      len(targets), False)
            if phase == "COMPLETE" and running:
                publish("WAIT_EVALUATION_WORKER_EXIT", fits, len(sources), len(targets), seal_sha=seal_sha)
                time.sleep(args.poll_seconds)
                continue
            publish("FINAL_PROOF" if phase == "COMPLETE" else phase,
                    fits, len(sources), len(targets), seal_sha=seal_sha)
            if phase == "COMPLETE":
                # Rehash every target archive once more at final completion,
                # independently of the inexpensive in-loop status cache.
                for name, unit in units.items():
                    if not target_valid(unit, fits[name], seal_sha, evaluator_sha, target_cache, force=True):
                        raise ValueError("FINAL_TARGET_ARCHIVE_PROOF_CHANGED_" + name)
                if evaluator.verify_all_source_gate() != seal_sha:
                    raise ValueError("SOURCE_SEAL_CHANGED_DURING_FINAL_PROOF")
                completion = dict(status="ALL210_EVALUATIONS_COMPLETE", units=210,
                                  new_training_units=sum(row["status"] == "COMPLETE" for row in fits.values()),
                                  authenticated_reuse_units=sum(row["status"] == "AUTHENTICATED_REUSE" for row in fits.values()),
                                  source_replays=210, target_evaluations=210,
                                  source_selection_seal_sha256=seal_sha,
                                  evaluation_receipt_sha256={name: c.sha(c.PUBLIC / "evaluation_receipts" / (name + ".json"))
                                                            for name in units},
                                  finalizer_sha256=code_sha, evaluator_sha256=evaluator_sha,
                                  completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                                  training_jobs_launched=0, new_optimizer_updates=0)
                c.write(c.PUBLIC / "EVALUATION_MATRIX_COMPLETE.json", completion)
                publish("COMPLETE", fits, 210, 210, seal_sha=seal_sha)
                return 0
            names = ({"__seal_source__"} if phase == "SEAL_SOURCE" else
                     set(units) - (sources if phase == "SOURCE_REPLAY" else targets))
            active = {(entry["identity"]["kind"], entry["identity"]["name"])
                      for entry in running.values()}
            pending = [name for name in (["__seal_source__"] if phase == "SEAL_SOURCE" else units)
                       if name in names and (phase, name) not in active]
            exhausted = [name for name in pending if failures.get(phase + "/" + name, 0) >= args.max_attempts]
            pending = [name for name in pending if name not in exhausted]
            if exhausted and not pending and not running:
                publish("RESUMABLE_FAILURE", fits, len(sources), len(targets), seal_sha=seal_sha,
                        reason="RETRY_LIMIT_" + ",".join(exhausted))
                return 1
            if phase == "SEAL_SOURCE":
                if pending and not running:
                    launch(phase, None, None)
            elif pending and not any(entry["identity"].get("gpu") is None for entry in running.values()):
                snapshot = gpu_snapshot()
                last_snapshot = {gpu: dict(row) for gpu, row in snapshot.items()}
                slots = eligible_slots(snapshot, running, args.gpus, args.jobs_per_gpu)
                for gpu in slots:
                    if not pending or snapshot[gpu]["free_mib"] < MINIMUM_FREE_MIB:
                        continue
                    launch(phase, units[pending.pop(0)], gpu)
                    snapshot[gpu]["free_mib"] -= LAUNCH_RESERVATION_MIB
            publish(phase, fits, len(sources), len(targets), seal_sha=seal_sha)
            gc.collect()
            time.sleep(args.poll_seconds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--jobs-per-gpu", type=int, default=1)
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--backend-site", type=Path)
    parser.add_argument("--reset-retries", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        result = self_test()
        if args.self_test_output:
            c.write(args.self_test_output, result)
        print("FINALIZER_SYNTHETIC_ACCEPTANCE", result, flush=True)
        return
    if (not args.gpus or len(set(args.gpus)) != len(args.gpus)
            or min(args.gpus) < 0 or args.jobs_per_gpu <= 0
            or args.poll_seconds <= 0 or args.max_attempts <= 0):
        parser.error("registered GPU list and positive scheduling limits are required")
    try:
        code = run(args)
    except BaseException as error:
        c.write(c.PRIVATE / "finalization" / "incidents" / (str(time.time_ns()) + ".json"),
                dict(status="RESUMABLE_FAILURE", error_type=type(error).__name__,
                     message=str(error), training_jobs_launched=0, new_optimizer_updates=0,
                     running_evaluators_left_for_exact_identity_adoption=True))
        public = c.PUBLIC / "FINALIZE_PROGRESS.json"
        failure = c.read(public) if public.exists() else {}
        failure.update(status="RESUMABLE_FAILURE", reason=type(error).__name__, unix=time.time(),
                       training_jobs_launched=0, new_optimizer_updates=0,
                       running_evaluators_left_for_exact_identity_adoption=True)
        c.write(public, failure)
        raise
    raise SystemExit(code)


if __name__ == "__main__":
    main()
