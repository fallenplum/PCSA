"""Private bounded source scheduler for either registered execution stage."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


PACKAGE = "scripts.viq10lodo_source_adaptation"
TRAIN_MODULE = PACKAGE + ".run_unit"
EVAL_MODULE = PACKAGE + ".evaluate"
PACKAGES = {
    "scripts.viq10lodo_source_adaptation": (120, "ALL_120_SOURCE_SELECTED"),
    "scripts.viq10lodo_time_batched_v2": (30, "ALL_30_TIME_V2_SOURCE_SELECTED"),
}
GIB = 1024 ** 3
MIN_GPU = 5 * GIB
MIN_HOST = 12 * GIB
MIN_DISK = 6 * GIB


def require(condition, message):
    if not condition:
        raise ValueError(message)


def configure_package(package):
    global PACKAGE, TRAIN_MODULE, EVAL_MODULE
    require(package in PACKAGES, "REGISTERED_RUNTIME_PACKAGE_REQUIRED")
    PACKAGE = package
    TRAIN_MODULE, EVAL_MODULE = package + ".run_unit", package + ".evaluate"


def held_completion_status(units, sources, held_arms, running_count, package):
    """Certify only this manager's nonheld scope, without creating a full seal."""
    if not held_arms or running_count:
        return None
    nonheld = {name for name, unit in units.items() if unit["arm"] not in held_arms}
    if not nonheld or not nonheld <= sources:
        return None
    if (package == "scripts.viq10lodo_source_adaptation" and len(units) == 120
            and len(nonheld) == 90 and held_arms == {"TimeMixerPP-VIQ"}):
        return "V1_90_SOURCE_CERTIFIED_TIME_REPLACEMENT_SEPARATE"
    return "NONHELD_" + str(len(nonheld)) + "_SOURCE_CERTIFIED_HELD_" + str(len(units) - len(nonheld)) + "_SEPARATE"


def argument(command, flag):
    positions = [index for index, value in enumerate(command) if value == flag]
    return command[positions[0] + 1] if len(positions) == 1 and positions[0] + 1 < len(command) else None


def parse_invocation(command, units):
    if command.count("-m") != 1:
        return None
    position = command.index("-m")
    if position not in (1, 2) or (position == 2 and command[1] != "-u"):
        return None
    module = argument(command, "-m")
    if module == TRAIN_MODULE:
        name = argument(command, "--name")
        return ("TRAIN", units[name]) if name in units else None
    if module != EVAL_MODULE:
        return None
    if "--seal-source" in command:
        return ("SEAL", None) if "--source-only" not in command else None
    if "--source-only" not in command:
        return None
    coordinates = tuple(argument(command, flag) for flag in ("--arm", "--fold", "--seed"))
    for unit in units.values():
        if coordinates == (unit["arm"], unit["fold"], str(unit["seed"])):
            return "SOURCE", unit
    return None


def process_stat(path):
    fields = (path / "stat").read_text().rsplit(") ", 1)[1].split()
    return fields[0], int(fields[19])


def process_cwd(path):
    return (path / "cwd").resolve(strict=True)


def process_identity(pid, project, units, proc_root=Path("/proc")):
    path = proc_root / str(pid)
    try:
        state, birth = process_stat(path)
        if state in ("Z", "X") or process_cwd(path) != project.resolve():
            return None
        command = [part.decode("utf-8", "surrogateescape") for part in (path / "cmdline").read_bytes().split(b"\0") if part]
        parsed = parse_invocation(command, units)
        if parsed is None:
            return None
        kind, unit = parsed
        environment = dict(part.split(b"=", 1) for part in (path / "environ").read_bytes().split(b"\0") if b"=" in part)
        visible = environment.get(b"CUDA_VISIBLE_DEVICES", b"").decode("ascii")
        if kind != "SEAL" and (not visible.isdecimal() or int(visible) not in range(8)):
            return None
        final_state, final_birth = process_stat(path)
        if final_state in ("Z", "X") or final_birth != birth:
            return None
        return dict(pid=int(pid), start_ticks=birth, kind=kind, unit=unit,
                    name=unit["name"] if unit else "__seal_source__", gpu=int(visible) if visible.isdecimal() else None)
    except (OSError, ValueError, IndexError, UnicodeError):
        return None


def scan_processes(project, units, proc_root=Path("/proc")):
    return [identity for path in proc_root.iterdir() if path.name.isdecimal()
            for identity in [process_identity(int(path.name), project, units, proc_root)] if identity is not None]


def gpu_snapshot():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu",
                             "--format=csv,noheader,nounits"], check=True, text=True, capture_output=True)
    rows = {int(row[0]): dict(uuid=row[1].strip(), free_bytes=int(row[2]) * 1024 ** 2,
                              utilization=int(row[3]), compute_processes=0, compute_pids=[])
            for row in csv.reader(result.stdout.splitlines())}
    owners = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                             "--format=csv,noheader,nounits"], check=True, text=True, capture_output=True)
    uuid_to_gpu = {row["uuid"]: gpu for gpu, row in rows.items()}
    seen = set()
    for row in csv.reader(owners.stdout.splitlines()):
        if len(row) == 2 and row[0].strip() in uuid_to_gpu and row[1].strip().isdecimal():
            key = (uuid_to_gpu[row[0].strip()], int(row[1]))
            if key not in seen:
                rows[key[0]]["compute_processes"] += 1
                rows[key[0]]["compute_pids"].append(key[1])
                seen.add(key)
    return rows


def host_available():
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(fields["MemAvailable"].split()[0]) * 1024


def eligible(gpu, own_count, required_gpu, host_free, disk_free, time_mixer_count, arm,
             time_mixer_limit=4, workers_per_gpu=2):
    return (own_count < workers_per_gpu
            and gpu["free_bytes"] >= max(MIN_GPU, required_gpu)
            and host_free >= MIN_HOST and disk_free >= MIN_DISK
            and (arm != "TimeMixerPP-VIQ" or time_mixer_count < time_mixer_limit))


def round_robin_slots(gpus, workers_per_gpu=2):
    return [(gpu, slot) for slot in range(workers_per_gpu) for gpu in gpus]


def environment(args, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               TMPDIR=str(args.tmpdir), TMP=str(args.tmpdir), TEMP=str(args.tmpdir))
    env["PYTHONPATH"] = os.pathsep.join((str(args.backend_site), str(args.backend_site.parent / "extension"),
                                          str(args.project), env.get("PYTHONPATH", "")))
    return env


def run(args):
    configure_package(args.package)
    registered_count, source_seal_status = PACKAGES[args.package]
    completion_status = "ALL" + str(registered_count) + "_SOURCE_SEALED"
    args.project = args.project.resolve()
    args.backend_site = args.backend_site.resolve()
    args.tmpdir = args.tmpdir.resolve()
    args.tmpdir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.project))
    c = importlib.import_module(PACKAGE + ".common")
    require(c.ROOT.resolve() == args.project and len(c.units()) == registered_count,
            "EXACT_PROJECT_AND_REGISTERED_STAGE_UNITS_REQUIRED")
    c.verify_lock()
    lock_sha = c.sha(c.lock_path())
    extension = list((args.backend_site.parent / "extension").glob("selective_scan_cuda*.so"))
    interface = args.backend_site / "mamba_ssm/ops/selective_scan_interface.py"
    require(interface.is_file() and len(extension) == 1, "REGISTERED_NATIVE_CUDA_SITE_AND_EXTENSION_REQUIRED")
    backend_sha = {"interface": c.sha(interface), "extension": c.sha(extension[0])}
    units = {unit["name"]: unit for unit in c.units()}
    runtime = c.PRIVATE / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    live_path = runtime / "LIVE.json"
    prior = c.read(live_path) if live_path.is_file() else {}
    failures, conflicts = dict(prior.get("failures", {})), dict(prior.get("lock_conflicts", {}))
    incident_counts, conflict_counts = Counter(), Counter()
    for path in (runtime / "incidents").glob("*.json"):
        record = c.read(path)
        identity = record["identity"]
        key = identity["kind"] + "/" + identity["name"]
        (conflict_counts if record.get("lock_conflict") else incident_counts)[key] += 1
    for key, count in incident_counts.items():
        failures[key] = max(failures.get(key, 0), count)
    for key, count in conflict_counts.items():
        conflicts[key] = max(conflicts.get(key, 0), count)
    running = {}
    evaluator_sha = c.sha(c.ROOT / "scripts/viq10lodo_source_adaptation/evaluate.py")
    execution_adapter_sha = (c.sha(c.ROOT / "scripts/viq10lodo_time_batched_v2/evaluate.py")
                             if args.package == "scripts.viq10lodo_time_batched_v2" else None)
    peaks = {}
    for arm in c.ARMS:
        observed = []
        acceptance_path = c.PUBLIC / "acceptance" / (arm + ".json")
        if acceptance_path.is_file():
            acceptance = c.read(acceptance_path)
            observed.extend(acceptance.get(key, 0) for key in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes"))
        probe_path = c.PUBLIC / "SOURCE_PROBE.json"
        if args.package == "scripts.viq10lodo_time_batched_v2" and probe_path.is_file():
            probe = c.read(probe_path)
            require(probe.get("status") == "PASS_SOURCE_ONLY_DISCARDED_UPDATE", "TIME_V2_SOURCE_PROBE_REQUIRED")
            observed.extend(probe.get(key, 0) for key in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes"))
        for unit in units.values():
            if unit["arm"] == arm:
                old, _ = c.original_fit(unit)
                observed.extend(old.get(key, 0) for key in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes"))
        peak = max(observed, default=0)
        peaks[arm] = dict(observed_peak_bytes=peak, required_gpu_bytes=max(MIN_GPU, peak + 2 * GIB) if peak else 14 * GIB,
                          basis="acceptance_and_prior_same_architecture_source_peak" if peak else "conservative_fallback_no_recorded_peak")

    def done(kind, unit):
        if kind == "SEAL":
            path = c.PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json"
            return path.is_file() and c.read(path).get("status") == source_seal_status
        name = unit["name"]
        fit_path = c.PUBLIC / "fits" / (name + ".json")
        if not fit_path.is_file():
            return False
        fit = c.read(fit_path)
        require(fit.get("status") == "COMPLETE" and fit.get("unit") == unit
                and fit.get("lock_sha256") == lock_sha and fit.get("target_scored") is False,
                "EXISTING_FORMAL_FIT_IDENTITY_CHANGED_" + name)
        if kind == "TRAIN":
            return True
        path = c.PUBLIC / "source_replay_receipts" / (name + ".json")
        if not path.is_file():
            return False
        replay = c.read(path)
        return (replay.get("status") == "COMPLETE_SOURCE_ONLY" and replay.get("unit") == unit
                and replay.get("evaluator_sha256") == evaluator_sha and replay.get("lock_sha256") == lock_sha
                and (execution_adapter_sha is None or replay.get("execution_adapter_sha256") == execution_adapter_sha)
                and replay.get("fit_receipt_sha256") == c.sha(fit_path))

    def incident(identity, code, event):
        key = identity["kind"] + "/" + identity["name"]
        log = identity.get("log")
        tail = Path(log).read_text(errors="replace")[-32768:] if log and Path(log).is_file() else ""
        lock_busy = "BlockingIOError" in tail and "flock" in tail
        if lock_busy:
            conflicts[key] = conflicts.get(key, 0) + 1
        else:
            failures[key] = failures.get(key, 0) + 1
        c.write(runtime / "incidents" / (str(time.time_ns()) + ".json"),
                dict(identity=identity, exit_code=code, event=event, lock_conflict=lock_busy,
                     failures=failures.get(key, 0), maximum_automatic_recoveries=2,
                     model_initializations=0 if lock_busy else None, optimizer_updates=0 if lock_busy else None))

    def launch(kind, unit, gpu):
        name = unit["name"] if unit else "__seal_source__"
        command = [sys.executable, "-u", "-m", TRAIN_MODULE if kind == "TRAIN" else EVAL_MODULE]
        if kind == "TRAIN":
            command += ["--name", name]
        elif kind == "SOURCE":
            command += ["--arm", unit["arm"], "--fold", unit["fold"], "--seed", str(unit["seed"]), "--source-only"]
        else:
            command += ["--seal-source"]
        log = runtime / "logs" / (name + "__" + kind + "__" + str(time.time_ns()) + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("a", buffering=1)
        process = subprocess.Popen(command, cwd=c.ROOT, env=environment(args, gpu), stdout=handle, stderr=subprocess.STDOUT)
        try:
            birth = process_stat(Path("/proc") / str(process.pid))[1]
        except OSError:
            birth = None
        running[process.pid] = dict(process=process, handle=handle, identity=dict(pid=process.pid,
            start_ticks=birth, kind=kind, unit=unit, name=name, gpu=gpu, log=str(log)))

    with c.process_lock(runtime / "controller.lock"):
        while True:
            require(c.sha(interface) == backend_sha["interface"] and c.sha(extension[0]) == backend_sha["extension"],
                    "REGISTERED_BACKEND_CHANGED_DURING_RUNTIME")
            c.verify_lock()
            for pid, entry in list(running.items()):
                identity = entry["identity"]
                if entry["process"] is not None:
                    code = entry["process"].poll()
                    if code is None:
                        continue
                else:
                    current = process_identity(pid, c.ROOT, units)
                    if current is not None and current["start_ticks"] == identity["start_ticks"]:
                        continue
                    code = 0 if done(identity["kind"], identity["unit"]) else 1
                if entry["handle"] is not None:
                    entry["handle"].close()
                if code or not done(identity["kind"], identity["unit"]):
                    incident(identity, code, "EXIT_WITHOUT_CERTIFIED_COMPLETION")
                del running[pid]
            for identity in scan_processes(c.ROOT, units):
                if identity["pid"] not in running:
                    identity["log"] = None
                    try:
                        output = (Path("/proc") / str(identity["pid"]) / "fd/1").resolve(strict=True)
                        if output.is_relative_to(c.PRIVATE.resolve()):
                            identity["log"] = str(output)
                    except OSError:
                        pass
                    running[identity["pid"]] = dict(process=None, handle=None, identity=identity)
                    c.write(runtime / "adoptions" / (str(time.time_ns()) + ".json"), identity)
                elif running[identity["pid"]]["identity"]["start_ticks"] is None:
                    running[identity["pid"]]["identity"]["start_ticks"] = identity["start_ticks"]
            fits = {name for name, unit in units.items() if done("TRAIN", unit)}
            sources = {name for name, unit in units.items() if name in fits and done("SOURCE", unit)}
            hold_path = runtime / "HOLD_ARMS.json"
            held_arms = set(c.read(hold_path)["arms"]) if hold_path.is_file() else set()
            require(held_arms <= {unit["arm"] for unit in units.values()}, "UNREGISTERED_RUNTIME_HOLD_ARM")
            nonheld_names = {name for name, unit in units.items() if unit["arm"] not in held_arms}
            hold_status = held_completion_status(units, sources, held_arms, len(running), args.package)
            if hold_status is not None:
                status = hold_status
            elif len(sources) == registered_count and done("SEAL", None) and not running:
                status = completion_status
            else:
                status = "RUNNING_SOURCE_ONLY"
            identities = [entry["identity"] for entry in running.values()]
            c.write(live_path, dict(status=status, running=identities, failures=failures,
                lock_conflicts=conflicts, fits_complete=len(fits), source_replays_complete=len(sources),
                lock_sha256=lock_sha, backend_sha256=backend_sha, resource_envelopes=peaks, unix=time.time(),
                target_jobs_launched=0, maximum_automatic_recoveries=2, time_mixer_limit=args.time_mixer_limit,
                execution_package=args.package, registered_units=registered_count,
                held_arms=sorted(held_arms), nonheld_registered_units=len(nonheld_names),
                nonheld_source_replays_complete=len(nonheld_names & sources),
                workers_per_gpu=args.workers_per_gpu,
                controller_code_sha256=c.sha(Path(__file__))))
            c.write(c.PUBLIC / "RUNTIME_PROGRESS.json", dict(status=status, fits_complete=len(fits),
                source_replays_complete=len(sources), registered_units=registered_count, execution_package=args.package,
                held_arms=sorted(held_arms), nonheld_registered_units=len(nonheld_names),
                nonheld_source_replays_complete=len(nonheld_names & sources),
                workers_per_gpu=args.workers_per_gpu, running_train=sum(row["kind"] == "TRAIN" for row in identities),
                running_source_replays=sum(row["kind"] == "SOURCE" for row in identities),
                failures=sum(failures.values()), lock_conflicts=sum(conflicts.values()), target_jobs_launched=0, unix=time.time()))
            if status == completion_status or hold_status is not None:
                return 0
            active_names = {row["name"] for row in identities}
            train_ready, source_ready = [], []
            for name, unit in units.items():
                if name in active_names or unit["arm"] in held_arms:
                    continue
                kind = "TRAIN" if name not in fits else "SOURCE"
                if kind == "SOURCE" and (args.no_source_replay or name in sources):
                    continue
                if failures.get(kind + "/" + name, 0) >= 3:
                    continue
                acceptance = c.PUBLIC / "acceptance" / (unit["arm"] + ".json")
                if not acceptance.is_file() or c.read(acceptance).get("status") != "PASS":
                    continue
                (train_ready if kind == "TRAIN" else source_ready).append((kind, unit))
            ready = train_ready + source_ready
            if len(sources) == registered_count and not any(row["kind"] == "SEAL" for row in identities):
                if failures.get("SEAL/__seal_source__", 0) < 3:
                    launch("SEAL", None, None)
            snapshot = gpu_snapshot()
            own = Counter(row["gpu"] for row in identities if row["gpu"] is not None)
            for gpu, row in snapshot.items():
                row["compute_processes"] = len(set(row["compute_pids"]) |
                    {identity["pid"] for identity in identities if identity["gpu"] == gpu})
            mixer_count = sum(row["unit"] is not None and row["unit"]["arm"] == "TimeMixerPP-VIQ" for row in identities)
            host_free = host_available()
            disk_free = min(shutil.disk_usage(c.PRIVATE).free, shutil.disk_usage(args.tmpdir).free)
            gpu_order = sorted(args.gpus, key=lambda gpu: (own[gpu], snapshot.get(gpu, {}).get("utilization", 100), args.gpus.index(gpu)))
            for gpu, slot in round_robin_slots(gpu_order, args.workers_per_gpu):
                if not ready or gpu not in snapshot or own[gpu] > slot:
                    continue
                item = next(((kind, unit) for kind, unit in ready if eligible(snapshot[gpu], own[gpu],
                    peaks[unit["arm"]]["required_gpu_bytes"], host_free, disk_free, mixer_count, unit["arm"],
                    args.time_mixer_limit, args.workers_per_gpu)), None)
                if item is None:
                    continue
                kind, unit = item
                ready.remove(item)
                launch(kind, unit, gpu)
                own[gpu] += 1
                snapshot[gpu]["compute_processes"] += 1
                snapshot[gpu]["free_bytes"] -= peaks[unit["arm"]]["required_gpu_bytes"]
                host_free -= 4 * GIB
                disk_free -= GIB if kind == "TRAIN" else GIB // 4
                mixer_count += unit["arm"] == "TimeMixerPP-VIQ"
            nonheld_failures = {key: count for key, count in failures.items()
                                if key.partition("/")[2] in nonheld_names
                                or (not held_arms and key == "SEAL/__seal_source__")}
            if not running and not ready and len(sources) < registered_count and nonheld_failures:
                c.write(runtime / "BOUNDED_FAILURE_STOP.json", dict(status="BOUNDED_RECOVERY_EXHAUSTED", failures=failures,
                        nonheld_failures=nonheld_failures, held_arms=sorted(held_arms),
                        fits_complete=len(fits), source_replays_complete=len(sources), target_jobs_launched=0))
                return 1
            time.sleep(args.poll_seconds)


def self_test():
    unit = dict(name="synthetic", arm="TimeMixerPP-VIQ", fold="HUST", seed=31415)
    registry = {unit["name"]: unit}
    train = ["python", "-u", "-m", TRAIN_MODULE, "--name", "synthetic"]
    require(parse_invocation(train, registry) == ("TRAIN", unit), "EXACT_TRAIN_MODULE_TEST")
    require(parse_invocation([*train, "--name", "synthetic"], registry) is None, "DUPLICATE_NAME_TEST")
    require(parse_invocation([value.replace(TRAIN_MODULE, TRAIN_MODULE + "_other") for value in train], registry) is None,
            "PARTIAL_MODULE_REJECT_TEST")
    source = ["python", "-m", EVAL_MODULE, "--arm", unit["arm"], "--fold", "HUST", "--seed", "31415", "--source-only"]
    require(parse_invocation(source, registry) == ("SOURCE", unit), "SOURCE_ONLY_IDENTITY_TEST")
    require(parse_invocation(source[:-1], registry) is None, "TARGET_NOT_AUTOMATIC_TEST")
    gpu = dict(free_bytes=30 * GIB, compute_processes=0)
    require(eligible(gpu, 0, 8 * GIB, 32 * GIB, 20 * GIB, 0, unit["arm"]), "ELIGIBLE_TEST")
    require(eligible(dict(gpu, compute_processes=3), 0, 8 * GIB, 32 * GIB, 20 * GIB, 0, unit["arm"]),
            "EXTERNAL_CONTEXTS_DO_NOT_REPLACE_FREE_MEMORY_CHECK_TEST")
    require(not eligible(gpu, 2, 8 * GIB, 32 * GIB, 20 * GIB, 0, unit["arm"]), "ADOPT_OVER_CAP_TEST")
    require(not eligible(gpu, 0, 8 * GIB, 32 * GIB, 20 * GIB, 4, unit["arm"]), "GLOBAL_TIME_MIXER_CAP_TEST")
    require(eligible(gpu, 0, 8 * GIB, 32 * GIB, 20 * GIB, 4, unit["arm"], 8)
            and not eligible(gpu, 0, 8 * GIB, 32 * GIB, 20 * GIB, 8, unit["arm"], 8), "EXPLICIT_TIME_MIXER8_CAP_TEST")
    require(round_robin_slots(list(range(8)))[:8] == [(gpu, 0) for gpu in range(8)], "ALL_GPU_FIRST_SLOT_BEFORE_SECOND_TEST")
    require(round_robin_slots(list(range(8)), 1) == [(gpu, 0) for gpu in range(8)], "ONE_WORKER_PER_GPU_SLOT_TEST")
    require(not eligible(gpu, 1, 8 * GIB, 32 * GIB, 20 * GIB, 0, unit["arm"], 8, 1),
            "ONE_WORKER_PER_GPU_CAP_TEST")
    require(eligible(dict(gpu, compute_processes=20), 0, 8 * GIB, 32 * GIB, 20 * GIB, 0, unit["arm"], 8, 1),
            "OTHER_STAGE_CONTEXTS_DO_NOT_CONSUME_THIS_STAGE_SLOT_TEST")
    require(not eligible(gpu, 0, 8 * GIB, 11 * GIB, 20 * GIB, 0, unit["arm"]), "HOST_FLOOR_TEST")
    require(not eligible(gpu, 0, 8 * GIB, 32 * GIB, 5 * GIB, 0, unit["arm"]), "DISK_FLOOR_TEST")
    full_registry = {str(index): dict(arm="TimeMixerPP-VIQ" if index >= 90 else "CPMLP-VIQ") for index in range(120)}
    nonheld_sources = {str(index) for index in range(90)}
    require(held_completion_status(full_registry, nonheld_sources, {"TimeMixerPP-VIQ"}, 0,
                "scripts.viq10lodo_source_adaptation") == "V1_90_SOURCE_CERTIFIED_TIME_REPLACEMENT_SEPARATE",
            "NONHELD90_COMPLETION_WITHOUT_V1_120_SEAL_TEST")
    require(held_completion_status(full_registry, nonheld_sources - {"0"}, {"TimeMixerPP-VIQ"}, 0,
                "scripts.viq10lodo_source_adaptation") is None, "MISSING_NONHELD_SOURCE_CANNOT_COMPLETE_TEST")
    require(held_completion_status(full_registry, nonheld_sources, {"TimeMixerPP-VIQ"}, 1,
                "scripts.viq10lodo_source_adaptation") is None, "RUNNING_WORKER_PREVENTS_HELD_COMPLETION_TEST")
    require(held_completion_status(registry, {unit["name"]}, set(), 0,
                "scripts.viq10lodo_time_batched_v2") is None, "NO_HOLD_STILL_REQUIRES_ORIGINAL_ALL30_SEAL_TEST")
    require(held_completion_status(registry, set(), {"TimeMixerPP-VIQ"}, 0,
                "scripts.viq10lodo_time_batched_v2") is None, "ALL_HELD_VACUOUS_COMPLETION_REJECTED_TEST")
    original_cwd = globals()["process_cwd"]
    with tempfile.TemporaryDirectory(prefix="controller_proc_", dir=Path(__file__).parent) as temporary:
        project, proc = Path(temporary) / "project", Path(temporary) / "proc"
        project.mkdir()
        child = proc / "103"
        child.mkdir(parents=True)
        stat_fields = ["S"] + ["0"] * 19
        stat_fields[19] = "321"
        (child / "stat").write_text("103 (python) " + " ".join(stat_fields))
        (child / "cmdline").write_bytes(b"\0".join(value.encode() for value in train) + b"\0")
        (child / "environ").write_bytes(b"CUDA_VISIBLE_DEVICES=5\0")
        globals()["process_cwd"] = lambda path: project.resolve()
        try:
            identity = process_identity(103, project, registry, proc)
            require(identity is not None and identity["gpu"] == 5 and identity["start_ticks"] == 321,
                    "EXACT_PID_BIRTH_AND_CWD_ADOPTION_TEST")
            globals()["process_cwd"] = lambda path: project.parent.resolve()
            require(process_identity(103, project, registry, proc) is None, "DIFFERENT_CWD_REJECT_TEST")
        finally:
            globals()["process_cwd"] = original_cwd
    return dict(status="PASS", checks=23, execution_package=PACKAGE,
                registered_units=PACKAGES[PACKAGE][0], real_processes_launched=0, optimizer_updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--backend-site", type=Path)
    parser.add_argument("--tmpdir", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--time-mixer-limit", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--package", choices=tuple(PACKAGES), default=PACKAGE)
    parser.add_argument("--workers-per-gpu", type=int, choices=(1, 2), default=2)
    parser.add_argument("--no-source-replay", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    configure_package(args.package)
    if args.self_test:
        print(json.dumps(self_test()))
        return
    require(args.project is not None and args.backend_site is not None and args.tmpdir is not None
            and args.poll_seconds > 0 and len(set(args.gpus)) == len(args.gpus)
            and all(gpu in range(8) for gpu in args.gpus), "EXPLICIT_RUNTIME_PATHS_AND_DISTINCT_GPUS_REQUIRED")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
