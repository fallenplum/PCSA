"""Independent bounded GPU scheduler for all 176 zero-update strict replays.

This manager launches only target_backend_replay.py. Foreign processes and the
original training/evaluation controller are never signalled or modified.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
STAGE = "viq_only_10lodo_srsr_head_anchor_v1"
WORKER = HERE / "target_backend_replay.py"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".incoming")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@contextmanager
def manager_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def gpu_memory():
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"
    ], text=True, timeout=10)
    return {int(row.split(",")[0]): int(row.split(",")[1])
            for row in output.strip().splitlines() if row.strip()}


def choose_gpu(free_mib, active, *, per_gpu=1, min_free_mib=2560):
    occupied = {}
    for row in active.values():
        gpu = row["gpu"]
        occupied[gpu] = occupied.get(gpu, 0) + 1
    candidates = [gpu for gpu, free in free_mib.items()
                  if occupied.get(gpu, 0) < per_gpu
                  and free >= min_free_mib * (occupied.get(gpu, 0) + 1)]
    return max(candidates, key=lambda gpu: (free_mib[gpu], -gpu)) if candidates else None


def process_matches(pid, name):
    try:
        arguments = Path("/proc") / str(int(pid)) / "cmdline"
        values = arguments.read_bytes().split(bytes([0]))
        return str(WORKER).encode() in values and b"--name" in values and name.encode() in values
    except (OSError, ValueError):
        return False


class ReplayManager:
    def __init__(self, root, *, workers=8, per_gpu=1, min_free_mib=2560,
                 max_attempts=2, poll_seconds=2, stop_file=None):
        if not 1 <= workers <= 8 or per_gpu not in (1, 2) or not 0 < poll_seconds <= 3:
            raise ValueError("BOUNDED_INFERENCE_CONCURRENCY_REQUIRED")
        if min_free_mib < 2560 or max_attempts < 1:
            raise ValueError("REGISTERED_MINIMUM_MEMORY_AND_POSITIVE_ATTEMPT_LIMIT_REQUIRED")
        self.root = Path(root).resolve()
        self.public = self.root / "results" / STAGE
        self.private = self.root / ".cache" / STAGE
        self.folder = self.private / "target_backend_replay"
        self.state_path = self.folder / "MANAGER_STATE.json"
        self.stop_file = Path(stop_file) if stop_file else self.folder / "STOP_BACKEND_REPLAY"
        self.workers, self.per_gpu, self.min_free_mib = workers, per_gpu, min_free_mib
        self.max_attempts, self.poll_seconds = max_attempts, poll_seconds
        specification = importlib.util.spec_from_file_location("_strict_backend_replay_policy", WORKER)
        policy_module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(policy_module)
        self.policy_sha = policy_module.POLICY_SHA
        self.worker_sha = sha(WORKER)
        self.active = {}

    def valid_receipt(self, unit):
        path = self.folder / unit["name"] / "equivalence_receipt.json"
        if not path.exists():
            return None
        result = read(path)
        original_path = self.public / "evaluation_receipts" / (unit["name"] + ".json")
        original = read(original_path)
        strict = self.folder / unit["name"] / "strict.npz"
        selected = self.private / "fits" / unit["name"] / "selected.pt"
        checks = (
            result.get("status") == "COMPLETE_TARGET_BACKEND_REPLAY",
            result.get("unit") == unit,
            result.get("policy_sha256") == self.policy_sha,
            result.get("code_sha256") == self.worker_sha,
            result.get("original_target_receipt_sha256") == sha(original_path),
            result.get("source_selection_seal_sha256") == self.seal_sha,
            result.get("original_target_archive_sha256") == original["outputs"]["target"]["archive_sha256"],
            result.get("original_target_archive_sha256") == sha(
                self.private / "evaluations" / unit["name"] / "target.npz"),
            result.get("selected_checkpoint_sha256") == original["selected_checkpoint_sha256"] == sha(selected),
            result.get("strict_archive_sha256") == sha(strict),
            result.get("new_optimizer_updates") == 0,
            result.get("target_used_for_selection") is False,
        )
        if not all(checks):
            raise ValueError("BACKEND_REPLAY_RESUME_RECEIPT_IDENTITY_CHANGED_" + unit["name"])
        return result

    def _persist(self):
        self.state["active"] = {name: {key: value for key, value in row.items()
                                         if key not in ("process", "stream")}
                                for name, row in self.active.items()}
        self.state["completed"] = sum(row["status"] == "COMPLETE" for row in self.state["units"].values())
        self.state["unix"] = time.time()
        save(self.state_path, self.state)

    def _launch(self, unit, gpu):
        row = self.state["units"][unit["name"]]
        attempt = len(row["attempts"]) + 1
        log = self.folder / unit["name"] / ("attempt_" + str(attempt).zfill(3) + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        stream = log.open("ab", buffering=0)
        environment = dict(os.environ)
        environment.update(CUDA_VISIBLE_DEVICES=str(gpu), PCSA_PROJECT_ROOT=str(self.root),
                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                           NUMEXPR_NUM_THREADS="2", PYTHONUNBUFFERED="1",
                           PYTHONPATH=str(self.root) + os.pathsep + environment.get("PYTHONPATH", ""))
        began = time.time()
        record = dict(attempt=attempt, gpu=gpu, began_unix=began, log=str(log.relative_to(self.private)))
        try:
            process = subprocess.Popen([sys.executable, str(WORKER), "--name", unit["name"]],
                cwd=self.root, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        except Exception as error:
            stream.close()
            record.update(status="FAILED_TO_START", exception_type=type(error).__name__, message=str(error))
            row["attempts"].append(record)
            row["status"] = "PENDING" if attempt < self.max_attempts else "FAILED"
            return
        record.update(pid=process.pid, status="RUNNING")
        row["attempts"].append(record)
        row["status"] = "RUNNING"
        self.active[unit["name"]] = dict(process=process, stream=stream, pid=process.pid,
                                       gpu=gpu, attempt=attempt, began_unix=began)
        print("BACKEND_REPLAY_STARTED", unit["name"], gpu, process.pid, flush=True)

    def _collect(self, units):
        by_name = {unit["name"]: unit for unit in units}
        for name, active in list(self.active.items()):
            process = active.get("process")
            if process is not None:
                code = process.poll()
                if code is None:
                    continue
            else:
                if process_matches(active["pid"], name):
                    continue
                code = None
            if active.get("stream") is not None:
                active["stream"].close()
            del self.active[name]
            row = self.state["units"][name]
            attempt = row["attempts"][-1]
            attempt.update(returncode=code, ended_unix=time.time())
            try:
                result = self.valid_receipt(by_name[name])
                if result is None:
                    raise ValueError("WORKER_EXITED_WITHOUT_VALID_EQUIVALENCE_RECEIPT")
                row.update(status="COMPLETE", receipt_sha256=sha(
                    self.folder / name / "equivalence_receipt.json"),
                    bitwise_equal=result["all_prediction_arrays_bitwise_equal"])
                attempt["status"] = "COMPLETE"
            except Exception as error:
                attempt.update(status="FAILED", exception_type=type(error).__name__, message=str(error))
                row["status"] = "PENDING" if len(row["attempts"]) < self.max_attempts else "FAILED"
                row["retry_after_unix"] = time.time() + self.poll_seconds
            self._persist()

    def run(self):
        with manager_lock(self.folder / "MANAGER.lock"):
            units = read(self.root / "configs" / STAGE / "SPEC.json")["new_units"]
            if len(units) != 176 or len({unit["name"] for unit in units}) != 176:
                raise ValueError("EXACT_FROZEN_176_NEW_UNITS_REQUIRED")
            seal_path = self.public / "SOURCE_SELECTIONS_SEALED.json"
            seal = read(seal_path)
            if (seal.get("status") != "ALL_176_SOURCE_SELECTIONS_AND_REPLAYS_SEALED"
                    or seal.get("target_used_for_selection") is not False):
                raise ValueError("COMPLETE_SOURCE_ONLY_SEAL_REQUIRED")
            self.seal_sha = sha(seal_path)
            self.state = read(self.state_path) if self.state_path.exists() else dict(units={}, incidents=[], active={})
            previous_active = self.state.get("active", {})
            self.state.update(status="STRICT_TARGET_BACKEND_REPLAY_RUNNING", policy_sha256=self.policy_sha,
                worker_code_sha256=self.worker_sha, workers=self.workers, per_gpu=self.per_gpu,
                min_free_mib=self.min_free_mib, max_attempts=self.max_attempts,
                source_selection_seal_sha256=self.seal_sha, zero_new_training=True)
            observed_reserved = []
            for unit in units:
                name = unit["name"]
                original = read(self.public / "evaluation_receipts" / (name + ".json"))
                if original.get("status") != "COMPLETE" or original.get("unit") != unit:
                    raise ValueError("ALL_ORIGINAL_TARGET_RECEIPTS_MUST_BE_COMPLETE")
                reserved = original.get("inference_cost", {}).get("cuda_peak_reserved_bytes")
                if isinstance(reserved, (int, float)) and math.isfinite(reserved) and reserved > 0:
                    observed_reserved.append(reserved)
                row = self.state["units"].setdefault(name, dict(status="PENDING", attempts=[]))
                result = self.valid_receipt(unit)
                if result is not None:
                    row.update(status="COMPLETE", bitwise_equal=result["all_prediction_arrays_bitwise_equal"])
                elif name in previous_active and process_matches(previous_active[name]["pid"], name):
                    self.active[name] = dict(previous_active[name], process=None, stream=None)
                    row["status"] = "RUNNING"
                elif row["status"] == "RUNNING":
                    row["attempts"][-1].update(status="FAILED_MANAGER_RECOVERY", ended_unix=time.time())
                    row["status"] = "PENDING" if len(row["attempts"]) < self.max_attempts else "FAILED"
            historical_peak_mib = math.ceil(max(observed_reserved, default=0) / (1024 * 1024))
            self.min_free_mib = max(self.min_free_mib, historical_peak_mib + 256)
            self.state.update(observed_original_peak_reserved_mib=historical_peak_mib,
                              effective_min_free_mib=self.min_free_mib,
                              memory_rule="max_registered_2560MiB_threshold_and_observed_peak_plus256MiB")
            self._persist()
            stopping = False
            while True:
                self._collect(units)
                stopping = stopping or self.stop_file.exists()
                if not stopping:
                    try:
                        free = gpu_memory()
                        for unit in units:
                            if len(self.active) >= self.workers:
                                break
                            row = self.state["units"][unit["name"]]
                            if row["status"] != "PENDING" or time.time() < row.get("retry_after_unix", 0):
                                continue
                            gpu = choose_gpu(free, self.active, per_gpu=self.per_gpu,
                                             min_free_mib=self.min_free_mib)
                            if gpu is None:
                                break
                            self._launch(unit, gpu)
                            self._persist()
                    except Exception as error:
                        self.state["incidents"].append(dict(phase="GPU_SCHEDULE", exception_type=type(error).__name__,
                                                             message=str(error), unix=time.time()))
                        self._persist()
                pending = any(row["status"] == "PENDING" for row in self.state["units"].values())
                if not self.active and (stopping or not pending):
                    complete = all(row["status"] == "COMPLETE" for row in self.state["units"].values())
                    self.state["status"] = ("ALL176_STRICT_TARGET_BACKEND_REPLAYS_COMPLETE" if complete else
                        "STOPPED_BACKEND_REPLAY" if stopping else "PARTIAL_BACKEND_REPLAY_WITH_FAILED_UNITS")
                    self._persist()
                    return self.state
                time.sleep(self.poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path(os.environ["PCSA_PROJECT_ROOT"]))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--per-gpu", type=int, choices=(1, 2), default=1)
    parser.add_argument("--min-free-mib", type=int, default=2560)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--poll-seconds", type=float, default=2)
    parser.add_argument("--stop-file", type=Path)
    arguments = parser.parse_args()
    state = ReplayManager(arguments.root, workers=arguments.workers, per_gpu=arguments.per_gpu,
        min_free_mib=arguments.min_free_mib, max_attempts=arguments.max_attempts,
        poll_seconds=arguments.poll_seconds, stop_file=arguments.stop_file).run()
    print(json.dumps(dict(status=state["status"], completed=state["completed"],
                         failures=sum(row["status"] == "FAILED" for row in state["units"].values())), indent=2))


if __name__ == "__main__":
    main()
