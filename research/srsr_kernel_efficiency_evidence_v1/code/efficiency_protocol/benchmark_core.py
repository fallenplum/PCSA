"""Portable, zero-training inference benchmark for the frozen PCSA models.

``args_factory(batch_size, device)`` returns a keyword-argument dictionary.
Its work is outside the GPU-resident forward timing. Optional
``e2e_callable(batch_size, device)`` performs the complete CPU-input to CPU-output
deployment call, including preprocessing, transfers and output interpolation.
Its result must be materialized before it returns.

Run each model in a separate process when comparing peak allocated memory.
CUDA process snapshots identify visible co-tenants but cannot prove that no
other workload ran between snapshots. All times are descriptive observations.
"""
from __future__ import annotations

import csv
import datetime as dt
import gc
import io
import os
import platform
import subprocess
import time
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch


def _percentiles(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "median_ms": float(np.median(array)),
        "p25_ms": float(np.percentile(array, 25)),
        "p75_ms": float(np.percentile(array, 75)),
        "p95_ms": float(np.percentile(array, 95)),
        "min_ms": float(array.min()),
        "max_ms": float(array.max()),
        "mean_ms": float(array.mean()),
        "samples_ms": array.tolist(),
    }


def _cuda_snapshot(gpu_uuid: Optional[str]) -> dict[str, Any]:
    """Read live compute-process state without changing any GPU process."""
    command = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=15, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        return {"status": "UNVERIFIED", "error": type(error).__name__,
                "unix": time.time(), "gpu_uuid": gpu_uuid, "processes": []}
    rows = []
    for parts in csv.reader(io.StringIO(result.stdout)):
        if len(parts) < 4:
            continue
        uuid, pid, name, memory = (part.strip() for part in parts[:4])
        if gpu_uuid is not None and uuid != gpu_uuid:
            continue
        try:
            process_id = int(pid)
        except ValueError:
            continue
        try:
            memory_mib = float(memory)
        except ValueError:
            memory_mib = None
        rows.append({"gpu_uuid": uuid, "pid": process_id,
                     "process_name": name, "used_gpu_memory_mib": memory_mib,
                     "self": process_id == os.getpid()})
    others = [row for row in rows if not row["self"]]
    if others:
        status = "SHARED_DEVICE"
    else:
        status = "NO_OTHER_COMPUTE_PROCESS_OBSERVED" if gpu_uuid else "UNVERIFIED_UUID"
    return {"status": status, "unix": time.time(), "gpu_uuid": gpu_uuid,
            "processes": rows, "other_compute_processes": others}


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parameter_storage(network: torch.nn.Module) -> dict[str, int]:
    """Count shared registered parameters/buffers once, independent of file size."""
    parameters = list(network.parameters())
    buffers = list(network.buffers())
    return {
        "total_parameters": sum(item.numel() for item in parameters),
        "trainable_parameters": sum(item.numel() for item in parameters if item.requires_grad),
        "parameter_bytes": sum(item.numel() * item.element_size() for item in parameters),
        "buffer_elements": sum(item.numel() for item in buffers),
        "buffer_bytes": sum(item.numel() * item.element_size() for item in buffers),
    }


def _validate_output(value: Any) -> None:
    if torch.is_tensor(value):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError("NONFINITE_BENCHMARK_OUTPUT")
    elif isinstance(value, Mapping):
        for child in value.values():
            _validate_output(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _validate_output(child)


def benchmark_network(
    network: torch.nn.Module,
    args_factory: Callable[[int, torch.device], Mapping[str, Any]],
    e2e_callable: Optional[Callable[[int, torch.device], Any]] = None,
    *,
    batch_sizes: Sequence[int] = (1, 8, 32),
    device: Optional[str | torch.device] = None,
    gpu_uuid: Optional[str] = None,
    warmup: int = 10,
    repeats: int = 3,
    iterations: int = 30,
    cpu_threads: int = 2,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Measure FP32 eager inference without optimizer calls or label access.

    GPU event and synchronized wall timing are both retained. Throughput uses
    the total wall time across samples. Each repeat is independently warmed.
    ``e2e_callable`` is measured for batch size one only. Failures, including
    OOM, are returned per batch and do not silently reduce the batch size.
    """
    if warmup < 0 or repeats <= 0 or iterations <= 0:
        raise ValueError("INVALID_BENCHMARK_REPETITIONS")
    if any(batch <= 0 for batch in batch_sizes):
        raise ValueError("INVALID_BENCHMARK_BATCH")
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(cpu_threads)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    network = network.float().to(target).eval()
    if hasattr(network, "capture_selection"):
        network.capture_selection = False
    if target.type == "cuda" and gpu_uuid is None:
        candidate = getattr(torch.cuda.get_device_properties(target), "uuid", None)
        if candidate is not None:
            gpu_uuid = str(candidate)
    before = _cuda_snapshot(gpu_uuid) if target.type == "cuda" else None
    result: dict[str, Any] = {
        "status": "COMPLETE",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "metadata": metadata or {},
        "configuration": {"precision": "FP32", "execution": "eager_inference_mode",
                          "batch_sizes": list(batch_sizes), "warmup": warmup,
                          "repeats": repeats, "iterations_per_repeat": iterations,
                          "cpu_threads": cpu_threads, "tf32": False,
                          "kernel_capture": False, "new_optimizer_updates": 0},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "cudnn": torch.backends.cudnn.version(), "device": str(target),
                        "device_name": torch.cuda.get_device_name(target) if target.type == "cuda" else platform.processor(),
                        "gpu_uuid": gpu_uuid, "pid": os.getpid()},
        "storage": parameter_storage(network),
        "process_snapshot_before": before,
        "forward": [],
    }
    with torch.inference_mode():
        for batch in batch_sizes:
            row: dict[str, Any] = {"batch_size": int(batch), "status": "COMPLETE",
                                   "scope": "preprocessed_device_resident_inputs_to_128_queries"}
            try:
                args = args_factory(int(batch), target)
                if not isinstance(args, Mapping):
                    raise TypeError("ARGS_FACTORY_MUST_RETURN_KEYWORD_MAPPING")
                _validate_output(network(**args))
                wall_ms: list[float] = []
                event_ms: list[float] = []
                repeat_rows = []
                for repeat in range(repeats):
                    for _ in range(warmup):
                        network(**args)
                    _synchronize(target)
                    if target.type == "cuda":
                        baseline = int(torch.cuda.memory_allocated(target))
                        torch.cuda.reset_peak_memory_stats(target)
                    else:
                        baseline = None
                    repeat_wall, repeat_event = [], []
                    for _ in range(iterations):
                        _synchronize(target)
                        if target.type == "cuda":
                            start = torch.cuda.Event(enable_timing=True)
                            end = torch.cuda.Event(enable_timing=True)
                            start.record()
                        began = time.perf_counter()
                        output = network(**args)
                        if target.type == "cuda":
                            end.record()
                            end.synchronize()
                            repeat_event.append(float(start.elapsed_time(end)))
                        else:
                            _synchronize(target)
                        repeat_wall.append((time.perf_counter() - began) * 1000.0)
                        del output
                    wall_ms.extend(repeat_wall)
                    event_ms.extend(repeat_event)
                    peak = int(torch.cuda.max_memory_allocated(target)) if target.type == "cuda" else None
                    repeat_rows.append({"repeat": repeat, "wall": _percentiles(repeat_wall),
                                        "cuda_event": _percentiles(repeat_event) if repeat_event else None,
                                        "baseline_allocated_bytes": baseline,
                                        "peak_allocated_bytes": peak,
                                        "incremental_peak_allocated_bytes": peak - baseline if peak is not None else None})
                row.update(wall=_percentiles(wall_ms),
                           cuda_event=_percentiles(event_ms) if event_ms else None,
                           throughput_cells_per_second=float(batch * len(wall_ms) * 1000.0 / sum(wall_ms)),
                           repeats=repeat_rows)
                del args
            except Exception as error:
                row.update(status="FAILED", error_type=type(error).__name__, error=str(error))
                result["status"] = "PARTIAL"
                gc.collect()
                if target.type == "cuda":
                    torch.cuda.empty_cache()
            result["forward"].append(row)
        if e2e_callable is not None:
            row = {"batch_size": 1, "scope": "physical_CPU_input_to_materialized_CPU_dense5000_output"}
            try:
                wall_ms = []
                for _ in range(repeats):
                    for _ in range(warmup):
                        e2e_callable(1, target)
                    _synchronize(target)
                    for _ in range(iterations):
                        _synchronize(target)
                        began = time.perf_counter()
                        output = e2e_callable(1, target)
                        _synchronize(target)
                        wall_ms.append((time.perf_counter() - began) * 1000.0)
                        del output
                row.update(status="COMPLETE", wall=_percentiles(wall_ms),
                           throughput_cells_per_second=float(len(wall_ms) * 1000.0 / sum(wall_ms)))
            except Exception as error:
                row.update(status="FAILED", error_type=type(error).__name__, error=str(error))
                result["status"] = "PARTIAL"
            result["end_to_end"] = row
    after = _cuda_snapshot(gpu_uuid) if target.type == "cuda" else None
    result["process_snapshot_after"] = after
    if target.type == "cuda":
        observations = [before["status"], after["status"]]
        result["device_sharing_status"] = (
            "SHARED_DEVICE" if "SHARED_DEVICE" in observations
            else "NO_OTHER_COMPUTE_PROCESS_OBSERVED" if all(status == "NO_OTHER_COMPUTE_PROCESS_OBSERVED" for status in observations)
            else "UNVERIFIED"
        )
        result["exclusive_device_claim_allowed"] = False
    else:
        result["device_sharing_status"] = "CPU_HOST_CONTENTION_NOT_CONTROLLED"
        result["exclusive_device_claim_allowed"] = False
    return result
