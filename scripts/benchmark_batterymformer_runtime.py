from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


EPOCH_DONE = re.compile(r"^Epoch (\d+)/(\d+):\s*$")
TRAIN_SECONDS = re.compile(r"Training completed in ([0-9.]+) seconds")


def gpu_snapshot() -> dict[str, float]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    util, used, total = [float(value.strip()) for value in result.stdout.splitlines()[0].split(",")]
    return {"util_percent": util, "memory_used_mib": used, "memory_total_mib": total}


def build_command(
    code_root: Path,
    corpus: Path,
    split_manifest: Path,
    output_root: Path,
    epochs: int,
    optimized: bool,
    optimized_num_workers: int = 4,
    optimized_prefetch_factor: int = 1,
) -> list[str]:
    config = json.loads(
        (code_root / "configs/cptransformer_pcsa_comparison.json").read_text(encoding="utf-8")
    )["CPTransformer-FM"]
    command = [
        sys.executable,
        "run_main.py",
        "--model", "CPTransformer-FM",
        "--checkpoints", str(output_root / "checkpoints"),
        "--dataset", "Li_ion",
        "--root_path", str(code_root / "data/unused_raw"),
        "--processed_SOH_path", str(code_root / "data/unused_soh"),
        "--split_json_path", str(split_manifest),
        "--split_tag", "runtime_benchmark_Na-ion",
        "--input_mode", "current_voltage",
        "--cache_root", str(code_root / "cache/official"),
        "--task_name", "soh_forecast",
        "--seq_len", "1",
        "--early_cycle_threshold", "100",
        "--charge_discharge_length", "300",
        "--pred_len", "5000",
        "--eol_threshold", "0.8",
        "--truncate_start_cycle", "100",
        "--gpu", "0",
        "--seed", "42",
        "--lradj", str(config.get("lradj", "constant")),
        "--warmup_epochs", "5",
        "--activation", "gelu",
        "--factor", "1",
        "--use_amp",
        "--use_capacity_resample",
        "--corpus_path", str(corpus),
        "--seal_test_during_training",
        "--export_prediction_arrays",
        "--use_grad_clip",
        "--grad_clip", "1.0",
        "--train_epochs", str(epochs),
        "--patience", str(epochs),
        "--validation_only",
        "--export_validation_predictions_dir", str(output_root / "validation_predictions"),
        "--physical_feature_mode", "train_fold_zscore",
    ]
    excluded = {"train_epochs", "patience", "num_workers", "lradj"}
    for key, value in config.items():
        if key not in excluded:
            command.extend([f"--{key}", str(value)])
    if optimized:
        command.extend(["--num_workers", str(optimized_num_workers), "--pin_memory"])
        if optimized_num_workers > 0:
            command.extend([
                "--prefetch_factor", str(optimized_prefetch_factor),
                "--persistent_workers",
            ])
    else:
        command.extend(["--num_workers", "0"])
    return command


def run_variant(
    name: str,
    code_root: Path,
    command: list[str],
    output_root: Path,
) -> dict[str, Any]:
    if output_root.exists():
        raise FileExistsError(
            f"Refusing to overwrite benchmark output: {output_root}"
        )
    output_root.mkdir(parents=True)
    log_path = output_root / "train.log"
    samples: list[dict[str, float]] = []
    stop_sampling = threading.Event()

    def sample_gpu() -> None:
        while not stop_sampling.is_set():
            try:
                sample = gpu_snapshot()
                sample["time"] = time.perf_counter()
                samples.append(sample)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            stop_sampling.wait(1.0)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(code_root / "compat"), str(code_root), env.get("PYTHONPATH", "")]
    )
    env["WANDB_MODE"] = "disabled"
    env["PYTHONUNBUFFERED"] = "1"
    sampler = threading.Thread(target=sample_gpu, daemon=True)
    sampler.start()
    process = subprocess.Popen(
        command,
        cwd=code_root / "baselines/BatteryMFormer",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    started = time.perf_counter()
    training_started: float | None = None
    epoch_end_times: list[float] = []
    reported_training_seconds: float | None = None
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND " + json.dumps(command) + "\n")
        assert process.stdout is not None
        for line in process.stdout:
            now = time.perf_counter()
            log.write(line)
            log.flush()
            if "Starting training..." in line:
                training_started = now
            if EPOCH_DONE.match(line.strip()):
                epoch_end_times.append(now)
            match = TRAIN_SECONDS.search(line)
            if match:
                reported_training_seconds = float(match.group(1))
    returncode = process.wait()
    stop_sampling.set()
    sampler.join(timeout=5)
    ended = time.perf_counter()
    if returncode:
        raise RuntimeError(f"{name} failed with exit code {returncode}; inspect {log_path}")

    epoch_seconds = []
    previous = training_started
    for epoch_end in epoch_end_times:
        if previous is not None:
            epoch_seconds.append(epoch_end - previous)
        previous = epoch_end
    training_end = epoch_end_times[-1] if epoch_end_times else ended
    training_samples = [
        sample for sample in samples
        if training_started is not None and training_started <= sample["time"] <= training_end
    ]
    metrics_path = output_root / "validation_predictions/metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    memory_baseline = samples[0]["memory_used_mib"] if samples else 0.0
    return {
        "name": name,
        "command": command,
        "wall_seconds": ended - started,
        "reported_training_seconds": reported_training_seconds,
        "epoch_seconds": epoch_seconds,
        "seconds_per_epoch_mean": statistics.fmean(epoch_seconds),
        "seconds_per_epoch_steady_mean": statistics.fmean(epoch_seconds[1:] or epoch_seconds),
        "gpu_average_utilization_percent": statistics.fmean(
            sample["util_percent"] for sample in training_samples
        ),
        "peak_vram_mib": max(sample["memory_used_mib"] for sample in samples),
        "peak_vram_delta_mib": max(sample["memory_used_mib"] for sample in samples) - memory_baseline,
        "validation": {
            "mape_percent": metrics["mape_percent"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
        },
        "gpu_sample_count": len(training_samples),
        "log": str(log_path),
    }


def write_summary(result: dict[str, Any], path: Path) -> None:
    legacy = result["legacy"]
    optimized = result["optimized"]
    lines = [
        "# BatteryMFormer runtime benchmark",
        "",
        "| Metric | Legacy | Optimized | Delta |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (
        ("seconds/epoch (steady mean)", "seconds_per_epoch_steady_mean"),
        ("GPU average utilization (%)", "gpu_average_utilization_percent"),
        ("peak VRAM (MiB)", "peak_vram_mib"),
    ):
        before = float(legacy[key])
        after = float(optimized[key])
        lines.append(f"| {label} | {before:.6f} | {after:.6f} | {after - before:+.6f} |")
    for label, key in (
        ("validation MAPE (%)", "mape_percent"),
        ("validation MAE", "mae"),
        ("validation RMSE", "rmse"),
    ):
        before = float(legacy["validation"][key])
        after = float(optimized["validation"][key])
        lines.append(f"| {label} | {before:.12g} | {after:.12g} | {after - before:+.3g} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--optimized-root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--min-free-vram-mib", type=float, default=6500.0)
    parser.add_argument("--optimized-num-workers", type=int, default=4)
    parser.add_argument("--optimized-prefetch-factor", type=int, default=1)
    parser.add_argument("--optimized-first", action="store_true")
    args = parser.parse_args()

    snapshot = gpu_snapshot()
    free_vram = snapshot["memory_total_mib"] - snapshot["memory_used_mib"]
    if free_vram < args.min_free_vram_mib:
        raise SystemExit(
            f"GPU_BUSY: only {free_vram:.0f} MiB free; require "
            f"{args.min_free_vram_mib:.0f} MiB. Formal training was not disturbed."
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    variants = {}
    variant_order = [
        ("legacy", args.legacy_root.resolve(), False),
        ("optimized", args.optimized_root.resolve(), True),
    ]
    if args.optimized_first:
        variant_order.reverse()
    for name, root, optimized in variant_order:
        output = args.output_root / name
        command = build_command(
            root,
            args.corpus.resolve(),
            args.split_manifest.resolve(),
            output,
            args.epochs,
            optimized,
            args.optimized_num_workers,
            args.optimized_prefetch_factor,
        )
        variants[name] = run_variant(name, root, command, output)

    metric_differences = {
        key: variants["optimized"]["validation"][key] - variants["legacy"]["validation"][key]
        for key in ("mape_percent", "mae", "rmse")
    }
    result = {
        **variants,
        "validation_metric_differences": metric_differences,
        "validation_equivalent_at_1e-6": all(
            abs(value) <= 1e-6 for value in metric_differences.values()
        ),
    }
    result_path = args.output_root / "benchmark.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_summary(result, args.output_root / "benchmark.md")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
