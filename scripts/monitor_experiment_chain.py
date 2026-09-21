from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FAIRNESS_STATE = ROOT / "results/CPTRANSFORMER_PCSA_COMPARISON_STATUS.json"
PRIMARY_STATE = ROOT / "results/SELECTED_BASELINES_LOCAL_STATUS.json"
SNAPSHOT_PATH = ROOT / "results/EXPERIMENT_CHAIN_MONITOR.json"
HISTORY_PATH = ROOT / "logs/experiment_chain_monitor.jsonl"
ERROR_LOGS = (
    ROOT / "logs/cptransformer_pcsa_comparison_stderr.log",
    ROOT / "logs/selected_baselines_queued_stderr.log",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def gpu_sample(sample_count: int = 6, sample_delay: float = 2.0) -> dict:
    rows: list[list[float]] = []
    for index in range(sample_count):
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            values = [float(value.strip()) for value in result.stdout.splitlines()[0].split(",")]
            rows.append(values)
        except (IndexError, ValueError):
            pass
        if index + 1 < sample_count:
            time.sleep(sample_delay)
    if not rows:
        return {"available": False}
    return {
        "available": True,
        "samples": len(rows),
        "gpu_util_mean_percent": round(sum(row[0] for row in rows) / len(rows), 2),
        "gpu_util_max_percent": round(max(row[0] for row in rows), 2),
        "memory_used_max_mib": round(max(row[1] for row in rows), 1),
        "memory_total_mib": round(max(row[2] for row in rows), 1),
        "power_mean_w": round(sum(row[3] for row in rows) / len(rows), 2),
        "temperature_max_c": round(max(row[4] for row in rows), 1),
    }


def normalize_active(raw_active: object) -> list[list[object]]:
    if not isinstance(raw_active, list) or not raw_active:
        return []
    if len(raw_active) == 4 and not isinstance(raw_active[0], list):
        return [raw_active]
    return [item for item in raw_active if isinstance(item, list) and len(item) == 4]


def active_progress(state: dict) -> list[dict]:
    progress: list[dict] = []
    for stage, dataset, model, seed in normalize_active(state.get("active")):
        run_root = ROOT / "outputs" / str(stage) / str(dataset) / str(model) / f"seed{seed}"
        done = run_root / "DONE.json"
        logs = [run_root / "train.log", run_root / "test.log"]
        newest = max(
            (path for path in logs if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            default=None,
        )
        last_signal = None
        last_log_update = None
        if newest is not None:
            lines = newest.read_text(encoding="utf-8", errors="replace").splitlines()
            signals = [
                line.strip()
                for line in lines
                if "Epoch " in line or "EarlyStopping counter" in line or "MAPE" in line
            ]
            last_signal = signals[-1] if signals else (lines[-1].strip() if lines else None)
            last_log_update = datetime.fromtimestamp(
                newest.stat().st_mtime, timezone.utc
            ).isoformat()
        progress.append(
            {
                "stage": stage,
                "dataset": dataset,
                "model": model,
                "seed": seed,
                "done": done.is_file(),
                "last_log_signal": last_signal,
                "last_log_update": last_log_update,
            }
        )
    return progress


def error_evidence() -> list[dict]:
    evidence: list[dict] = []
    for path in ERROR_LOGS:
        if not path.is_file() or path.stat().st_size == 0:
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        evidence.append(
            {
                "path": str(path.relative_to(ROOT)),
                "size_bytes": path.stat().st_size,
                "tail": lines[-10:],
            }
        )
    return evidence


def select_phase() -> tuple[str, dict]:
    fairness = read_json(FAIRNESS_STATE)
    if (
        fairness.get("status") not in {"COMPLETE", "FAILED"}
        or fairness.get("paper_multiseed_complete") is not True
    ):
        return "fairness", fairness
    return "primary_baselines", read_json(PRIMARY_STATE)


def snapshot() -> dict:
    phase, state = select_phase()
    pid = int(state.get("orchestrator_pid") or 0)
    disk = shutil.disk_usage(ROOT)
    payload = {
        "checked_at": utc_now(),
        "phase": phase,
        "matrix_status": state.get("status"),
        "completed": state.get("completed"),
        "pending": state.get("pending"),
        "total": state.get("total"),
        "active": active_progress(state),
        "orchestrator_pid": pid,
        "orchestrator_alive": process_alive(pid),
        "gpu": gpu_sample(),
        "disk_free_gib": round(disk.free / 1024**3, 3),
        "errors": error_evidence(),
    }
    atomic_write(SNAPSHOT_PATH, payload)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval-seconds", type=int, default=1800)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval_seconds < 60:
        raise SystemExit("Monitoring interval must be at least 60 seconds")
    while True:
        payload = snapshot()
        if args.once:
            return 0
        if (
            payload["phase"] == "primary_baselines"
            and payload["matrix_status"] in {"COMPLETE", "FAILED"}
        ):
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
