from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = ROOT / "results/SELECTED_BASELINES_LOCAL_STATUS.json"
MONITOR_PATH = ROOT / "results/SELECTED_BASELINES_LOCAL_MONITOR.json"
HISTORY_PATH = ROOT / "logs/selected_baselines_monitor.jsonl"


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
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
        capture_output=True,
        text=True,
        check=False,
    )
    return str(pid) in result.stdout and "No tasks" not in result.stdout


def gpu_sample(sample_count: int = 6, sample_delay: float = 2.0) -> dict:
    rows = []
    for index in range(sample_count):
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free,power.draw,temperature.gpu",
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
        "memory_util_mean_percent": round(sum(row[1] for row in rows) / len(rows), 2),
        "memory_used_max_mib": round(max(row[2] for row in rows), 1),
        "memory_free_min_mib": round(min(row[3] for row in rows), 1),
        "power_mean_w": round(sum(row[4] for row in rows) / len(rows), 2),
        "temperature_max_c": round(max(row[5] for row in rows), 1),
    }


def active_progress(state: dict) -> list[dict]:
    progress = []
    for raw in state.get("active", []):
        if len(raw) != 4:
            continue
        stage, dataset, model, seed = raw
        root = ROOT / "outputs" / stage / dataset / model / f"seed{seed}"
        done = root / "DONE.json"
        logs = [root / "train.log", root / "test.log"]
        newest = max((path for path in logs if path.is_file()), key=lambda path: path.stat().st_mtime, default=None)
        last_signal = None
        if newest is not None:
            lines = newest.read_text(encoding="utf-8", errors="replace").splitlines()
            signals = [
                line.strip()
                for line in lines
                if "Epoch " in line or "EarlyStopping counter" in line or "MAPE" in line
            ]
            last_signal = signals[-1] if signals else (lines[-1].strip() if lines else None)
        progress.append(
            {
                "stage": stage,
                "dataset": dataset,
                "model": model,
                "seed": seed,
                "done": done.is_file(),
                "last_log_signal": last_signal,
                "last_log_update": (
                    datetime.fromtimestamp(newest.stat().st_mtime, timezone.utc).isoformat()
                    if newest is not None
                    else None
                ),
            }
        )
    return progress


def snapshot() -> dict:
    state = read_json(STATE_PATH)
    pid = int(state.get("orchestrator_pid") or 0)
    active = active_progress(state)
    gpu = gpu_sample()
    truly_active = [item for item in active if not item["done"]]
    recommendation = "keep_current_schedule"
    reason = "No safe concurrency change is indicated."
    if len(truly_active) >= 2:
        reason = "Two-model GPU sharing is already active."
    elif truly_active and truly_active[0]["model"] == "CPTransformer":
        reason = "CPTransformer historically occupies about 5.7 GiB and must remain exclusive on an 8 GiB GPU."
    elif truly_active:
        reason = "A paired peer may already have finished; starting the next cell can race the orchestrator into CPTransformer and cause OOM."
    payload = {
        "checked_at": utc_now(),
        "orchestrator_pid": pid,
        "orchestrator_alive": process_alive(pid),
        "matrix_status": state.get("status"),
        "completed": state.get("completed"),
        "pending": state.get("pending"),
        "active": active,
        "gpu": gpu,
        "concurrency_decision": recommendation,
        "concurrency_reason": reason,
    }
    atomic_write(MONITOR_PATH, payload)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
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
        if args.once or payload["matrix_status"] in {"COMPLETE", "FAILED"}:
            return 0
        if not payload["orchestrator_alive"]:
            return 2
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
