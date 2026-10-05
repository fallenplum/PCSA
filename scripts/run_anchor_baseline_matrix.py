"""Resumable 10-fold x 3-seed formal anchor matrix for two baselines."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, SEEDS, materialize_fold_corpus, read_json, sha256, write_json


MODELS = ("BatteryMFormer", "CPTransformer")
OUTPUT_ROOT = ROOT / "outputs/li_lodo_anchor"
STATUS_PATH = ROOT / "results/LI_LODO_ANCHOR_STATUS.json"
LOG_ROOT = ROOT / "logs/li_lodo_anchor"


def datasets() -> list[str]:
    return [item["dataset"] for item in read_json(DATA / "splits/li_lodo/INDEX.json")["folds"]]


def task_rows() -> list[tuple[str, str, int]]:
    return [(dataset, model, seed) for dataset in datasets() for model in MODELS for seed in SEEDS]


def output_dir(task: tuple[str, str, int]) -> Path:
    dataset, model, seed = task
    return OUTPUT_ROOT / dataset / model / f"seed{seed}"


def is_done(task: tuple[str, str, int]) -> bool:
    output = output_dir(task)
    marker = output / "DONE.json"
    artifact = output / "test_predictions/per_cell.csv"
    if not marker.is_file() or not artifact.is_file():
        return False
    value = read_json(marker)
    corpus = ROOT / "cache/fold_corpora" / f"{task[0]}.npz"
    split = DATA / "splits/li_lodo" / f"{task[0]}.json"
    config = ROOT / "configs/baselines.json"
    if not all(path.is_file() for path in (corpus, split, config)):
        return False
    # The cell script also checks the protocol hash.  These checks make the
    # matrix status fail closed if a result is copied from another protocol.
    import hashlib

    protocol = {
        "name": "paper_lodo_anchor_v1",
        "coordinate": "future_normalized_soh_minus_last_visible_normalized_soh",
        "reconstruction": "prediction_plus_last_visible_normalized_soh",
        "architecture_change": "none",
        "optimizer_change": "none",
        "selection": "same_source_validation_mape_as_absolute_baseline",
        "test_policy": "sealed_until_validation_lock_then_one_shot",
    }
    phash = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return (
        value.get("status") == "complete"
        and value.get("formal_table_eligible") is True
        and value.get("target_coordinate") == "anchor"
        and value.get("data_sha256") == sha256(corpus)
        and value.get("split_sha256") == sha256(split)
        and value.get("config_sha256") == sha256(config)
        and value.get("anchor_protocol_sha256") == phash
        and value.get("primary_artifact_sha256") == sha256(artifact)
    )


def payload(state: str, active: list[tuple[str, str, int]] | None = None) -> dict[str, object]:
    rows = task_rows()
    completed = [row for row in rows if is_done(row)]
    return {
        "status": state,
        "protocol": "paper_lodo_anchor_v1",
        "context_cycles": 100,
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "datasets": datasets(),
        "total": len(rows),
        "completed": len(completed),
        "pending": len(rows) - len(completed),
        "active": [list(row) for row in (active or [])],
        "output_root": str(OUTPUT_ROOT.relative_to(ROOT)).replace("\\", "/"),
        "free_disk_gib": round(shutil.disk_usage(ROOT).free / 1024**3, 3),
    }


def save_status(state: str, active: list[tuple[str, str, int]] | None = None) -> None:
    value = payload(state, active)
    write_json(STATUS_PATH, value)
    print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)


def command(task: tuple[str, str, int], *, smoke: bool = False, smoke_root: Path | None = None) -> list[str]:
    dataset, model, seed = task
    cmd = [
        sys.executable,
        "scripts/run_anchor_baseline_cell.py",
        "--dataset", dataset,
        "--model", model,
        "--seed", str(seed),
        # Runtime-only throughput settings.  The fold-local worker cache is
        # immutable and the sampler order remains controlled by the locked
        # seed, so these do not change model/data/selection semantics.
        "--num-workers", "2",
        "--prefetch-factor", "2",
        "--pin-memory",
        "--persistent-workers",
    ]
    if smoke:
        cmd += ["--epochs", "1", "--output-root", str(smoke_root)]
    return cmd


def run_smoke(gpu: int) -> int:
    with tempfile.TemporaryDirectory(prefix="li_lodo_anchor_smoke_") as temp:
        smoke_root = Path(temp)
        for task in (("CALCE", "BatteryMFormer", 42), ("CALCE", "CPTransformer", 42)):
            print(f"SMOKE START gpu={gpu} {task}", flush=True)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["PYTHONUNBUFFERED"] = "1"
            env["WANDB_MODE"] = "disabled"
            code = subprocess.run(command(task, smoke=True, smoke_root=smoke_root), cwd=ROOT, env=env).returncode
            if code:
                print(f"SMOKE FAIL {task} exit={code}", flush=True)
                return code
            print(f"SMOKE DONE {task}", flush=True)
        # Temporary checkpoint, logs, predictions and manifests are deleted by
        # TemporaryDirectory after both model paths have passed.
    return 0


def run_formal(gpu: int) -> int:
    rows = deque(row for row in task_rows() if not is_done(row))
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["WANDB_MODE"] = "disabled"
    while rows:
        task = rows.popleft()
        if is_done(task):
            continue
        if shutil.disk_usage(ROOT).free < 20 * 1024**3:
            raise RuntimeError("Free disk fell below 20 GiB safety floor")
        log = LOG_ROOT / f"{task[0]}_{task[1]}_seed{task[2]}.log"
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"\nSTART {time.time()} COMMAND {json.dumps(command(task))}\n")
            handle.flush()
            save_status("RUNNING", [task])
            code = subprocess.run(command(task), cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
        if code or not is_done(task):
            print(f"FAILED {task} exit={code}; leaving cell resumable", flush=True)
            save_status("FAILED", [task])
            return code or 2
        print(f"DONE {task}", flush=True)
    save_status("COMPLETE", [])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpus", default="0")
    args = parser.parse_args()
    if args.status:
        save_status("STATUS", [])
        return 0 if payload("STATUS")["pending"] == 0 else 2
    if not args.resume:
        raise SystemExit("Formal anchor matrix requires explicit --resume")
    gpu = int(args.gpus.split(",")[0])
    if args.smoke:
        return run_smoke(gpu)
    return run_formal(gpu)


if __name__ == "__main__":
    raise SystemExit(main())
