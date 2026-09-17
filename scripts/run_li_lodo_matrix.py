from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, MANDATORY_MODELS, OUTPUTS, ROOT, SEEDS, read_json, sha256, visible_gpus


BASELINE_MODELS = tuple(
    model for model in MANDATORY_MODELS
    if model in {"DLinear", "CPMLP", "PatchTST", "iTransformer", "CPTransformer", "BatteryMFormer"}
)
PAPER_MODELS = tuple(model for model in MANDATORY_MODELS if model in {"A0-PM", "Full", "Final"})
EXPECTED_BASELINES = ("DLinear", "CPMLP", "PatchTST", "iTransformer", "CPTransformer", "BatteryMFormer")
EXPECTED_PAPER = ("A0-PM", "Full", "Final")
if BASELINE_MODELS != EXPECTED_BASELINES or PAPER_MODELS != EXPECTED_PAPER:
    raise RuntimeError("Resource groups no longer match locked MANDATORY_MODELS")


def models_for_group(group: str) -> tuple[str, ...]:
    groups = {"all": MANDATORY_MODELS, "baselines": BASELINE_MODELS, "paper": PAPER_MODELS}
    return groups[group]


def phases_for_group(group: str) -> tuple[tuple[str, ...], ...]:
    phases = {
        "all": (BASELINE_MODELS, ("A0-PM",), ("Full",), ("Final",)),
        "baselines": (BASELINE_MODELS,),
        "paper": (("A0-PM",), ("Full",), ("Final",)),
    }
    return phases[group]


def datasets() -> list[str]:
    return [item["dataset"] for item in read_json(DATA / "splits/li_lodo/INDEX.json")["folds"]]


def done(dataset: str, model: str, seed: int) -> bool:
    root = OUTPUTS / "li_lodo" / dataset / model / f"seed{seed}"
    marker = root / "DONE.json"
    fold = ROOT / "cache/fold_corpora" / f"{dataset}.npz"
    split = DATA / "splits/li_lodo" / f"{dataset}.json"
    config = ROOT / ("configs/baselines.json" if model in {"DLinear", "CPMLP", "PatchTST", "iTransformer", "CPTransformer", "BatteryMFormer"} else "configs/paper_models.json")
    if not all(path.is_file() for path in (marker, fold, split, config)):
        return False
    value = read_json(marker)
    artifact = ROOT / value.get("primary_artifact", "__missing__")
    return (
        value.get("status") == "complete"
        and value.get("formal_table_eligible") is True
        and value.get("data_sha256") == sha256(fold)
        and value.get("split_sha256") == sha256(split)
        and value.get("config_sha256") == sha256(config)
        and artifact.is_file()
        and value.get("primary_artifact_sha256") == sha256(artifact)
    )


def status(group: str = "all") -> dict:
    selected_models = models_for_group(group)
    rows = [(d, m, s) for d in datasets() for m in selected_models for s in SEEDS]
    completed = [row for row in rows if done(*row)]
    failed = []
    running = []
    for d, m, s in rows:
        root = OUTPUTS / "li_lodo" / d / m / f"seed{s}"
        if (root / "DONE.json").is_file():
            continue
        manifest = root / "run_manifest.json"
        if manifest.is_file():
            (running if not (root / "TEST_OPENED.json").is_file() else failed).append([d, m, s])
    return {"group": group, "models": list(selected_models), "total": len(rows), "completed": len(completed), "pending": len(rows) - len(completed), "interrupted_after_test_open": failed, "started_not_complete": running}


def run_phase(tasks: list[tuple[str, str, int]], gpus: list[int]) -> None:
    queue = deque(tasks)
    active: dict[int, tuple[subprocess.Popen, tuple[str, str, int]]] = {}
    while queue or active:
        for gpu in gpus:
            if gpu in active or not queue:
                continue
            dataset, model, seed = queue.popleft()
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["PYTHONUNBUFFERED"] = "1"
            env["WANDB_MODE"] = "disabled"
            command = [sys.executable, "scripts/run_paper_cell.py", "--dataset", dataset, "--model", model, "--seed", str(seed)]
            print(f"START gpu={gpu} {dataset}/{model}/seed{seed}", flush=True)
            active[gpu] = (subprocess.Popen(command, cwd=ROOT, env=env), (dataset, model, seed))
        time.sleep(2)
        for gpu, (process, task) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            del active[gpu]
            if code:
                dataset, model, seed = task
                print(f"FAIL gpu={gpu} {dataset}/{model}/seed{seed}; other cells continue", flush=True)
            else:
                print(f"DONE gpu={gpu} {'/'.join(map(str, task))}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--config", default="configs/protocol/li_lodo_k100.yaml")
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--group", choices=("all", "baselines", "paper"), default="all")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(status(args.group), indent=2))
        return 0
    if not args.resume:
        raise SystemExit("Formal matrix requires explicit --resume (safe for both first start and continuation)")
    gpus = visible_gpus() if args.gpus == "auto" else [int(x) for x in args.gpus.split(",")]
    if not gpus:
        raise SystemExit("No GPU detected")
    # Dependency-safe phases. Across GPUs, independent cells run concurrently.
    if tuple(args.seeds) != SEEDS:
        raise SystemExit(f"Seeds are paper-locked to {SEEDS}")
    if not (ROOT / args.config).is_file():
        raise SystemExit(f"Missing locked protocol config: {args.config}")
    for phase in phases_for_group(args.group):
        tasks = [(d, m, s) for d in datasets() for m in phase for s in SEEDS if not done(d, m, s)]
        run_phase(tasks, gpus)
    final = status(args.group)
    print(json.dumps(final, indent=2))
    return 0 if final["pending"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
