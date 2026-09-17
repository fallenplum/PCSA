from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque

import _bootstrap  # noqa: F401
from paper_bdtf.core import (
    CROSSCHEM_MODELS,
    CROSSCHEM_PAPER_MODELS,
    DATA,
    OUTPUTS,
    ROOT,
    SEEDS,
    read_json,
    sha256,
    visible_gpus,
)


TARGETS = ("Na-ion", "Zn-ion")
BASELINE_MODELS = CROSSCHEM_MODELS[:6]


def models_for_group(group: str) -> tuple[str, ...]:
    return {
        "all": CROSSCHEM_MODELS,
        "baselines": BASELINE_MODELS,
        "paper": CROSSCHEM_PAPER_MODELS,
    }[group]


def phases_for_group(group: str) -> tuple[tuple[str, ...], ...]:
    return {
        "all": (BASELINE_MODELS, ("A0-PM",), ("Full",)),
        "baselines": (BASELINE_MODELS,),
        "paper": (("A0-PM",), ("Full",)),
    }[group]


def is_done(target: str, model: str, seed: int) -> bool:
    root = OUTPUTS / "crosschem" / target / model / f"seed{seed}"
    marker = root / "DONE.json"
    corpus = ROOT / "cache/crosschem_corpora" / f"{target}.npz"
    split = DATA / "splits/crosschem" / f"{target}.json"
    config = ROOT / ("configs/baselines.json" if model in {"DLinear", "CPMLP", "PatchTST", "iTransformer", "CPTransformer", "BatteryMFormer"} else "configs/paper_models.json")
    if not all(path.is_file() for path in (marker, corpus, split, config)):
        return False
    value = read_json(marker); artifact = ROOT / value.get("primary_artifact", "__missing__")
    return value.get("status") == "complete" and value.get("data_sha256") == sha256(corpus) and value.get("split_sha256") == sha256(split) and value.get("config_sha256") == sha256(config) and artifact.is_file() and value.get("primary_artifact_sha256") == sha256(artifact)


def run_phase(models: tuple[str, ...], gpus: list[int], workers_per_gpu: int) -> None:
    queue = deque((t, m, s) for t in TARGETS for m in models for s in SEEDS if not is_done(t, m, s))
    slots = [(gpu, worker) for gpu in gpus for worker in range(workers_per_gpu)]
    active = {}
    while queue or active:
        for slot in slots:
            if slot in active or not queue:
                continue
            gpu, worker = slot
            target, model, seed = queue.popleft()
            corpus = ROOT / "cache/crosschem_corpora" / f"{target}.npz"
            split = DATA / "splits/crosschem" / f"{target}.json"
            command = [sys.executable, "scripts/run_paper_cell.py", "--stage", "crosschem", "--dataset", target, "--model", model, "--seed", str(seed), "--corpus", str(corpus), "--split-manifest", str(split)]
            env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(gpu); env["WANDB_MODE"] = "disabled"; env["PYTHONUNBUFFERED"] = "1"
            print(f"START gpu={gpu} worker={worker} {target}/{model}/seed{seed}", flush=True)
            active[slot] = (subprocess.Popen(command, cwd=ROOT, env=env), (target, model, seed))
        time.sleep(2)
        for slot, (process, task) in list(active.items()):
            code = process.poll()
            if code is not None:
                del active[slot]
                gpu, worker = slot
                print(("DONE" if code == 0 else "FAIL") + f" gpu={gpu} worker={worker} {task}", flush=True)


def status(group: str) -> dict[str, object]:
    models = models_for_group(group)
    rows = [(target, model, seed) for target in TARGETS for model in models for seed in SEEDS]
    completed = [row for row in rows if is_done(*row)]
    return {
        "group": group,
        "models": list(models),
        "total": len(rows),
        "completed": len(completed),
        "pending": len(rows) - len(completed),
    }


def require_li_prerequisite(group: str) -> None:
    if group == "paper":
        completion = ROOT / "results/PAPER_GROUP_COMPLETE.json"
        k100 = ROOT / "results/LI_LODO_PAPER_K100.json"
        if not completion.is_file() or not k100.is_file():
            raise SystemExit("Completed Li paper-group K100 artifacts are required before cross-chemistry paper models")
        payload = read_json(k100)
        if payload.get("status") != "COMPLETE" or payload.get("primary_context_cycles") != 100:
            raise SystemExit("Li paper-group finalization is not K=100 COMPLETE")
        required = {"A0-PM", "Full"}
        if not required.issubset(payload.get("primary_model_bootstrap", {})):
            raise SystemExit("Li paper-group finalization is missing A0-PM or Full")
        return
    if not (ROOT / "results/LI_LODO_FINAL.json").is_file():
        raise SystemExit("Li LODO full-matrix finalization must complete before baseline/all cross-chemistry execution")


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--resume", action="store_true"); parser.add_argument("--gpus", default="auto"); parser.add_argument("--config", default="configs/protocol/crosschem_k100.yaml"); parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS)); parser.add_argument("--group", choices=("all", "baselines", "paper"), default="all"); parser.add_argument("--workers-per-gpu", type=int, choices=(1, 2), default=1); parser.add_argument("--status", action="store_true"); args = parser.parse_args()
    if args.status:
        print(json.dumps(status(args.group), indent=2))
        return 0
    if not args.resume:
        raise SystemExit("Cross-chemistry matrix requires --resume")
    if tuple(args.seeds) != SEEDS:
        raise SystemExit(f"Seeds are paper-locked to {SEEDS}")
    if not (ROOT / args.config).is_file():
        raise SystemExit(f"Missing locked protocol config: {args.config}")
    require_li_prerequisite(args.group)
    subprocess.run([sys.executable, "scripts/build_crosschem_splits.py"], cwd=ROOT, check=True)
    gpus = visible_gpus() if args.gpus == "auto" else [int(x) for x in args.gpus.split(",")]
    if not gpus:
        raise SystemExit("No GPU detected")
    for phase in phases_for_group(args.group):
        # A0 materializes the shared LoRA/features.  On an 8 GiB local GPU it is
        # deliberately serialized; once those artifacts exist, two lightweight
        # Full heads may safely share the GPU when explicitly requested.
        workers = 1 if phase == ("A0-PM",) else args.workers_per_gpu
        run_phase(phase, gpus, workers)
    pending = [(t, m, s) for t in TARGETS for m in models_for_group(args.group) for s in SEEDS if not is_done(t, m, s)]
    print(json.dumps({"status": "COMPLETE" if not pending else "INCOMPLETE", "pending": pending}, indent=2))
    return 0 if not pending else 2


if __name__ == "__main__":
    raise SystemExit(main())
