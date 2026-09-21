from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

import _bootstrap  # noqa: F401
from paper_bdtf.core import (
    DATA,
    OUTPUTS,
    ROOT,
    SEEDS,
    materialize_fold_corpus,
    read_json,
    sha256,
    visible_gpus,
    write_json,
)


MODELS = ("CPTransformer-FM", "CPTransformer-PCSA")
STAGES = ("li_lodo", "crosschem")
TARGETS = ("Na-ion", "Zn-ion")
CONFIG = ROOT / "configs/cptransformer_pcsa_comparison.json"
STATUS = ROOT / "results/CPTRANSFORMER_PCSA_COMPARISON_STATUS.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def datasets(stage: str) -> list[str]:
    if stage == "crosschem":
        return list(TARGETS)
    index = read_json(DATA / "splits/li_lodo/INDEX.json")
    return [item["dataset"] for item in index["folds"]]


def corpus_and_split(stage: str, dataset: str) -> tuple[Path, Path]:
    if stage == "li_lodo":
        return (
            materialize_fold_corpus(dataset, ROOT / "cache/fold_corpora"),
            DATA / "splits/li_lodo" / f"{dataset}.json",
        )
    return (
        ROOT / "cache/crosschem_corpora" / f"{dataset}.npz",
        DATA / "splits/crosschem" / f"{dataset}.json",
    )


def rows(
    stages: tuple[str, ...], seeds: tuple[int, ...]
) -> list[tuple[str, str, str, int]]:
    return [
        (stage, dataset, model, seed)
        for stage in stages
        for dataset in datasets(stage)
        for model in MODELS
        for seed in seeds
    ]


def is_done(stage: str, dataset: str, model: str, seed: int) -> bool:
    root = OUTPUTS / stage / dataset / model / f"seed{seed}"
    done = root / "DONE.json"
    corpus, split = corpus_and_split(stage, dataset)
    if not all(path.is_file() for path in (done, corpus, split, CONFIG)):
        return False
    value = read_json(done)
    artifact = ROOT / value.get("primary_artifact", "__missing__")
    return (
        value.get("status") == "complete"
        and value.get("formal_table_eligible") is True
        and value.get("data_sha256") == sha256(corpus)
        and value.get("split_sha256") == sha256(split)
        and value.get("config_sha256") == sha256(CONFIG)
        and artifact.is_file()
        and value.get("primary_artifact_sha256") == sha256(artifact)
    )


def save_status(
    stages: tuple[str, ...],
    seeds: tuple[int, ...],
    state: str,
    active: tuple[str, str, str, int] | None = None,
    error: str | None = None,
) -> dict[str, object]:
    selected = rows(stages, seeds)
    complete = [row for row in selected if is_done(*row)]
    paper_multiseed = seeds == tuple(SEEDS)
    payload = {
        "status": state,
        "updated_at": utc_now(),
        "orchestrator_pid": os.getpid(),
        "models": list(MODELS),
        "stages": list(stages),
        "seeds": list(seeds),
        "selection_mode": (
            "formal_multiseed" if paper_multiseed else "screening_seed_subset"
        ),
        "paper_multiseed_complete": (
            paper_multiseed and state == "COMPLETE" and len(complete) == len(selected)
        ),
        "total": len(selected),
        "completed": len(complete),
        "pending": len(selected) - len(complete),
        "active": list(active) if active else [],
        "config_sha256": sha256(CONFIG),
        "free_disk_gib": round(shutil.disk_usage(ROOT).free / 1024**3, 3),
        "error": error,
    }
    write_json(STATUS, payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return payload


def pid_exists(pid: int) -> bool:
    return pid > 0 and psutil.pid_exists(pid)


def command(
    stage: str,
    dataset: str,
    model: str,
    seed: int,
    *,
    num_workers: int,
    prefetch_factor: int,
) -> list[str]:
    corpus, split = corpus_and_split(stage, dataset)
    return [
        sys.executable,
        "scripts/run_paper_cell.py",
        "--stage", stage,
        "--dataset", dataset,
        "--model", model,
        "--seed", str(seed),
        "--corpus", str(corpus),
        "--split-manifest", str(split),
        "--num-workers", str(num_workers),
        "--prefetch-factor", str(prefetch_factor),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Run a protocol-preserving seed subset for screening; default is all paper seeds.",
    )
    parser.add_argument("--wait-for-pid", type=int, default=0)
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    args = parser.parse_args()
    stages = STAGES if args.stage == "all" else (args.stage,)
    if tuple(SEEDS) != (42, 2024, 3407):
        raise RuntimeError(f"Paper seeds drifted: {SEEDS}")
    requested_seeds = tuple(args.seeds) if args.seeds is not None else tuple(SEEDS)
    if not requested_seeds:
        raise SystemExit("At least one seed is required")
    if len(set(requested_seeds)) != len(requested_seeds):
        raise SystemExit(f"Duplicate seeds are not allowed: {requested_seeds}")
    unknown_seeds = sorted(set(requested_seeds) - set(SEEDS))
    if unknown_seeds:
        raise SystemExit(
            f"Seeds outside the frozen paper seed set are not allowed: {unknown_seeds}"
        )
    selected_seeds = tuple(seed for seed in SEEDS if seed in requested_seeds)
    if not CONFIG.is_file():
        raise FileNotFoundError(CONFIG)
    if args.status:
        save_status(stages, selected_seeds, "STATUS")
        return 0
    if not args.resume:
        raise SystemExit("Formal comparison matrix requires explicit --resume")
    if not visible_gpus():
        raise SystemExit("No GPU detected")
    while args.wait_for_pid and pid_exists(args.wait_for_pid):
        save_status(stages, selected_seeds, "WAITING_FOR_PRIMARY_BASELINES")
        time.sleep(max(30, args.poll_seconds))

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["WANDB_MODE"] = "disabled"
    try:
        # Dependency-safe order: for each seed, train the feature-matched
        # baseline first, then freeze its curve encoder for the PCSA head.
        for stage in stages:
            for dataset in datasets(stage):
                corpus, split = corpus_and_split(stage, dataset)
                if not corpus.is_file() or not split.is_file():
                    raise FileNotFoundError(f"Missing corpus/split: {stage}/{dataset}")
                for seed in selected_seeds:
                    for model in MODELS:
                        task = (stage, dataset, model, seed)
                        if is_done(*task):
                            continue
                        if shutil.disk_usage(ROOT).free / 1024**3 < 20:
                            raise RuntimeError("Free disk is below the 20 GiB safety floor")
                        save_status(stages, selected_seeds, "RUNNING", task)
                        print(f"START {'/'.join(map(str, task))}", flush=True)
                        code = subprocess.run(
                            command(
                                *task,
                                num_workers=args.num_workers,
                                prefetch_factor=args.prefetch_factor,
                            ),
                            cwd=ROOT,
                            env=env,
                        ).returncode
                        if code or not is_done(*task):
                            raise RuntimeError(
                                f"Cell failed strict validation exit={code}: {task}"
                            )
                        print(f"DONE {'/'.join(map(str, task))}", flush=True)
        final = save_status(stages, selected_seeds, "COMPLETE")
        return 0 if final["pending"] == 0 else 2
    except Exception as exc:
        save_status(stages, selected_seeds, "FAILED", error=str(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
