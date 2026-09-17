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


SELECTED_MODELS = ("BatteryMFormer", "CPTransformer", "iTransformer")
PAIR_MODELS = ("BatteryMFormer", "iTransformer")
STAGES = ("li_lodo", "crosschem")
TARGETS = ("Na-ion", "Zn-ion")
STATUS_PATH = ROOT / "results/SELECTED_BASELINES_LOCAL_STATUS.json"
LOG_PATH = ROOT / "logs/selected_baselines_local.log"
MIN_PARALLEL_FREE_MIB = 5500


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def protocol_path(stage: str) -> Path:
    return ROOT / (
        "configs/protocol/li_lodo_k100.yaml"
        if stage == "li_lodo"
        else "configs/protocol/crosschem_k100.yaml"
    )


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


def output_dir(stage: str, dataset: str, model: str, seed: int) -> Path:
    return OUTPUTS / stage / dataset / model / f"seed{seed}"


def is_done(stage: str, dataset: str, model: str, seed: int) -> bool:
    root = output_dir(stage, dataset, model, seed)
    marker = root / "DONE.json"
    corpus, split = corpus_and_split(stage, dataset)
    config = ROOT / "configs/baselines.json"
    if not all(path.is_file() for path in (marker, corpus, split, config)):
        return False
    value = read_json(marker)
    artifact = ROOT / value.get("primary_artifact", "__missing__")
    return (
        value.get("status") == "complete"
        and value.get("formal_table_eligible") is True
        and value.get("data_sha256") == sha256(corpus)
        and value.get("split_sha256") == sha256(split)
        and value.get("config_sha256") == sha256(config)
        and artifact.is_file()
        and value.get("primary_artifact_sha256") == sha256(artifact)
    )


def rows(stages: tuple[str, ...]) -> list[tuple[str, str, str, int]]:
    return [
        (stage, dataset, model, seed)
        for stage in stages
        for dataset in datasets(stage)
        for model in SELECTED_MODELS
        for seed in SEEDS
    ]


def free_gib() -> float:
    return shutil.disk_usage(ROOT).free / 1024**3


def gpu_free_mib(gpu: int) -> int | None:
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(result.stdout.strip().splitlines()[0])
    except (IndexError, ValueError):
        return None


def status_payload(
    stages: tuple[str, ...],
    state: str,
    active: list[tuple[str, str, str, int]] | None = None,
    error: str | None = None,
) -> dict[str, object]:
    selected = rows(stages)
    completed = [row for row in selected if is_done(*row)]
    return {
        "status": state,
        "updated_at": utc_now(),
        "orchestrator_pid": os.getpid(),
        "protocol_scope": {
            "context_cycles": 100,
            "models": list(SELECTED_MODELS),
            "seeds": list(SEEDS),
            "stages": list(stages),
            "protocol_sha256": {
                stage: sha256(protocol_path(stage)) for stage in stages
            },
            "baseline_config_sha256": sha256(ROOT / "configs/baselines.json"),
        },
        "total": len(selected),
        "completed": len(completed),
        "pending": len(selected) - len(completed),
        "active": [list(row) for row in (active or [])],
        "free_disk_gib": round(free_gib(), 3),
        "error": error,
    }


def save_status(
    stages: tuple[str, ...],
    state: str,
    active: list[tuple[str, str, str, int]] | None = None,
    error: str | None = None,
) -> None:
    payload = status_payload(stages, state, active, error)
    write_json(STATUS_PATH, payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def cell_command(stage: str, dataset: str, model: str, seed: int) -> list[str]:
    command = [
        sys.executable,
        "scripts/run_paper_cell.py",
        "--stage",
        stage,
        "--dataset",
        dataset,
        "--model",
        model,
        "--seed",
        str(seed),
    ]
    if stage == "crosschem":
        corpus, split = corpus_and_split(stage, dataset)
        command.extend(["--corpus", str(corpus), "--split-manifest", str(split)])
    return command


def child_env(gpu: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["WANDB_MODE"] = "disabled"
    return env


def run_serial(
    task: tuple[str, str, str, int], gpu: int, stages: tuple[str, ...]
) -> None:
    if is_done(*task):
        return
    if free_gib() < 20:
        raise RuntimeError("Free disk is below the 20 GiB safety floor")
    save_status(stages, "RUNNING", [task])
    print(f"START serial gpu={gpu} {'/'.join(map(str, task))}", flush=True)
    code = subprocess.run(cell_command(*task), cwd=ROOT, env=child_env(gpu)).returncode
    if code:
        raise RuntimeError(f"Cell failed with exit code {code}: {task}")
    if not is_done(*task):
        raise RuntimeError(f"Cell exited successfully but strict DONE validation failed: {task}")
    print(f"DONE serial gpu={gpu} {'/'.join(map(str, task))}", flush=True)


def run_pair(
    tasks: list[tuple[str, str, str, int]],
    gpu: int,
    stages: tuple[str, ...],
    allow_parallel: bool,
) -> None:
    pending = [task for task in tasks if not is_done(*task)]
    if not pending:
        return
    available = gpu_free_mib(gpu)
    parallel = allow_parallel and len(pending) > 1 and (
        available is not None and available >= MIN_PARALLEL_FREE_MIB
    )
    if not parallel:
        for task in pending:
            run_serial(task, gpu, stages)
        return
    if free_gib() < 20:
        raise RuntimeError("Free disk is below the 20 GiB safety floor")
    save_status(stages, "RUNNING", pending)
    processes: list[tuple[subprocess.Popen[bytes], tuple[str, str, str, int]]] = []
    for task in pending:
        print(f"START paired gpu={gpu} {'/'.join(map(str, task))}", flush=True)
        processes.append(
            (subprocess.Popen(cell_command(*task), cwd=ROOT, env=child_env(gpu)), task)
        )
    failures: list[tuple[tuple[str, str, str, int], int]] = []
    for process, task in processes:
        code = process.wait()
        if code or not is_done(*task):
            failures.append((task, code))
        else:
            print(f"DONE paired gpu={gpu} {'/'.join(map(str, task))}", flush=True)
    if failures:
        raise RuntimeError(f"Paired cells failed strict validation: {failures}")


def run_pair_queues(
    tasks: list[tuple[str, str, str, int]],
    gpu: int,
    stages: tuple[str, ...],
    allow_parallel: bool,
) -> None:
    """Keep one BatteryMFormer and one iTransformer cell active when safe.

    The former per-seed pairing waited for both children before launching the
    next seed, leaving the GPU under-filled whenever one model finished early.
    Fixed per-model queues preserve the validated two-process memory envelope
    while immediately refilling the freed slot.
    """
    pending = [task for task in tasks if not is_done(*task)]
    if not pending:
        return
    available = gpu_free_mib(gpu)
    parallel = allow_parallel and available is not None and (
        available >= MIN_PARALLEL_FREE_MIB
    )
    if not parallel:
        for task in pending:
            run_serial(task, gpu, stages)
        return
    if free_gib() < 20:
        raise RuntimeError("Free disk is below the 20 GiB safety floor")

    queues = {
        model: [task for task in pending if task[2] == model]
        for model in PAIR_MODELS
    }
    active: dict[str, tuple[subprocess.Popen[bytes], tuple[str, str, str, int]]] = {}
    while any(queues.values()) or active:
        for model in PAIR_MODELS:
            if model in active or not queues[model]:
                continue
            task = queues[model].pop(0)
            if is_done(*task):
                continue
            print(f"START queued-pair gpu={gpu} {'/'.join(map(str, task))}", flush=True)
            active[model] = (
                subprocess.Popen(cell_command(*task), cwd=ROOT, env=child_env(gpu)),
                task,
            )
        save_status(stages, "RUNNING", [item[1] for item in active.values()])
        finished: list[str] = []
        for model, (process, task) in active.items():
            code = process.poll()
            if code is None:
                continue
            if code or not is_done(*task):
                raise RuntimeError(
                    f"Queued pair cell failed strict validation: {task}, exit={code}"
                )
            print(f"DONE queued-pair gpu={gpu} {'/'.join(map(str, task))}", flush=True)
            finished.append(model)
        for model in finished:
            del active[model]
        if active and not finished:
            time.sleep(5)


def purge_completed_cache(dataset: str, seed: int) -> tuple[int, int]:
    cache_root = (ROOT / "cache/official").resolve()
    if not cache_root.is_dir():
        return 0, 0
    suffix = f"_splitpaper_lodo_{dataset}.pkl"
    candidates = [
        path.resolve()
        for path in cache_root.iterdir()
        if path.is_file()
        and path.name.startswith(f"Li_ion_{seed}_")
        and path.name.endswith(suffix)
    ]
    removed_bytes = 0
    for path in candidates:
        if path.parent != cache_root:
            raise RuntimeError(f"Unsafe cache target: {path}")
        removed_bytes += path.stat().st_size
        path.unlink()
    return len(candidates), removed_bytes


def validate_protocols(stages: tuple[str, ...]) -> None:
    expected = {
        "li_lodo": ("protocol: paper_lodo_v1", "visible_cycles: 100"),
        "crosschem": (
            "protocol: paper_crosschem_v1",
            "visible_cycles: 100",
            "target_training_labels: 0",
            "target_selection_labels: 0",
        ),
    }
    for stage in stages:
        path = protocol_path(stage)
        if not path.is_file():
            raise RuntimeError(f"Missing locked protocol: {path}")
        content = path.read_text(encoding="utf-8")
        missing = [token for token in expected[stage] if token not in content]
        if missing:
            raise RuntimeError(f"Locked protocol validation failed for {stage}: {missing}")
    if tuple(SEEDS) != (42, 2024, 3407):
        raise RuntimeError(f"Paper seeds drifted: {SEEDS}")
    configs = read_json(ROOT / "configs/baselines.json")
    if not all(model in configs for model in SELECTED_MODELS):
        raise RuntimeError("Selected baseline config is incomplete")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--no-parallel", action="store_true")
    parser.add_argument("--keep-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stages = STAGES if args.stage == "all" else (args.stage,)
    validate_protocols(stages)
    if "crosschem" in stages:
        subprocess.run(
            [sys.executable, "scripts/build_crosschem_splits.py"], cwd=ROOT, check=True
        )
    if args.status or args.dry_run:
        payload = status_payload(stages, "STATUS")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if not args.resume:
        raise SystemExit("Formal selected-baseline matrix requires explicit --resume")
    gpus = visible_gpus() if args.gpus == "auto" else [int(args.gpus.split(",")[0])]
    if not gpus:
        raise SystemExit("No GPU detected")
    gpu = gpus[0]
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        save_status(stages, "RUNNING")
        for stage in stages:
            for dataset in datasets(stage):
                corpus, split = corpus_and_split(stage, dataset)
                if not corpus.is_file() or not split.is_file():
                    raise RuntimeError(f"Missing corpus/split for {stage}/{dataset}")
                paired = [
                    (stage, dataset, model, seed)
                    for model in PAIR_MODELS
                    for seed in SEEDS
                ]
                run_pair_queues(paired, gpu, stages, not args.no_parallel)
                for seed in SEEDS:
                    cp_task = (stage, dataset, "CPTransformer", seed)
                    run_serial(cp_task, gpu, stages)
                    seed_pair = [
                        (stage, dataset, model, seed) for model in PAIR_MODELS
                    ]
                    if all(is_done(*task) for task in [cp_task, *seed_pair]) and not args.keep_cache:
                        count, removed = purge_completed_cache(dataset, seed)
                        print(
                            f"CACHE_PURGE dataset={dataset} seed={seed} files={count} "
                            f"gib={removed / 1024**3:.3f}",
                            flush=True,
                        )
        final = status_payload(stages, "COMPLETE")
        write_json(STATUS_PATH, final)
        print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)
        return 0 if final["pending"] == 0 else 2
    except Exception as exc:
        save_status(stages, "FAILED", error=str(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
