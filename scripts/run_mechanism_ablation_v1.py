from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import (
    DATA,
    OUTPUTS,
    ROOT,
    materialize_fold_corpus,
    read_json,
    sha256,
    visible_gpus,
    write_json,
)
from run_paper_cell import ensure_upstream


SEED = 2024
LI_DATASETS = (
    "CALCE", "HUST", "ISU_ILCC", "MATR", "MICH",
    "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR",
)
CROSSCHEM_TARGETS = ("Na-ion", "Zn-ion")
MODELS = ("A0-FM", "PCSA-NoPattern")
CONFIG = ROOT / "configs/mechanism_ablation_v1.json"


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


def feature_path(stage: str, dataset: str) -> Path:
    return OUTPUTS / stage / dataset / "_shared" / f"seed{SEED}/features/moirai_features.npz"


def is_done(stage: str, dataset: str, model: str) -> bool:
    corpus, split = corpus_and_split(stage, dataset)
    root = OUTPUTS / stage / dataset / model / f"seed{SEED}"
    marker = root / "DONE.json"
    artifact = root / "test_predictions/test_per_cell.csv"
    if not all(path.is_file() for path in (corpus, split, CONFIG, marker, artifact)):
        return False
    value = read_json(marker)
    return (
        value.get("status") == "complete"
        and value.get("seed") == SEED
        and value.get("formal_table_eligible") is False
        and value.get("evidence_scope") == "single_seed_mechanism_ablation_only"
        and value.get("data_sha256") == sha256(corpus)
        and value.get("split_sha256") == sha256(split)
        and value.get("config_sha256") == sha256(CONFIG)
        and value.get("primary_artifact_sha256") == sha256(artifact)
    )


def restore_li_features() -> None:
    audit_path = ROOT / "audit/mechanism_ablation_v1_feature_reuse.json"
    records = []
    for dataset in LI_DATASETS:
        corpus, _ = corpus_and_split("li_lodo", dataset)
        shared = OUTPUTS / "li_lodo" / dataset / "_shared" / f"seed{SEED}"
        feature = feature_path("li_lodo", dataset)
        manifest_path = shared / "features/moirai_features.manifest.json"
        lora_manifest_path = shared / "lora/run_manifest.json"
        previous_feature_manifest = read_json(manifest_path) if manifest_path.is_file() else {}
        previous_lora_manifest = read_json(lora_manifest_path) if lora_manifest_path.is_file() else {}
        reused_before_run = feature.is_file()
        lora_existed_before_run = (shared / "lora/lora_checkpoint.pt").is_file()
        lora, feature = ensure_upstream(SEED, dataset, corpus, None, "li_lodo")
        current_feature_manifest = read_json(manifest_path)
        current_lora_manifest = read_json(lora_manifest_path)
        semantic_match = all(
            previous_feature_manifest.get(key) == current_feature_manifest.get(key)
            for key in (
                "corpus_sha256", "model", "patch_size", "feature_dim",
                "selected_cycles", "extract_split", "train_channel_means",
                "train_channel_stds", "normalization",
            )
        ) and all(
            previous_lora_manifest.get(key) == current_lora_manifest.get(key)
            for key in (
                "corpus_sha256", "seed", "train_split_only", "train_batteries",
                "adjacent_cycle_pairs", "patch_size", "mask_ratio",
                "velocity_weight", "lora", "curve_mean", "curve_std",
                "physical_mean", "physical_std",
            )
        )
        records.append({
            "dataset": dataset,
            "reuse_status": (
                "reused_existing_clean_feature"
                if reused_before_run
                else "restored_deleted_clean_cache_then_reused_for_heads"
            ),
            "lora_existed_before_run": lora_existed_before_run,
            "semantic_manifest_match_to_retained_record": semantic_match,
            "previous_feature_sha256_record": previous_feature_manifest.get("output_sha256"),
            "current_feature_sha256": sha256(feature),
            "previous_lora_sha256_record": previous_lora_manifest.get("checkpoint_sha256"),
            "current_lora_sha256": sha256(lora),
            "corpus_sha256": sha256(corpus),
        })
        write_json(audit_path, {
            "status": "running",
            "seed": SEED,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "records": records,
        })
    if not all(row["semantic_manifest_match_to_retained_record"] for row in records):
        raise RuntimeError(
            "Restored Li cache differs semantically from retained clean manifests; "
            f"inspect {audit_path}"
        )
    write_json(audit_path, {
        "status": "complete",
        "seed": SEED,
        "policy": "No historical incompatible features were reused. Cache restoration is infrastructure work; only ablation heads are newly fitted after restoration.",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "records": records,
    })


def preflight_crosschem_features() -> None:
    missing = []
    for target in CROSSCHEM_TARGETS:
        corpus, split = corpus_and_split("crosschem", target)
        for path in (corpus, split, feature_path("crosschem", target)):
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise RuntimeError(f"Cross-chemistry clean features are missing: {missing}")


def tasks() -> list[tuple[str, str, str]]:
    rows = [
        ("li_lodo", dataset, model)
        for dataset in LI_DATASETS
        for model in MODELS
    ]
    rows += [
        ("crosschem", target, model)
        for target in CROSSCHEM_TARGETS
        for model in MODELS
    ]
    return rows


def run_cells(gpu: int, workers: int) -> None:
    queue = deque(row for row in tasks() if not is_done(*row))
    active: dict[int, tuple[subprocess.Popen, tuple[str, str, str]]] = {}
    failed: list[tuple[str, str, str]] = []
    while queue or active:
        for slot in range(workers):
            if slot in active or not queue:
                continue
            stage, dataset, model = queue.popleft()
            corpus, split = corpus_and_split(stage, dataset)
            command = [
                sys.executable, "scripts/run_paper_cell.py",
                "--stage", stage,
                "--dataset", dataset,
                "--model", model,
                "--seed", str(SEED),
                "--corpus", str(corpus),
                "--split-manifest", str(split),
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["WANDB_MODE"] = "disabled"
            env["PYTHONUNBUFFERED"] = "1"
            print(f"START slot={slot} {stage}/{dataset}/{model}/seed{SEED}", flush=True)
            active[slot] = (
                subprocess.Popen(command, cwd=ROOT, env=env),
                (stage, dataset, model),
            )
        time.sleep(2)
        for slot, (process, task) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            del active[slot]
            print(("DONE" if code == 0 else "FAIL") + f" slot={slot} {task}", flush=True)
            if code != 0:
                failed.append(task)
    if failed:
        raise RuntimeError(f"Mechanism cells failed: {failed}")


def status() -> dict[str, object]:
    rows = tasks()
    completed = [row for row in rows if is_done(*row)]
    return {
        "seed": SEED,
        "total": len(rows),
        "completed": len(completed),
        "pending": [row for row in rows if row not in completed],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.status:
        print(json.dumps(status(), ensure_ascii=False, indent=2))
        return 0
    if not args.resume:
        raise SystemExit("Mechanism ablation requires --resume")
    if args.gpu not in visible_gpus():
        raise SystemExit(f"GPU {args.gpu} is not visible")
    preflight_crosschem_features()
    restore_li_features()
    run_cells(args.gpu, args.workers)
    current = status()
    write_json(ROOT / "results/MECHANISM_ABLATION_V1_RUN_STATUS.json", {
        "status": "COMPLETE" if current["completed"] == current["total"] else "INCOMPLETE",
        **current,
    })
    print(json.dumps(current, ensure_ascii=False, indent=2))
    return 0 if current["completed"] == current["total"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
