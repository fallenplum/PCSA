"""Run the matched seed-42 Li-ion LODO Full-NoLoRA ablation.

The script freezes the protocol manifest before starting any model process,
then resumes fold-by-fold through the existing paper-cell entrypoint.  It does
not alter the formal Full outputs; those are audited and reused as the paired
reference for the final comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "paper_canonical_data_v1"
RESULTS = ROOT / "results" / "no_lora_seed42"
AUDIT = ROOT / "reports" / "no_lora_audit"
_BUNDLED_PROMPT = ROOT / "reports" / "no_lora_audit" / "NO_LORA_SEED42_experiment_prompt.md"
PROMPT = _BUNDLED_PROMPT if _BUNDLED_PROMPT.is_file() else ROOT.parent / "NO_LORA_SEED42_experiment_prompt.md"
SEED = 42
DATASETS = (
    "CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL",
    "Stanford_2", "Tongji", "UL_PUR",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, text=True, capture_output=True, check=False
    )
    return result.stdout.strip()


def full_audit(dataset: str) -> dict[str, Any]:
    fold = DATA / "splits" / "li_lodo" / f"{dataset}.json"
    corpus = ROOT / "cache" / "fold_corpora" / f"{dataset}.npz"
    root = ROOT / "outputs" / "li_lodo" / dataset / "Full" / f"seed{SEED}"
    required = {
        "done": root / "DONE.json",
        "validation_lock": root / "VALIDATION_LOCK.json",
        "test_opened": root / "TEST_OPENED.json",
        "test_per_cell": root / "test_predictions" / "test_per_cell.csv",
        "test_per_family": root / "test_predictions" / "test_per_family.csv",
        "test_summary": root / "test_predictions" / "summary.json",
        "head_summary": root / "head" / "summary.json",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    done = read_json(required["done"]) if required["done"].is_file() else {}
    lock = read_json(required["validation_lock"]) if required["validation_lock"].is_file() else {}
    head = read_json(required["head_summary"]) if required["head_summary"].is_file() else {}
    return {
        "dataset": dataset,
        "corpus": str(corpus.relative_to(ROOT)).replace("\\", "/"),
        "corpus_sha256": sha256(corpus) if corpus.is_file() else None,
        "split": str(fold.relative_to(ROOT)).replace("\\", "/"),
        "split_sha256": sha256(fold) if fold.is_file() else None,
        "output_root": str(root.relative_to(ROOT)).replace("\\", "/"),
        "required_artifacts": {name: str(path.relative_to(ROOT)).replace("\\", "/") for name, path in required.items()},
        "missing_artifacts": missing,
        "done_status": done.get("status"),
        "formal_table_eligible": done.get("formal_table_eligible"),
        "validation_test_accessed": lock.get("test_accessed"),
        "head_test_status": head.get("test_status"),
        "head_selection_metric": head.get("selection_metric"),
        "head_architecture": head.get("model"),
        "status": "PASS" if not missing and done.get("status") == "complete" and lock.get("test_accessed") is False and head.get("test_status") == "sealed_not_evaluated" else "FAIL",
    }


def make_manifest() -> dict[str, Any]:
    index = DATA / "splits" / "li_lodo" / "INDEX.json"
    protocol = ROOT / "configs" / "protocol" / "li_lodo_k100.yaml"
    models = ROOT / "configs" / "paper_models.json"
    prompt_hash = sha256(PROMPT) if PROMPT.is_file() else None
    full = [full_audit(dataset) for dataset in DATASETS]
    failed_full = [row["dataset"] for row in full if row["status"] != "PASS"]
    manifest = {
        "status": "AUDIT_PASS" if not failed_full else "AUDIT_FAIL",
        "experiment": "NO_LORA_SEED42",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "scope": "Li-ion 10 verified datasets, one seed, LODO K=100",
        "prompt": str(PROMPT.relative_to(ROOT)).replace("\\", "/") if PROMPT.is_file() and PROMPT.is_relative_to(ROOT) else (PROMPT.name if PROMPT.is_file() else None),
        "prompt_sha256": prompt_hash,
        "source_git_commit": git_value("rev-parse", "HEAD"),
        "source_git_dirty": bool(git_value("status", "--porcelain")),
        "protocol": {
            "config": str(protocol.relative_to(ROOT)).replace("\\", "/"),
            "config_sha256": sha256(protocol),
            "visible_cycles": 100,
            "prediction_cycle": "101_to_EOL",
            "split_unit": "verified_dataset",
            "test_policy": "sealed_until_validation_lock_then_one_shot",
            "primary_metric": "per_battery_mape_then_equal_dataset_macro",
            "dataset_index": str(index.relative_to(ROOT)).replace("\\", "/"),
            "dataset_index_sha256": sha256(index),
            "canonical_manifest": str((DATA / "MANIFEST.json").relative_to(ROOT)).replace("\\", "/"),
            "canonical_manifest_sha256": sha256(DATA / "MANIFEST.json"),
        },
        "matched_groups": {
            "Full": {
                "backbone": "Moirai-MoE",
                "battery_lora": "continued_pretraining_qv_lora",
                "pcsa": "Full",
                "source": "existing_formal_outputs_reused_after_audit",
            },
            "Full-NoLoRA": {
                "backbone": "original_frozen_pretrained_Moirai-MoE",
                "battery_lora": "OFF_no_lora_modules_no_CPT",
                "pcsa": "NEW_same_Full_PCsa_head",
                "feature_cache": "artifacts/no_lora/seed42/<heldout_dataset>/features/",
            },
            "only_variable": "Battery-LoRA ON versus OFF",
        },
        "locked_head_config": {
            "config": str(models.relative_to(ROOT)).replace("\\", "/"),
            "config_sha256": sha256(models),
            "hidden_dim": 128,
            "temporal_layers": 2,
            "n_heads": 4,
            "pattern_dim": 12,
            "state_dim": 11,
            "stage_pyramid_bins": [1, 4, 8],
            "anchor_count": 128,
            "trajectory_decoder": "dual_coordinate",
            "trajectory_baseline": "last_soh",
            "adapter_variant": "stage_conditioned_pattern",
            "epochs": 40,
            "patience": 15,
            "batch_size": 512,
            "learning_rate": 0.0005,
            "optimizer": "AdamW(weight_decay=0.01)",
            "selection_metric": "family_macro_mape_percent",
            "max_horizon": 5000,
            "target_mask": "reconstructed_per_prefix_context_to_eol_v2",
        },
        "full_reference_audit": full,
        "full_reference_failed_datasets": failed_full,
        "leakage_controls": {
            "heldout_dataset_excluded_from_head_train_val": True,
            "normalization_fit_on_fold_train_only": True,
            "outer_test_sealed_until_validation_lock": True,
            "outer_test_opened_once_after_validation_lock": True,
            "no_lora_features_fold_specific": True,
        },
        "run_state": {"completed": [], "failed": [], "started": None, "finished": None},
    }
    return manifest


def run_fold(dataset: str, gpu: str) -> None:
    corpus = ROOT / "cache" / "fold_corpora" / f"{dataset}.npz"
    split = DATA / "splits" / "li_lodo" / f"{dataset}.json"
    log = RESULTS / "logs" / f"{dataset}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "scripts/run_paper_cell.py",
        "--stage", "li_lodo", "--dataset", dataset,
        "--model", "Moirai-NoLoRA-PCSA", "--seed", str(SEED),
        "--corpus", str(corpus), "--split-manifest", str(split),
    ]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["WANDB_MODE"] = "disabled"
    env["CUDA_VISIBLE_DEVICES"] = gpu
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\nCOMMAND " + json.dumps(command) + "\n")
        handle.flush()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{dataset} failed with exit code {result.returncode}; see {log}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--start-from", default="")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    manifest_path = AUDIT / "experiment_manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if manifest.get("status") != "AUDIT_PASS":
            raise SystemExit("Refusing to run: existing experiment manifest is not AUDIT_PASS")
    else:
        manifest = make_manifest()
        write_json(manifest_path, manifest)
        if manifest["status"] != "AUDIT_PASS":
            raise SystemExit("Pre-run Full audit failed; inspect reports/no_lora_audit/experiment_manifest.json")
    completed = set(manifest.get("run_state", {}).get("completed", []))
    if args.start_from:
        start = DATASETS.index(args.start_from)
        targets = DATASETS[start:]
    else:
        targets = DATASETS
    manifest["run_state"]["started"] = manifest["run_state"].get("started") or datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)
    for dataset in targets:
        if dataset in completed:
            print(f"SKIP complete {dataset}", flush=True)
            continue
        print(f"START {dataset}/Moirai-NoLoRA-PCSA/seed{SEED}", flush=True)
        try:
            run_fold(dataset, args.gpu)
        except Exception as exc:
            manifest["run_state"].setdefault("failed", []).append({"dataset": dataset, "error": str(exc), "at": datetime.now(timezone.utc).isoformat()})
            write_json(manifest_path, manifest)
            raise
        manifest["run_state"].setdefault("completed", []).append(dataset)
        manifest["run_state"]["completed"] = sorted(set(manifest["run_state"]["completed"]), key=DATASETS.index)
        write_json(manifest_path, manifest)
        print(f"COMPLETE {dataset}", flush=True)
    if set(manifest["run_state"]["completed"]) == set(DATASETS):
        manifest["run_state"]["finished"] = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "RUN_COMPLETE"
        write_json(manifest_path, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
