"""Formal 10-fold x 3-seed Minimal-REL-TRUE No-LoRA evaluation.

The feature cache is the already audited original frozen Moirai cache from
``battery-tsfm-bdtf-paper/artifacts/no_lora/seed42``.  The cache seed is fixed
because it identifies the frozen representation; 42/2024/3407 are downstream
head-training seeds.  Each cell trains with validation only, writes an explicit
validation lock, and then runs one separate outer-test evaluator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


from recompute_minimal_rel_true_no_lora_metric import (
    aggregate as aggregate_corrected_metric,
    write_report as write_corrected_report,
)


ROOT = Path(__file__).resolve().parents[1]
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"
SPLIT_ROOT = ROOT / "data" / "paper_canonical_data_v1" / "splits" / "li_lodo"
PROBE = ROOT / "scripts" / "run_pcsa_minimal_model_r4.py"
EVALUATOR = ROOT / "scripts" / "evaluate_minimal_rel_true_no_lora_outer.py"
MODEL = ROOT / "src" / "models" / "pcsa_minimality_r4" / "model.py"
DEGRADATION_MODEL = ROOT / "src" / "models" / "degradation_queryformer" / "model.py"
PROMPT = ROOT.parent / "PCSA_MINIMALITY_ATTRIBUTION_R4_Codex_Prompt.md"
OUT_ROOT = ROOT / "results" / "pcsa_minimal_rel_true_no_lora_formal"
STATUS = OUT_ROOT / "STATUS.json"
PROTOCOL = OUT_ROOT / "PROTOCOL.json"
SUMMARY = OUT_ROOT / "FORMAL_SUMMARY.json"
REPORT = OUT_ROOT / "FORMAL_REPORT.md"
PER_CELL = OUT_ROOT / "per_cell.csv"
FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEEDS = (42, 2024, 3407)
PROTOCOL_NAME = "PCSA_MINIMAL_REL_TRUE_NO_LORA_FORMAL_V1"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def feature_path(fold: str) -> Path:
    return FEATURE_ROOT / fold / "features" / "moirai_features.npz"


def target_path(fold: str, seed: int) -> Path:
    return OUT_ROOT / fold / f"seed{seed}"


def cell_key(fold: str, seed: int) -> str:
    return f"{fold}/seed{seed}"


def verify_feature_cache(fold: str) -> dict[str, Any]:
    path = feature_path(fold)
    manifest_path = path.with_suffix(".manifest.json")
    if not path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Missing No-LoRA feature or manifest for {fold}: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_hash = sha256(path)
    expected_output = str(path.relative_to(ROOT.parent / "battery-tsfm-bdtf-paper")).replace("\\", "/")
    audit = manifest.get("backbone_parameter_audit") or {}
    required = {
        "status": manifest.get("status") == "complete",
        "output_hash": manifest.get("output_sha256") == actual_hash,
        "output_path": manifest.get("output") == expected_output,
        "model": manifest.get("model") == "Salesforce/moirai-moe-1.0-R-small",
        "frozen_backbone": manifest.get("frozen_backbone") is True,
        "battery_lora_off": manifest.get("battery_lora") is None,
        "random_init_off": manifest.get("random_init_control") is None,
        "trainable_zero": audit.get("trainable_parameters") == 0,
        "lora_modules_empty": audit.get("lora_module_names") == [],
    }
    failed = [name for name, passed in required.items() if not passed]
    if failed:
        raise RuntimeError(f"No-LoRA feature audit failed for {fold}: {failed}")
    with np.load(path, allow_pickle=False) as data:
        feature_key = "backbone_cycle_features" if "backbone_cycle_features" in data.files else "moirai_cycle_features"
        required_keys = {feature_key, "split", "cycle_attn_mask", "soh_input", "soh_trajectory", "trajectory_mask"}
        missing = sorted(required_keys.difference(data.files))
        if missing:
            raise RuntimeError(f"Feature cache {fold} is missing keys: {missing}")
        split = data["split"]
        split_counts = {str(value): int(np.sum(split == value)) for value in np.unique(split)}
        shape = list(data[feature_key].shape)
    split_manifest = SPLIT_ROOT / f"{fold}.json"
    if not split_manifest.is_file():
        raise FileNotFoundError(split_manifest)
    return {
        "fold": fold,
        "feature_path": str(path),
        "feature_sha256": actual_hash,
        "feature_manifest_path": str(manifest_path),
        "feature_manifest_sha256": sha256(manifest_path),
        "feature_key": feature_key,
        "feature_shape": shape,
        "split_counts": split_counts,
        "corpus_sha256": manifest.get("corpus_sha256"),
        "split_path": str(split_manifest),
        "split_sha256": sha256(split_manifest),
        "backbone": manifest.get("model"),
        "backbone_parameters": manifest.get("model_parameters"),
        "feature_cache_seed": 42,
        "checks": required,
    }


def source_hashes() -> dict[str, str]:
    return {
        "probe.py": sha256(PROBE),
        "evaluator.py": sha256(EVALUATOR),
        "minimal_model.py": sha256(MODEL),
        "degradation_queryformer_model.py": sha256(DEGRADATION_MODEL),
        "prompt": sha256(PROMPT),
    }


def precheck() -> dict[str, Any]:
    caches = {fold: verify_feature_cache(fold) for fold in FOLDS}
    protocol = {
        "protocol": PROTOCOL_NAME,
        "status": "LOCKED",
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "fit_count": len(FOLDS) * len(SEEDS),
        "outer_test": "sealed_until_validation_lock_then_one_shot",
        "metric_definition": (
            "per-battery K=100 MAPE over trajectory slice [100:eol); "
            "seed-average per battery; dataset mean; equal-weight 10-dataset macro"
        ),
        "metric_aggregation": {
            "battery_level": "mean absolute percentage error over each battery's future SOH points",
            "seed_level": "mean across seeds for the same battery",
            "dataset_level": "mean across held-out batteries",
            "macro_level": "equal mean over the 10 held-out datasets",
        },
        "feature_source": "original_frozen_moirai_no_lora",
        "feature_cache_root": str(FEATURE_ROOT),
        "feature_cache_seed": 42,
        "downstream_seed_semantics": "42/2024/3407 affect only the downstream minimal head training",
        "model": {
            "name": "Minimal-REL-TRUE",
            "trajectory_baseline": "last_soh",
            "anchor_source": "current_visible_soh",
            "hidden_dim": 128,
            "anchor_count": 128,
            "temporal_layers": 2,
            "dropout": 0.2,
            "batch_size": 512,
            "learning_rate": 0.0005,
            "epochs": 40,
            "patience": 15,
            "selection_metric": "context_100_mape_percent",
            "amp": "on",
            "deterministic_strict": True,
            "test_evaluation": "separate evaluator after validation lock",
        },
        "source_hashes": source_hashes(),
        "feature_caches": caches,
        "created_at": now(),
    }
    write_json(PROTOCOL, protocol)
    return protocol


def formal_done(target: Path, cache: dict[str, Any], seed: int) -> bool:
    marker = target / "FORMAL_DONE.json"
    metrics = target / "outer_test_metrics.json"
    summary = target / "summary.json"
    best = target / "best_model.pt"
    if not all(path.is_file() for path in (marker, metrics, summary, best)):
        return False
    try:
        done = json.loads(marker.read_text(encoding="utf-8"))
        payload = json.loads(metrics.read_text(encoding="utf-8"))
        train_summary = json.loads(summary.read_text(encoding="utf-8"))
        return (
            done.get("status") == "complete"
            and done.get("protocol") == PROTOCOL_NAME
            and done.get("fold") == cache["fold"]
            and done.get("seed") == seed
            and done.get("feature_sha256") == cache["feature_sha256"]
            and payload.get("status") == "complete"
            and payload.get("test_status")
            in {
                "evaluated_once_after_validation_lock",
                "metric_recomputed_posthoc_from_existing_sealed_checkpoint",
            }
            and train_summary.get("test_status") == "sealed_not_evaluated"
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def training_command(cache: dict[str, Any], target: Path, seed: int) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(PROBE),
        "--feature-path",
        cache["feature_path"],
        "--output-root",
        str(target),
        "--seed",
        str(seed),
        "--trajectory-baseline",
        "last_soh",
        "--epochs",
        "40",
        "--patience",
        "15",
        "--batch-size",
        "512",
        "--learning-rate",
        "0.0005",
        "--hidden-dim",
        "128",
        "--anchor-count",
        "128",
        "--temporal-layers",
        "2",
        "--dropout",
        "0.2",
        "--selection-metric",
        "context_100_mape_percent",
        "--skip-test",
        "--deterministic-strict",
        "--amp",
        "on",
        "--training-fingerprint-path",
        str(target / "training_fingerprint.json"),
    ]


def evaluator_command(cache: dict[str, Any], target: Path, seed: int) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(EVALUATOR),
        "--feature-path",
        cache["feature_path"],
        "--output-root",
        str(target),
        "--seed",
        str(seed),
        "--batch-size",
        "512",
        "--deterministic-strict",
        "--amp",
        "on",
    ]


def run_cell(fold: str, seed: int) -> int:
    cache = verify_feature_cache(fold)
    target = target_path(fold, seed)
    target.mkdir(parents=True, exist_ok=True)
    if formal_done(target, cache, seed):
        return 0
    for stale in (target / "FORMAL_DONE.json", target / "outer_test_metrics.json", target / "VALIDATION_LOCK.json"):
        if stale.exists():
            stale.unlink()
    log_path = target / "formal_cell.log"
    environment = os.environ.copy()
    environment.update({"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled"})
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\nCELL_START {now()} fold={fold} seed={seed}\n")
        log.write(json.dumps({"command": training_command(cache, target, seed)}, ensure_ascii=False) + "\n")
        log.flush()
        train = subprocess.run(training_command(cache, target, seed), cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        if train.returncode != 0:
            write_json(target / "runner_status.json", {"status": "training_failed", "returncode": train.returncode, "at": now()})
            return train.returncode or 1
        summary_path = target / "summary.json"
        if not summary_path.is_file():
            raise RuntimeError(f"Training returned 0 without summary: {target}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("test_status") != "sealed_not_evaluated" or summary.get("outer_test") != "sealed":
            raise RuntimeError(f"Training phase did not keep outer test sealed: {target}")
        lock_payload = {
            "status": "locked",
            "protocol": PROTOCOL_NAME,
            "fold": fold,
            "seed": seed,
            "feature_sha256": cache["feature_sha256"],
            "best_model_sha256": sha256(target / "best_model.pt"),
            "selection_metric": "context_100_mape_percent",
            "best_epoch": summary.get("best_epoch"),
            "validation_metrics": {key: value for key, value in summary.items() if key.startswith("val_")},
            "test_accessed": False,
            "locked_at": now(),
            "outer_test": "sealed_until_this_lock",
        }
        write_json(target / "VALIDATION_LOCK.json", lock_payload)
        log.write(f"VALIDATION_LOCK_WRITTEN {now()}\n")
        log.flush()
        log.write(json.dumps({"command": evaluator_command(cache, target, seed)}, ensure_ascii=False) + "\n")
        log.flush()
        test = subprocess.run(evaluator_command(cache, target, seed), cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        if test.returncode != 0:
            write_json(target / "runner_status.json", {"status": "outer_test_failed", "returncode": test.returncode, "at": now()})
            return test.returncode or 1
        metrics_path = target / "outer_test_metrics.json"
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        if payload.get("test_status") not in {
            "evaluated_once_after_validation_lock",
            "metric_recomputed_posthoc_from_existing_sealed_checkpoint",
        }:
            raise RuntimeError(f"Outer-test evaluator did not produce a valid post-lock audit: {target}")
        done = {
            "status": "complete",
            "protocol": PROTOCOL_NAME,
            "fold": fold,
            "seed": seed,
            "feature_sha256": cache["feature_sha256"],
            "best_model_sha256": sha256(target / "best_model.pt"),
            "outer_test_metrics_sha256": sha256(metrics_path),
            "validation_lock_sha256": sha256(target / "VALIDATION_LOCK.json"),
            "test_accessed_after_validation_lock": True,
            "completed_at": now(),
        }
        write_json(target / "FORMAL_DONE.json", done)
        write_json(target / "runner_status.json", {"status": "complete", "returncode": 0, "at": now()})
        log.write(f"CELL_COMPLETE {now()}\n")
    return 0


def cell_command(fold: str, seed: int) -> list[str]:
    return [sys.executable, "-u", str(Path(__file__).resolve()), "--cell", fold, "--seed", str(seed)]


def is_oom_log(path: Path) -> bool:
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="replace").lower()
    return any(token in text for token in ("out of memory", "cublas_status_alloc_failed", "cuda error", "winerror 1455", "pagefile"))


def aggregate(caches: dict[str, dict[str, Any]]) -> dict[str, Any]:
    payloads: list[tuple[str, int, dict[str, Any]]] = []
    for fold in FOLDS:
        for seed in SEEDS:
            target = target_path(fold, seed)
            payload = json.loads((target / "outer_test_metrics.json").read_text(encoding="utf-8"))
            payloads.append((fold, seed, payload))
    if all("battery_metrics" in payload for _, _, payload in payloads):
        result = aggregate_corrected_metric(payloads, OUT_ROOT)
        write_corrected_report(result, OUT_ROOT)
        result["protocol_sha256"] = sha256(PROTOCOL)
        return result

    rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        for seed in SEEDS:
            target = target_path(fold, seed)
            payload = json.loads((target / "outer_test_metrics.json").read_text(encoding="utf-8"))
            metrics = payload["test_metrics"]
            rows.append({
                "fold": fold,
                "seed": seed,
                "feature_cache_seed": 42,
                "feature_sha256": caches[fold]["feature_sha256"],
                "test_batteries": payload["test_batteries"],
                "test_prefix_samples": payload["test_prefix_samples"],
                "test_mape_percent": metrics.get("mape_percent"),
                "test_context_100_mape_percent": metrics.get("context_100_mape_percent"),
                "test_mae": metrics.get("mae"),
                "test_rmse": metrics.get("rmse"),
            })
    by_context = np.array([row["test_context_100_mape_percent"] for row in rows], dtype=float)
    by_mape = np.array([row["test_mape_percent"] for row in rows], dtype=float)
    fold_summary = []
    for fold in FOLDS:
        values = np.array([row["test_context_100_mape_percent"] for row in rows if row["fold"] == fold], dtype=float)
        fold_summary.append({"fold": fold, "n_seeds": int(values.size), "seed_macro_context_100_mape_percent": float(values.mean()), "seed_std_context_100_mape_percent": float(values.std(ddof=0))})
    seed_summary = []
    for seed in SEEDS:
        values = np.array([row["test_context_100_mape_percent"] for row in rows if row["seed"] == seed], dtype=float)
        seed_summary.append({"seed": seed, "n_folds": int(values.size), "fold_macro_context_100_mape_percent": float(values.mean()), "fold_std_context_100_mape_percent": float(values.std(ddof=0))})
    result = {
        "protocol": PROTOCOL_NAME,
        "status": "COMPLETE",
        "outer_test": "evaluated_once_after_validation_lock",
        "fit_count": len(rows),
        "fold_count": len(FOLDS),
        "seed_count": len(SEEDS),
        "feature_source": "original_frozen_moirai_no_lora",
        "feature_cache_seed": 42,
        "metrics": {
            "cell_macro_context_100_mape_percent": float(by_context.mean()),
            "cell_std_context_100_mape_percent": float(by_context.std(ddof=0)),
            "cell_macro_mape_percent": float(by_mape.mean()),
            "cell_std_mape_percent": float(by_mape.std(ddof=0)),
        },
        "fold_summary": fold_summary,
        "seed_summary": seed_summary,
        "rows": rows,
        "protocol_sha256": sha256(PROTOCOL),
        "completed_at": now(),
    }
    write_json(SUMMARY, result)
    with PER_CELL.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = [
        f"# {PROTOCOL_NAME}",
        "",
        "- status: **COMPLETE**",
        "- outer test: evaluated once after a validation lock for each cell",
        "- folds: 10 Li-ion verified datasets",
        "- downstream seeds: 42, 2024, 3407",
        "- feature source: original frozen Moirai, Battery-adapter/LoRA OFF",
        f"- feature cache root: `{FEATURE_ROOT}`",
        "",
        "## Macro outer-test results",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Cell macro K=100 MAPE (%) | {result['metrics']['cell_macro_context_100_mape_percent']:.6f} |",
        f"| Cell std K=100 MAPE (pp) | {result['metrics']['cell_std_context_100_mape_percent']:.6f} |",
        f"| Cell macro all-future MAPE (%) | {result['metrics']['cell_macro_mape_percent']:.6f} |",
        f"| Completed cells | {len(rows)}/30 |",
        "",
        "## Fold macro K=100 MAPE",
        "",
        "| Fold | Seed macro MAPE (%) | Seed std (pp) |",
        "|---|---:|---:|",
    ]
    report.extend(f"| {item['fold']} | {item['seed_macro_context_100_mape_percent']:.6f} | {item['seed_std_context_100_mape_percent']:.6f} |" for item in fold_summary)
    report.extend([
        "",
        "The three downstream seeds quantify uncertainty in the minimal head training while the No-LoRA Moirai representation remains fixed at feature-cache seed 42.",
        "The outer-test labels were not used for checkpoint selection; each cell has a `VALIDATION_LOCK.json` written before `outer_test_metrics.json`.",
    ])
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    return result


def run_matrix(workers: int) -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    protocol = precheck()
    caches = protocol["feature_caches"]
    tasks = [(fold, seed) for fold in FOLDS for seed in SEEDS]
    queue = [task for task in tasks if not formal_done(target_path(*task), caches[task[0]], task[1])]
    completed = len(tasks) - len(queue)
    active: dict[int, tuple[subprocess.Popen[bytes], tuple[str, int], Any, Path]] = {}
    attempts: dict[tuple[str, int], int] = {task: 0 for task in tasks}
    status: dict[str, Any] = {"protocol": PROTOCOL_NAME, "status": "RUNNING", "total": len(tasks), "completed": completed, "pending": len(queue), "active": [], "workers": workers, "outer_test": "sealed_until_validation_lock", "started_at": now()}
    write_json(STATUS, status)
    environment = os.environ.copy()
    environment.update({"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    while queue or active:
        while queue and len(active) < workers:
            task = queue.pop(0)
            fold, seed = task
            attempts[task] += 1
            target = target_path(fold, seed)
            target.mkdir(parents=True, exist_ok=True)
            log_path = target / "matrix_runner.log"
            log = log_path.open("a", encoding="utf-8")
            log.write(f"MATRIX_LAUNCH {now()} attempt={attempts[task]}\n")
            log.flush()
            proc = subprocess.Popen(cell_command(fold, seed), cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            active[proc.pid] = (proc, task, log, log_path)
        status["active"] = [list(task) for _, task, _, _ in active.values()]
        status["pending"] = len(queue)
        write_json(STATUS, status)
        time.sleep(2)
        for pid, (proc, task, log, log_path) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            del active[pid]
            fold, seed = task
            target = target_path(fold, seed)
            if code == 0 and formal_done(target, caches[fold], seed):
                completed += 1
                status["completed"] = completed
                continue
            if attempts[task] < 2:
                queue.insert(0, task)
                workers = 1
                status["workers"] = workers
                status["retry"] = {"task": list(task), "returncode": code, "oom_or_resource": is_oom_log(log_path)}
                continue
            status.update({"status": "FAILED", "failure": list(task), "returncode": code, "completed": completed, "pending": len(queue), "active": [list(item[1]) for item in active.values()]})
            write_json(STATUS, status)
            return 1
    result = aggregate(caches)
    status.update({"status": "COMPLETE", "completed": result["fit_count"], "pending": 0, "active": [], "outer_test": result["outer_test"], "completed_at": now()})
    write_json(STATUS, status)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cell", choices=FOLDS, default=None)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=None)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        if STATUS.is_file():
            print(STATUS.read_text(encoding="utf-8"))
            return 0
        print(json.dumps({"status": "NOT_STARTED", "path": str(STATUS)}, indent=2))
        return 0
    if args.cell is not None:
        if args.seed is None:
            raise SystemExit("--cell requires --seed")
        return run_cell(args.cell, args.seed)
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    return run_matrix(args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
