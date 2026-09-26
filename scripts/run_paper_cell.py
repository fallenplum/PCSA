from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
from paper_bdtf.core import (
    DATA, ROOT, cell_dir, git_value, materialize_fold_corpus, read_json, sha256,
    split_manifest, write_json,
)


BASELINES = {
    "DLinear", "CPMLP", "PatchTST", "iTransformer", "CPTransformer",
    "BatteryMFormer", "CPTransformer-FM",
}
PAPER_MODELS = {"A0-PM", "Full", "Final", "CPTransformer-PCSA", "Moirai-NoLoRA-PCSA"}
MECHANISM_MODELS = {"A0-FM", "PCSA-NoPattern"}
PAPER_MODELS |= MECHANISM_MODELS

COMPARISON_CONFIG = ROOT / "configs/cptransformer_pcsa_comparison.json"


def baseline_config_path(model: str) -> Path:
    return (
        COMPARISON_CONFIG
        if model == "CPTransformer-FM"
        else ROOT / "configs/baselines.json"
    )


def paper_config_path(model: str) -> Path:
    if model == "CPTransformer-PCSA":
        return COMPARISON_CONFIG
    return ROOT / (
        "configs/mechanism_ablation_v1.json"
        if model in MECHANISM_MODELS
        else "configs/paper_models.json"
    )


def primary_artifact(root: Path, model: str) -> Path:
    if model in BASELINES:
        return root / "test_predictions/per_cell.csv"
    if model != "Final":
        return root / "test_predictions/test_per_cell.csv"
    return root / "residual/test_per_cell.csv"


def run(command: list[str], cwd: Path, log: Path, env: dict[str, str] | None = None) -> None:
    effective_env = (env or os.environ).copy()
    python_paths = [str(ROOT / "compat"), str(ROOT)]
    if effective_env.get("PYTHONPATH"):
        python_paths.append(effective_env["PYTHONPATH"])
    effective_env["PYTHONPATH"] = os.pathsep.join(python_paths)
    effective_env["WANDB_MODE"] = "disabled"
    effective_env["PYTHONUNBUFFERED"] = "1"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\nCOMMAND " + json.dumps(command) + "\n")
        handle.flush()
        result = subprocess.run(command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT, text=True, env=effective_env)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); inspect {log}")


def no_lora_cpu_env() -> dict[str, str]:
    """Keep No-LoRA feature extraction off the GPU used by baseline jobs."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["OMP_NUM_THREADS"] = env.get("NO_LORA_CPU_THREADS", "2")
    env["MKL_NUM_THREADS"] = env["OMP_NUM_THREADS"]
    env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"]
    env["NUMEXPR_NUM_THREADS"] = env["OMP_NUM_THREADS"]
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    return env


def validate_no_lora_feature(feature: Path, corpus: Path) -> dict[str, Any]:
    """Fail closed unless this is a complete, frozen, genuinely No-LoRA cache."""
    manifest_path = feature.with_suffix(".manifest.json")
    if not feature.is_file() or not manifest_path.is_file():
        raise RuntimeError(f"No-LoRA feature or manifest missing: {feature}")
    manifest = read_json(manifest_path)
    audit = manifest.get("backbone_parameter_audit") or {}
    expected_output = str(feature.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    checks = {
        "complete": manifest.get("status") == "complete",
        "corpus_hash_matches": manifest.get("corpus_sha256") == sha256(corpus),
        "feature_hash_matches": manifest.get("output_sha256") == sha256(feature),
        "feature_path_matches": manifest.get("output") == expected_output,
        "backbone_matches_locked_model": manifest.get("model") == "Salesforce/moirai-moe-1.0-R-small",
        "frozen_backbone": manifest.get("frozen_backbone") is True,
        "no_lora_checkpoint": manifest.get("battery_lora") is None,
        "no_random_init": manifest.get("random_init_control") is None,
        "checkpoint_audit_resolved_when_present": not manifest.get("backbone_checkpoint_audit")
        or (manifest.get("backbone_checkpoint_audit") or {}).get("status") == "resolved",
        "asserted_frozen": audit.get("asserted_frozen") is True,
        "no_trainable_backbone": audit.get("trainable_parameters") == 0,
        "no_lora_modules": audit.get("lora_module_names") == [],
        "train_split_normalization": (manifest.get("normalization") or {}).get("mode")
        in {"computed_from_corpus_train_split", "reused_source_manifest"},
        "selected_cycles_positive": int(manifest.get("selected_cycles", 0)) > 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"No-LoRA feature audit failed for {feature}: {failed}; "
            f"manifest={manifest_path}"
        )
    return {
        "path": str(feature.relative_to(ROOT)).replace("\\", "/"),
        "manifest": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
        "manifest_sha256": sha256(manifest_path),
        "feature_sha256": manifest["output_sha256"],
        "corpus_sha256": manifest["corpus_sha256"],
        "feature_seed_invariant": True,
        "source_seed": 42,
        "checkpoint_sha256": (manifest.get("backbone_checkpoint_audit") or {}).get("aggregate_sha256"),
        "checkpoint_hash_recorded_at_extraction": bool(manifest.get("backbone_checkpoint_audit")),
        "checks": checks,
    }


def ensure_no_lora_feature(dataset: str, corpus: Path) -> tuple[Path, dict[str, Any]]:
    # Frozen Moirai features depend on the locked corpus, preprocessing, and
    # backbone, not on the downstream PCSA initialization seed.  Sharing the
    # seed-42 cache avoids duplicate CPU extraction while preserving distinct
    # PCSA heads for each requested seed.
    feature = ROOT / "artifacts" / "no_lora" / "seed42" / dataset / "features/moirai_features.npz"
    created = not feature.is_file()
    if created:
        env = no_lora_cpu_env()
        run([
            sys.executable, "scripts/extract_moirai_cycle_features_v1.py",
            "--corpus", str(corpus), "--output", str(feature),
            "--batch-size", "128", "--extract-split", "all",
        ], ROOT, feature.parent / "no_lora_feature.log", env=env)
    audit = validate_no_lora_feature(feature, corpus)
    if (created or dataset in {"Na-ion", "Zn-ion"}) and not audit["checkpoint_hash_recorded_at_extraction"]:
        raise RuntimeError(f"New No-LoRA feature extraction lacks a resolved backbone checkpoint hash: {feature}")
    return feature, audit


def option(command: list[str], key: str, value: Any) -> None:
    command.extend([f"--{key.replace('_', '-') if False else key}", str(value)])


def baseline_command(
    model: str,
    seed: int,
    corpus: Path,
    output: Path,
    config: dict[str, Any],
    split_path: Path,
    *,
    num_workers: int = 4,
    prefetch_factor: int = 1,
    pin_memory: bool = True,
    persistent_workers: bool = True,
) -> list[str]:
    vendor = ROOT / "baselines/BatteryMFormer"
    command = [
        sys.executable, "run_main.py", "--model", model,
        "--checkpoints", str(output / "checkpoints"), "--dataset", "Li_ion",
        "--root_path", str(ROOT / "data/unused_raw"),
        "--processed_SOH_path", str(ROOT / "data/unused_soh"),
        "--split_json_path", str(split_path),
        "--split_tag", f"paper_lodo_{output.parents[1].name}",
        "--input_mode", "current_voltage", "--cache_root", str(ROOT / "cache/official"),
        "--task_name", "soh_forecast", "--seq_len", "1",
        "--early_cycle_threshold", "100", "--charge_discharge_length", "300",
        "--pred_len", "5000", "--eol_threshold", "0.8", "--truncate_start_cycle", "100",
        "--num_workers", str(num_workers), "--prefetch_factor", str(prefetch_factor),
        "--gpu", "0", "--seed", str(seed),
        "--lradj", str(config.get("lradj", "constant")), "--warmup_epochs", "5",
        "--activation", "gelu", "--factor", "1", "--use_amp", "--use_capacity_resample",
        "--corpus_path", str(corpus), "--seal_test_during_training", "--export_prediction_arrays",
        "--use_grad_clip", "--grad_clip", "1.0",
    ]
    command.append("--pin_memory" if pin_memory else "--no_pin_memory")
    command.append(
        "--persistent_workers" if persistent_workers else "--no_persistent_workers"
    )
    # Runtime-only loader controls come from this script, not locked model
    # hyperparameter JSON.  Excluding legacy num_workers also avoids duplicate
    # argparse options whose last value silently won before this change.
    excluded = {"lradj", "num_workers", "prefetch_factor", "pin_memory", "persistent_workers"}
    for key, value in config.items():
        if key not in excluded:
            command.extend([f"--{key}", str(value)])
    if model == "BatteryMFormer":
        command.extend(["--stride", str(config["kernel_size"])])
    if model == "CPTransformer-FM":
        command.extend(["--physical_feature_mode", "train_fold_zscore"])
    return command


def checkpoint_file(directory: Path) -> Path:
    candidates = [directory / "model.safetensors", directory / "pytorch_model.bin"]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No checkpoint in {directory}")


def run_baseline(
    model: str,
    seed: int,
    dataset: str,
    out: Path,
    corpus: Path,
    split_path: Path,
    epochs: int | None,
    *,
    num_workers: int,
    prefetch_factor: int,
    pin_memory: bool,
    persistent_workers: bool,
) -> None:
    configs = read_json(baseline_config_path(model))
    config = (
        dict(configs[model])
        if model == "CPTransformer-FM"
        else {**configs["common"], **configs[model]}
    )
    if epochs is not None:
        config["train_epochs"] = epochs
        config["patience"] = max(1, min(int(config["patience"]), epochs))
    command = baseline_command(
        model, seed, corpus, out, config, split_path,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    log = out / "train.log"
    history = out / "checkpoints/training_history.pkl"
    lock = out / "VALIDATION_LOCK.json"
    if not lock.is_file():
        run(command + ["--validation_only", "--export_validation_predictions_dir", str(out / "validation_predictions")], ROOT / "baselines/BatteryMFormer", log)
        ckpt = checkpoint_file(out / "checkpoints")
        with history.open("rb") as handle:
            hist = pickle.load(handle)
        if hist.get("test_access") != "not_accessed_selection_only":
            raise RuntimeError("Baseline selection accessed outer test")
        write_json(lock, {"status": "VALIDATION_LOCKED", "test_accessed": False, "checkpoint_sha256": sha256(ckpt), "best_epoch": int(hist["best_epoch"])})
    opened = out / "TEST_OPENED.json"
    metrics = out / "test_predictions/metrics.json"
    if not metrics.is_file():
        if opened.is_file():
            raise RuntimeError(f"Test was opened previously but did not complete: {opened}")
        write_json(opened, {"status": "opened_once_after_validation_lock", "opened_at": datetime.now(timezone.utc).isoformat(), "selection_frozen": True})
        test_command = [x for x in command if x != "--validation_only"]
        run(test_command + ["--evaluation_only", "--resume_existing", "--export_predictions_dir", str(out / "test_predictions")], ROOT / "baselines/BatteryMFormer", out / "test.log")
    if not (out / "test_predictions/per_cell.csv").is_file():
        raise RuntimeError("Baseline test per-cell artifact missing")


def head_command(feature: Path, output: Path, seed: int, model: str, epochs: int | None) -> list[str]:
    config = read_json(paper_config_path(model))[model]
    if epochs is not None:
        config = {**config, "epochs": epochs, "patience": max(1, min(config["patience"], epochs))}
    command = [
        sys.executable, "scripts/run_moirai_battery_adapter_probe.py",
        "--feature-path", str(feature), "--output-root", str(output), "--seed", str(seed),
        "--epochs", str(config["epochs"]), "--patience", str(config["patience"]),
        "--batch-size", str(config["batch_size"]), "--learning-rate", str(config["learning_rate"]),
        "--hidden-dim", str(config["hidden_dim"]), "--anchor-count", str(config["anchor_count"]),
        "--temporal-layers", str(config["temporal_layers"]), "--dropout", str(config["dropout"]),
        "--selection-metric", config.get("selection_metric", "context_100_mape_percent"), "--skip-test", "--eol-loss-weight", "0",
        "--token-normalization", "none", "--descriptor-loss-weight", "0", "--prototype-loss-weight", "0",
        "--base-learning-rate-scale", "1", "--prototype-warmup-epochs", "0", "--base-anchor-weight", "0",
        "--family-loss-mode", "micro", "--group-dro-eta", "0.2", "--trajectory-decoder-layers", "2",
        "--functional-ablation", config.get("functional_ablation", "none"),
        "--trajectory-baseline", config["trajectory_baseline"],
        "--adapter-variant", config["adapter_variant"], "--trajectory-decoder", config["trajectory_decoder"],
    ]
    return command


def ensure_upstream(seed: int, dataset: str, corpus: Path, epochs: int | None, stage: str) -> tuple[Path, Path]:
    shared = ROOT / "outputs" / stage / dataset / "_shared" / f"seed{seed}"
    lora = shared / "lora/lora_checkpoint.pt"
    feature = shared / "features/moirai_features.npz"
    lora_cfg = read_json(ROOT / "configs/paper_models.json")["lora"]
    lora_epochs = epochs if epochs is not None else lora_cfg["epochs"]
    if not lora.is_file():
        command = [
            sys.executable, "scripts/pretrain_moirai_battery_lora.py", "--corpus", str(corpus),
            "--output-root", str(lora.parent), "--epochs", str(lora_epochs),
            "--batch-size", str(lora_cfg["batch_size"]), "--gradient-accumulation", "1",
            "--learning-rate", str(lora_cfg["learning_rate"]), "--rank", str(lora_cfg["rank"]),
            "--alpha", str(lora_cfg["alpha"]), "--mask-ratio", str(lora_cfg["mask_ratio"]),
            "--velocity-weight", str(lora_cfg["velocity_weight"]), "--seed", str(seed),
        ]
        run(command, ROOT, shared / "lora.log")
    if not feature.is_file():
        run([
            sys.executable, "scripts/extract_moirai_cycle_features_v1.py", "--corpus", str(corpus),
            "--output", str(feature), "--batch-size", "128", "--lora-checkpoint", str(lora),
            "--extract-split", "all",
        ], ROOT, shared / "feature.log")
    return lora, feature


def ensure_cptransformer_upstream(
    seed: int,
    dataset: str,
    corpus: Path,
    split_path: Path,
    epochs: int | None,
    stage: str,
) -> Path:
    """Build the feature-matched CPTransformer and leakage-safe cycle tokens."""
    baseline = cell_dir(dataset, "CPTransformer-FM", seed, stage)
    if not (baseline / "DONE.json").is_file():
        command = [
            sys.executable,
            "scripts/run_paper_cell.py",
            "--model", "CPTransformer-FM",
            "--dataset", dataset,
            "--seed", str(seed),
            "--stage", stage,
            "--corpus", str(corpus),
            "--split-manifest", str(split_path),
        ]
        if epochs is not None:
            command.extend(["--epochs", str(epochs)])
        run(command, ROOT, baseline / "dependency.log")
    feature = (
        ROOT / "outputs" / stage / dataset / "_shared" / f"seed{seed}"
        / "features/cptransformer_fm_features.npz"
    )
    if not feature.is_file():
        run(
            [
                sys.executable,
                "scripts/extract_cptransformer_cycle_features.py",
                "--corpus", str(corpus),
                "--checkpoint-root", str(baseline / "checkpoints"),
                "--output", str(feature),
                "--batch-size", "32",
            ],
            ROOT,
            feature.parent / "cptransformer_feature.log",
        )
    return feature


def evaluate_head(
    feature: Path,
    head: Path,
    out: Path,
    split_values: list[str],
    env: dict[str, str] | None = None,
) -> None:
    artifact = out / f"{split_values[-1]}_per_cell.csv"
    if artifact.is_file():
        return
    run([
        sys.executable, "scripts/audit_cross_backbone_complementarity.py",
        "--feature-paths", str(feature), "--run-roots", str(head), "--member-names", "model",
        "--weights", "1.0", "--output-root", str(out), "--batch-size", "64",
        "--save-ensemble-predictions", "--save-member-residuals", "--splits", *split_values,
    ], ROOT, out / "evaluate.log", env=env)


def run_paper_model(
    model: str,
    seed: int,
    dataset: str,
    out: Path,
    corpus: Path,
    split_path: Path,
    epochs: int | None,
    stage: str,
    no_lora_feature: Path | None = None,
) -> None:
    execution_env = None
    if model in {"CPTransformer-PCSA", "Moirai-NoLoRA-PCSA"}:
        lora = None
        if model == "CPTransformer-PCSA":
            feature = ensure_cptransformer_upstream(seed, dataset, corpus, split_path, epochs, stage)
        else:
            if no_lora_feature is None:
                no_lora_feature, _ = ensure_no_lora_feature(dataset, corpus)
            feature = no_lora_feature
            validate_no_lora_feature(feature, corpus)
    else:
        lora, feature = ensure_upstream(seed, dataset, corpus, epochs, stage)
    if model != "Final":
        head = out / "head"
        if not (head / "summary.json").is_file():
            run(head_command(feature, head, seed, model, epochs), ROOT, out / "train.log", env=execution_env)
        summary = read_json(head / "summary.json")
        if summary.get("test_status") != "sealed_not_evaluated":
            raise RuntimeError("Paper head accessed test during selection")
        write_json(out / "VALIDATION_LOCK.json", {"status": "VALIDATION_LOCKED", "test_accessed": False, "checkpoint_sha256": sha256(head / "best_model.pt")})
        if model in {"Full", "Moirai-NoLoRA-PCSA"}:
            evaluate_head(feature, head, out / "train_val_predictions", ["train", "val"], env=execution_env)
        if not (out / "test_predictions/test_per_cell.csv").is_file():
            opened = out / "TEST_OPENED.json"
            if opened.is_file():
                raise RuntimeError("Outer test was previously opened without completion")
            write_json(opened, {"status": "opened_once_after_validation_lock", "selection_frozen": True})
            evaluate_head(feature, head, out / "test_predictions", ["test"], env=execution_env)
        return

    full = cell_dir(dataset, "Full", seed, stage)
    if not (full / "DONE.json").is_file():
        raise RuntimeError("Final requires the completed paired Full cell")
    residual = out / "residual"
    final_cfg = read_json(ROOT / "configs/paper_models.json")["Final"]
    final_epochs = epochs if epochs is not None else final_cfg["epochs"]
    common = [
        sys.executable, "scripts/run_integrated_causal_pcsa.py", "--seed", str(seed),
        "--feature-path", str(feature), "--pcsa-prediction-root", str(full / "train_val_predictions"),
        "--pcsa-run-root", str(full / "head"), "--lora-checkpoint", str(lora),
        "--output-root", str(residual), "--locked-test-after-validation",
        "--projection-dim", str(final_cfg["projection_dim"]), "--hidden-dim", str(final_cfg["hidden_dim"]),
        "--anchor-count", str(final_cfg["anchor_count"]), "--correction-bound", str(final_cfg["correction_bound"]),
        "--epochs", str(final_epochs), "--patience", str(max(1, min(final_cfg["patience"], final_epochs))),
        "--batch-size", str(final_cfg["batch_size"]), "--learning-rate", str(final_cfg["learning_rate"]),
        "--weight-decay", str(final_cfg["weight_decay"]), "--task-weight", str(final_cfg["task_weight"]),
        "--smoothness-weight", str(final_cfg["smoothness_weight"]), "--min-delta", str(final_cfg["min_delta"]),
        "--state-architecture", final_cfg["state_architecture"],
    ]
    if not (residual / "VALIDATION_LOCK.json").is_file():
        run(common + ["--mode", "fit-validation"], ROOT, out / "train.log")
    lock = read_json(residual / "VALIDATION_LOCK.json")
    if lock.get("test_accessed") is not False:
        raise RuntimeError("Final validation lock is not sealed")
    if not (residual / "TEST_EVALUATED.json").is_file():
        opened = out / "TEST_OPENED.json"
        if opened.is_file():
            raise RuntimeError("Final test was previously opened without completion")
        write_json(opened, {"status": "opened_once_after_validation_lock", "selection_frozen": True})
        # Full test predictions were created exactly once in the paired Full cell.
        run(common + ["--mode", "evaluate-test", "--pcsa-prediction-root", str(full / "test_predictions")], ROOT, out / "test.log")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(BASELINES | PAPER_MODELS), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, choices=(42, 2024, 3407), required=True)
    parser.add_argument("--epochs", type=int, default=None, help="Smoke-only override; never use for formal tables")
    parser.add_argument("--stage", default="li_lodo")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.model in MECHANISM_MODELS and args.seed != 2024:
        raise SystemExit(
            f"{args.model} is locked to seed=2024 for the mechanism audit"
        )
    started = time.perf_counter()
    out = cell_dir(args.dataset, args.model, args.seed, args.stage)
    out.mkdir(parents=True, exist_ok=True)
    corpus = args.corpus.resolve() if args.corpus else materialize_fold_corpus(args.dataset, ROOT / "cache/fold_corpora")
    split_path = args.split_manifest.resolve() if args.split_manifest else split_manifest(args.dataset)
    no_lora_feature = None
    no_lora_feature_audit = None
    if args.model == "Moirai-NoLoRA-PCSA":
        full_config = read_json(ROOT / "configs/paper_models.json")["Full"]
        no_lora_config = read_json(ROOT / "configs/paper_models.json")["Moirai-NoLoRA-PCSA"]
        no_lora_config = {key: value for key, value in no_lora_config.items() if key != "feature_source"}
        if full_config != no_lora_config:
            raise RuntimeError("No-LoRA PCSA head config diverges from the locked Full head config")
        no_lora_feature, no_lora_feature_audit = ensure_no_lora_feature(args.dataset, corpus)
    locks = {
        "data_sha256": sha256(corpus),
        "split_sha256": sha256(split_path),
        "config_sha256": sha256(
            baseline_config_path(args.model)
            if args.model in BASELINES
            else paper_config_path(args.model)
        ),
    }
    done = out / "DONE.json"
    artifact = primary_artifact(out, args.model)
    current_done = read_json(done) if done.is_file() else {}
    formal_table_eligible = (
        args.epochs is None and args.model not in MECHANISM_MODELS
    )
    if (
        done.is_file()
        and artifact.is_file()
        and current_done.get("formal_table_eligible") == formal_table_eligible
        and all(current_done.get(k) == v for k, v in locks.items())
        and current_done.get("primary_artifact_sha256") == sha256(artifact)
    ):
        print(f"SKIP complete {args.dataset}/{args.model}/seed{args.seed}")
        return 0
    write_json(out / "run_manifest.json", {
        "status": "running", "dataset": args.dataset, "model": args.model, "seed": args.seed,
        "started_at": datetime.now(timezone.utc).isoformat(), "locks": locks,
        "git_commit": git_value("rev-parse", "HEAD"), "git_dirty_at_start": bool(git_value("status", "--porcelain")),
        "epochs_override_smoke_only": args.epochs,
        "runtime": {
            "num_workers": args.num_workers,
            "prefetch_factor": args.prefetch_factor,
            "pin_memory": args.pin_memory,
            "persistent_workers": args.persistent_workers,
        },
        "no_lora_feature_cache": no_lora_feature_audit,
    })
    if args.model in BASELINES:
        run_baseline(
            args.model, args.seed, args.dataset, out, corpus, split_path,
            args.epochs,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            pin_memory=args.pin_memory,
            persistent_workers=args.persistent_workers,
        )
    else:
        run_paper_model(
            args.model, args.seed, args.dataset, out, corpus, split_path,
            args.epochs, args.stage, no_lora_feature=no_lora_feature,
        )
    if not artifact.is_file():
        raise RuntimeError(f"Primary artifact missing after cell completion: {artifact}")
    write_json(done, {
        "status": "complete", **locks, "dataset": args.dataset,
        "model": args.model, "seed": args.seed,
        "seconds": time.perf_counter() - started,
        "formal_table_eligible": formal_table_eligible,
        "evidence_scope": (
            "single_seed_mechanism_ablation_only"
            if args.model in MECHANISM_MODELS
            else "formal_table"
        ),
        "primary_artifact": str(artifact.relative_to(ROOT)).replace("\\", "/"),
        "primary_artifact_sha256": sha256(artifact),
    })
    print(json.dumps(read_json(done), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
