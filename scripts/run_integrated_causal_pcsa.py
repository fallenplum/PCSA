"""Train and evaluate the deployable integrated PCSA causal correction model."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.causal_token_residual_adapter import CausalTokenResidualAdapter
from src.models.integrated_causal_pcsa import load_integrated_causal_pcsa


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_predictions(root: Path, split: str) -> np.ndarray:
    path = root / f"{split}_ensemble_predictions_float16.npy"
    values = np.load(path, mmap_mode="r")
    if values.ndim != 2 or values.shape[1] != 5000:
        raise ValueError(f"Unexpected PCSA predictions: {values.shape}")
    return values


def load_comparator(root: Path | None, split: str) -> np.ndarray | None:
    if root is None:
        return None
    path = root / f"{split}_batterymformer_residual_float16.npy"
    values = np.load(path, mmap_mode="r")
    if values.ndim != 1:
        raise ValueError(f"Unexpected comparator residuals: {values.shape}")
    return values


def family_metadata(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    names = np.asarray([str(name).split("_", 1)[0] for name in data["file_name"]])
    unique = np.asarray(sorted(set(names.tolist())))
    lookup = {name: index for index, name in enumerate(unique)}
    return np.asarray([lookup[name] for name in names], dtype=np.int64), unique


def build_training_cache(
    data: dict[str, np.ndarray],
    split: str,
    predictions: np.ndarray,
    anchors: int,
    family_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    indices = np.flatnonzero(data["split"] == split)
    expected = len(indices) * 100
    if len(predictions) != expected:
        raise ValueError(f"Expected {expected} prediction rows, found {len(predictions)}")
    base_anchor = np.empty((len(indices), 100, anchors), dtype=np.float32)
    target_anchor = np.empty_like(base_anchor)
    valid_counts = np.empty((len(indices), 100), dtype=np.float32)
    for local, battery in enumerate(indices):
        valid = np.flatnonzero(data["trajectory_mask"][battery].astype(bool))
        if not len(valid):
            raise ValueError(f"Battery {battery} has no trajectory target")
        eol = int(valid[-1]) + 1
        target = data["soh_trajectory"][battery, :eol].astype(np.float32)
        target_real = target * 0.2 + 0.8
        for context in range(1, 101):
            positions = np.flatnonzero(
                (np.arange(eol) >= context) & (target_real > 0.01)
            )
            if not len(positions):
                raise ValueError(f"Empty future target at battery={battery}, K={context}")
            selected = np.linspace(0, len(positions) - 1, anchors).round().astype(int)
            positions = positions[selected]
            row = local * 100 + context - 1
            base_anchor[local, context - 1] = np.asarray(
                predictions[row, positions], dtype=np.float32
            )
            target_anchor[local, context - 1] = target[positions]
            valid_counts[local, context - 1] = len(
                np.flatnonzero((np.arange(eol) >= context) & (target_real > 0.01))
            )
    return {
        "indices": indices.astype(np.int64),
        "base_anchor": base_anchor,
        "target_anchor": target_anchor,
        "valid_counts": valid_counts,
        "family_ids": family_ids[indices],
    }


def exact_metrics(
    model: CausalTokenResidualAdapter | None,
    tokens: np.ndarray,
    data: dict[str, np.ndarray],
    split: str,
    predictions: np.ndarray,
    comparator: np.ndarray | None,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    indices = np.flatnonzero(data["split"] == split)
    family_ids, family_names = family_metadata(data)
    if model is None:
        corrections = np.zeros((len(indices), 100, 32), dtype=np.float32)
    else:
        chunks = []
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(indices), batch_size):
                chunks.append(
                    model(torch.from_numpy(tokens[start : start + batch_size]).to(device))
                    .float()
                    .cpu()
                    .numpy()
                )
        corrections = np.concatenate(chunks)
    names = ["student", "pcsa"] + (["batterymformer"] if comparator is not None else [])
    total_abs = defaultdict(float)
    total_count = 0
    family_abs = {name: defaultdict(float) for name in names}
    family_count = defaultdict(int)
    family_rows = []
    cell_rows = []
    comparator_cursor = 0
    correction_x = np.arange(corrections.shape[-1])
    for local, battery in enumerate(indices):
        valid = np.flatnonzero(data["trajectory_mask"][battery].astype(bool))
        eol = int(valid[-1]) + 1
        target = data["soh_trajectory"][battery, :eol].astype(np.float32)
        target_real = target * 0.2 + 0.8
        cell_abs = defaultdict(float)
        cell_count = 0
        for context in range(1, 101):
            mask = (np.arange(eol) >= context) & (target_real > 0.01)
            positions = np.flatnonzero(mask)
            count = len(positions)
            row = local * 100 + context - 1
            base_normalized = np.asarray(predictions[row, positions], dtype=np.float32)
            base_real = base_normalized * 0.2 + 0.8
            correction = np.interp(
                np.linspace(0, corrections.shape[-1] - 1, count),
                correction_x,
                corrections[local, context - 1],
            )
            student_real = (
                base_real
                if model is None
                else base_real * (1.0 + correction)
            )
            residuals = {
                "student": (student_real - target_real[positions]) / target_real[positions],
                "pcsa": (base_real - target_real[positions]) / target_real[positions],
            }
            if comparator is not None:
                end = comparator_cursor + count
                residuals["batterymformer"] = np.asarray(
                    comparator[comparator_cursor:end], dtype=np.float32
                )
                comparator_cursor = end
            family = int(family_ids[battery])
            for name, residual in residuals.items():
                absolute = float(np.abs(residual).sum())
                total_abs[name] += absolute
                family_abs[name][family] += absolute
                cell_abs[name] += absolute
            total_count += count
            family_count[family] += count
            cell_count += count
        for name in names:
            cell_rows.append(
                {
                    "model": name,
                    "file_name": str(data["file_name"][battery]),
                    "family_id": int(family_ids[battery]),
                    "family": str(family_names[family_ids[battery]]),
                    "mape_percent": 100.0 * cell_abs[name] / cell_count,
                    "valid_points": cell_count,
                    "absolute_percentage_sum": cell_abs[name],
                }
            )
    if comparator is not None and comparator_cursor != len(comparator):
        raise ValueError("Comparator residual stream was not consumed exactly")
    result: dict[str, Any] = {"valid_points": total_count}
    for name in names:
        per_family = []
        for family in sorted(family_count):
            value = 100.0 * family_abs[name][family] / family_count[family]
            per_family.append(value)
            family_rows.append(
                {
                    "model": name,
                    "family_id": family,
                    "family": str(family_names[family]),
                    "mape_percent": value,
                    "valid_points": family_count[family],
                }
            )
        result[name] = {
            "micro_mape_percent": 100.0 * total_abs[name] / total_count,
            "family_macro_mape_percent": float(np.mean(per_family)),
        }
    return result, family_rows, cell_rows, corrections


def selection_score(metrics: dict[str, Any]) -> float:
    student = metrics["student"]
    return 0.5 * (
        student["micro_mape_percent"] + student["family_macro_mape_percent"]
    )


def verify_integrated_forward(
    checkpoint_path: Path,
    data: dict[str, np.ndarray],
    predictions: np.ndarray,
    split: str,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    feature_key = (
        "backbone_cycle_features"
        if "backbone_cycle_features" in data
        else "moirai_cycle_features"
    )
    model = load_integrated_causal_pcsa(
        checkpoint,
        int(data[feature_key].shape[-1]),
        device,
    )
    indices = np.flatnonzero(data["split"] == split)
    battery = int(indices[0])
    context = 10
    manifest = checkpoint["pcsa_manifest"]
    raw_physical = np.concatenate(
        [data["soh_input"][..., None], data["cycle_features"]], axis=-1
    ).astype(np.float32)
    mean = np.asarray(manifest["physical_mean"], dtype=np.float32)
    std = np.asarray(manifest["physical_std"], dtype=np.float32)
    physical = (raw_physical[battery : battery + 1] - mean) / std
    cycle_mask = data["cycle_attn_mask"][battery : battery + 1].astype(bool).copy()
    cycle_mask[:, context:] = False
    physical[~cycle_mask] = 0.0
    baseline = torch.tensor(
        [raw_physical[battery, context - 1, 0]], dtype=torch.float32, device=device
    )
    with torch.inference_mode():
        output = model(
            torch.from_numpy(
                data[feature_key][battery : battery + 1].astype(np.float32)
            ).to(device),
            torch.from_numpy(physical).to(device),
            torch.from_numpy(cycle_mask).to(device),
            trajectory_baseline=baseline,
            return_components=True,
        )
    cached = np.asarray(predictions[context - 1], dtype=np.float32)
    actual = output["base_trajectory"][0].float().cpu().numpy()
    maximum = float(np.max(np.abs(actual - cached)))
    report = {
        "status": "PASS" if maximum <= 0.002 else "FAIL",
        "split": split,
        "battery_index": battery,
        "context_cycles": context,
        "max_abs_pcsa_difference_vs_float16_cache": maximum,
        "tolerance": 0.002,
        "future_target_used": False,
    }
    if report["status"] != "PASS":
        raise RuntimeError(f"Integrated forward equivalence failed: {report}")
    return report


def fit(
    model: CausalTokenResidualAdapter,
    train_tokens: np.ndarray,
    train_cache: dict[str, np.ndarray],
    val_tokens: np.ndarray,
    validation_callback: Any,
    args: argparse.Namespace,
    device: torch.device,
    progress_path: Path,
) -> tuple[CausalTokenResidualAdapter, list[dict[str, float]], int, float]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    order = np.arange(len(train_tokens))
    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    stale = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        np.random.default_rng(args.seed + epoch).shuffle(order)
        model.train()
        epoch_loss = epoch_task = epoch_smooth = 0.0
        batches = 0
        for start in range(0, len(order), args.batch_size):
            selected = order[start : start + args.batch_size]
            correction = model(torch.from_numpy(train_tokens[selected]).to(device))
            base = torch.from_numpy(train_cache["base_anchor"][selected]).to(device)
            target = torch.from_numpy(train_cache["target_anchor"][selected]).to(device)
            base_real = base * 0.2 + 0.8
            target_real = target * 0.2 + 0.8
            corrected_real = base_real * (1.0 + correction)
            point_loss = (corrected_real - target_real).abs() / target_real.clamp_min(0.01)
            weights = torch.from_numpy(train_cache["valid_counts"][selected]).to(device)
            task = (point_loss.mean(dim=-1) * weights).sum() / weights.sum().clamp_min(1.0)
            smooth = (correction[..., 1:] - correction[..., :-1]).abs().mean()
            smooth_weight = 0.0 if args.no_smoothing else args.smoothness_weight
            loss = args.task_weight * task + smooth_weight * smooth
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach())
            epoch_task += float(task.detach())
            epoch_smooth += float(smooth.detach())
            batches += 1
        validation = validation_callback(model)
        score = selection_score(validation)
        row = {
            "epoch": epoch,
            "train_loss": epoch_loss / batches,
            "train_task": epoch_task / batches,
            "train_smoothness": epoch_smooth / batches,
            "val_micro": validation["student"]["micro_mape_percent"],
            "val_family_macro": validation["student"]["family_macro_mape_percent"],
            "val_selection_score": score,
        }
        history.append(row)
        write_csv(progress_path, history)
        if score < best_score - args.min_delta:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), history, best_epoch, time.perf_counter() - started


def shuffle_visible_token_order(
    tokens: np.ndarray,
    masks: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, str]:
    shuffled = tokens.copy()
    digest = hashlib.sha256()
    rng = np.random.default_rng(seed)
    for row in range(len(shuffled)):
        visible = np.flatnonzero(masks[row])
        permutation = rng.permutation(len(visible))
        shuffled[row, visible] = shuffled[row, visible[permutation]]
        digest.update(permutation.astype(np.int64, copy=False).tobytes())
    return shuffled, digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("fit-validation", "evaluate-test"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--feature-path", required=True)
    parser.add_argument("--pcsa-prediction-root", required=True)
    parser.add_argument("--pcsa-run-root", required=True)
    parser.add_argument("--lora-checkpoint", default="")
    parser.add_argument("--comparator-residual-root", default="")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--projection-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--anchor-count", type=int, default=32)
    parser.add_argument("--correction-bound", type=float, default=0.08)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-3)
    parser.add_argument("--task-weight", type=float, default=0.98)
    parser.add_argument("--smoothness-weight", type=float, default=0.02)
    parser.add_argument("--min-delta", type=float, default=2e-6)
    parser.add_argument("--no-causal-gru", action="store_true")
    parser.add_argument(
        "--state-architecture",
        choices=("gru", "mlp", "matched_mlp"),
        default="gru",
    )
    parser.add_argument("--token-order-shuffle", action="store_true")
    parser.add_argument("--residual-target-shuffle", action="store_true")
    parser.add_argument("--no-residual-correction", action="store_true")
    parser.add_argument("--no-smoothing", action="store_true")
    parser.add_argument("--no-battery-lora", action="store_true")
    parser.add_argument(
        "--locked-test-after-validation",
        action="store_true",
        help=(
            "After a globally locked method has selected its checkpoint on validation, "
            "permit the one-shot test even when validation does not beat every comparator."
        ),
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    feature_path = resolve(args.feature_path)
    prediction_root = resolve(args.pcsa_prediction_root)
    pcsa_root = resolve(args.pcsa_run_root)
    lora_checkpoint = resolve(args.lora_checkpoint) if args.lora_checkpoint else None
    comparator_root = resolve(args.comparator_residual_root) if args.comparator_residual_root else None
    output_root = resolve(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    marker = output_root / "TEST_EVALUATED.json"
    with np.load(feature_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    feature_key = (
        "backbone_cycle_features"
        if "backbone_cycle_features" in data
        else "moirai_cycle_features"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_architecture = (
        "mlp" if args.no_causal_gru else args.state_architecture
    )
    config = {
        "foundation_dim": int(data[feature_key].shape[-1]),
        "projection_dim": args.projection_dim,
        "hidden_dim": args.hidden_dim,
        "anchors": args.anchor_count,
        "correction_bound": args.correction_bound,
        "use_causal_gru": state_architecture == "gru",
        "state_architecture": state_architecture,
    }

    if args.mode == "fit-validation":
        if marker.exists():
            raise RuntimeError("Test was already evaluated")
        train_predictions = load_predictions(prediction_root, "train")
        val_predictions = load_predictions(prediction_root, "val")
        family_ids, _ = family_metadata(data)
        train_cache = build_training_cache(
            data, "train", train_predictions, args.anchor_count, family_ids
        )
        train_tokens = data[feature_key][train_cache["indices"]].astype(np.float32)
        val_indices = np.flatnonzero(data["split"] == "val")
        val_tokens = data[feature_key][val_indices].astype(np.float32)
        token_order_hashes = None
        if args.token_order_shuffle:
            train_tokens, train_order_hash = shuffle_visible_token_order(
                train_tokens,
                data["cycle_attn_mask"][train_cache["indices"]].astype(bool),
                args.seed + 17011,
            )
            val_tokens, val_order_hash = shuffle_visible_token_order(
                val_tokens,
                data["cycle_attn_mask"][val_indices].astype(bool),
                args.seed + 27011,
            )
            token_order_hashes = {
                "train": train_order_hash,
                "val": val_order_hash,
            }
        residual_target_permutation_hash = None
        if args.residual_target_shuffle:
            permutation = np.random.default_rng(args.seed + 37011).permutation(
                len(train_cache["target_anchor"])
            )
            train_cache["target_anchor"] = train_cache["target_anchor"][
                permutation
            ].copy()
            residual_target_permutation_hash = hashlib.sha256(
                permutation.astype(np.int64, copy=False).tobytes()
            ).hexdigest()
        val_comparator = load_comparator(comparator_root, "val")
        model = None if args.no_residual_correction else CausalTokenResidualAdapter(**config).to(device)

        def validate(candidate: CausalTokenResidualAdapter | None) -> dict[str, Any]:
            return exact_metrics(
                candidate,
                val_tokens,
                data,
                "val",
                val_predictions,
                val_comparator,
                args.batch_size,
                device,
            )[0]

        if model is None:
            history: list[dict[str, float]] = []
            best_epoch = 0
            seconds = 0.0
        else:
            model, history, best_epoch, seconds = fit(
                model,
                train_tokens,
                train_cache,
                val_tokens,
                validate,
                args,
                device,
                output_root / "training_history_progress.csv",
            )
        metrics, family_rows, cell_rows, corrections = exact_metrics(
            model,
            val_tokens,
            data,
            "val",
            val_predictions,
            val_comparator,
            args.batch_size,
            device,
        )
        student = metrics["student"]
        comparison_baselines = ["pcsa"]
        if "batterymformer" in metrics:
            comparison_baselines.append("batterymformer")
        passed = all(
            student[metric] < metrics[baseline][metric] - 1e-8
            for baseline in comparison_baselines
            for metric in ("micro_mape_percent", "family_macro_mape_percent")
        )
        checkpoint = output_root / "integrated_model.pt"
        pcsa_state = torch.load(
            pcsa_root / "best_model.pt",
            map_location="cpu",
            weights_only=True,
        )
        pcsa_manifest = json.loads(
            (pcsa_root / "run_manifest.json").read_text(encoding="utf-8")
        )
        torch.save(
            {
                "pcsa_state_dict": pcsa_state,
                "pcsa_manifest": pcsa_manifest,
                "residual_adapter": model.state_dict() if model is not None else None,
                "residual_config": config,
                "use_residual_correction": model is not None,
                "pcsa_checkpoint": str(pcsa_root / "best_model.pt"),
                "pcsa_checkpoint_sha256": sha256(pcsa_root / "best_model.pt"),
                "lora_checkpoint": str(lora_checkpoint) if lora_checkpoint else None,
                "lora_checkpoint_sha256": sha256(lora_checkpoint) if lora_checkpoint else None,
                "correction_formula": "final_real_soh = pcsa_real_soh * (1 + correction)",
            },
            checkpoint,
        )
        forward_equivalence = verify_integrated_forward(
            checkpoint,
            data,
            val_predictions,
            "val",
            device,
        )
        write_json(output_root / "FORWARD_EQUIVALENCE.json", forward_equivalence)
        if history:
            write_csv(output_root / "training_history.csv", history)
        write_csv(output_root / "validation_per_family.csv", family_rows)
        write_csv(output_root / "validation_per_cell.csv", cell_rows)
        np.save(output_root / "validation_corrections_float16.npy", corrections.astype(np.float16))
        result = {
            "status": (
                "VALIDATION_PASS"
                if passed
                else (
                    "VALIDATION_LOCKED"
                    if args.locked_test_after_validation
                    else "NO_GO"
                )
            ),
            "model": "integrated_causal_pcsa_v2",
            "seed": args.seed,
            "best_epoch": best_epoch,
            "validation": metrics,
            "comparison_baselines": comparison_baselines,
            "deployable_forward": "PCSA trajectory multiplied by token-only causal correction",
            "forward_equivalence": forward_equivalence,
            "test_accessed": False,
            "ablations": {
                "no_lora": args.no_battery_lora,
                "no_causal_gru": args.no_causal_gru,
                "no_residual_correction": args.no_residual_correction,
                "no_trajectory_smoothing": args.no_smoothing,
            },
            "controls": {
                "state_architecture": state_architecture,
                "token_order_shuffle": args.token_order_shuffle,
                "token_order_permutation_sha256": token_order_hashes,
                "residual_target_shuffle": args.residual_target_shuffle,
                "residual_target_permutation_sha256": (
                    residual_target_permutation_hash
                ),
            },
            "feature_sha256": sha256(feature_path),
            "pcsa_prediction_root": str(prediction_root),
            "checkpoint_sha256": sha256(checkpoint),
            "git_commit": git_value("rev-parse", "HEAD"),
            "git_dirty": bool(git_value("status", "--porcelain")),
            "trainable_parameters": (
                sum(parameter.numel() for parameter in model.parameters()) if model is not None else 0
            ),
            "training_seconds": seconds,
            "locked_config": vars(args),
        }
        write_json(output_root / "VALIDATION_LOCK.json", result)
        print(json.dumps(result, indent=2))
        return 0

    if marker.exists():
        raise RuntimeError("Test evaluation is one-shot and already complete")
    validation = json.loads((output_root / "VALIDATION_LOCK.json").read_text(encoding="utf-8"))
    allowed_validation_status = {"VALIDATION_PASS"}
    if args.locked_test_after_validation:
        allowed_validation_status.add("VALIDATION_LOCKED")
    if (
        validation.get("status") not in allowed_validation_status
        or validation.get("test_accessed") is not False
    ):
        raise RuntimeError("Validation gate did not pass")
    checkpoint = torch.load(output_root / "integrated_model.pt", map_location="cpu", weights_only=False)
    model = None
    if checkpoint["use_residual_correction"]:
        model = CausalTokenResidualAdapter(**checkpoint["residual_config"]).to(device)
        model.load_state_dict(checkpoint["residual_adapter"])
        model.eval()
    test_predictions = load_predictions(prediction_root, "test")
    test_indices = np.flatnonzero(data["split"] == "test")
    test_tokens = data[feature_key][test_indices].astype(np.float32)
    test_comparator = load_comparator(comparator_root, "test")
    metrics, family_rows, cell_rows, corrections = exact_metrics(
        model,
        test_tokens,
        data,
        "test",
        test_predictions,
        test_comparator,
        args.batch_size,
        device,
    )
    student = metrics["student"]
    comparison_baselines = ["pcsa"]
    if "batterymformer" in metrics:
        comparison_baselines.append("batterymformer")
    passed = all(
        student[metric] < metrics[baseline][metric] - 1e-8
        for baseline in comparison_baselines
        for metric in ("micro_mape_percent", "family_macro_mape_percent")
    )
    result = {
        "status": "PASS" if passed else "NO_GO",
        "model": "integrated_causal_pcsa_v2",
        "seed": args.seed,
        "test": metrics,
        "comparison_baselines": comparison_baselines,
        "test_accessed": True,
        "claim_boundary": "one-shot deployable trajectory test after locked validation gate",
    }
    write_csv(output_root / "test_per_family.csv", family_rows)
    write_csv(output_root / "test_per_cell.csv", cell_rows)
    np.save(output_root / "test_corrections_float16.npy", corrections.astype(np.float16))
    write_json(marker, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
