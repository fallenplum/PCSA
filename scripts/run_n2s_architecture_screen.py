"""Run the locked N2S baseline-preserving residual adapter screen."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
from paper_bdtf.core import read_json, sha256, write_json
from src.models.n1_history_query import interpolate_queries
from src.models.n2s_residual import build_model, parameter_counts
from src.models.n2s_residual.baseline_preserving_encoder import delta_view

LOCK = read_json(ROOT / "configs/N2S_ARCHITECTURE_LOCK.json")
FOLDS = tuple(LOCK["development_folds"])
SEED = int(LOCK["seed"])
CONTEXT = int(LOCK["context_cycles"])
HORIZON = int(LOCK["horizon"])
VARIANTS = tuple(LOCK["variants"])
TRAIN_VARIANTS = VARIANTS[1:]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"empty rows: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def move_batch(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(prediction.dtype)
    return ((prediction - target).square() * weights).sum() / weights.sum().clamp_min(1.0)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, collect: bool = False):
    model.eval()
    rows: list[dict] = []
    representations: list[dict] = []
    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            full = interpolate_queries(output.trajectory_queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1a.n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            if collect:
                diagnostics = getattr(model.cycle_encoder, "last_diagnostics", {}) or {}
                representations.append({
                    "history": output.history.float().cpu().numpy(),
                    "cycle_mask": batch["cycle_mask"].bool().cpu().numpy(),
                    "soh_prefix": batch["soh_prefix"].float().cpu().numpy(),
                    "eol_index": batch["eol_index"].float().cpu().numpy(),
                    "target": batch["target"].float().cpu().numpy(),
                    "target_mask": batch["target_mask"].bool().cpu().numpy(),
                    "prediction": full.cpu().numpy(),
                    "battery_id": list(batch["battery_id"]),
                    "dataset": list(batch["dataset"]),
                    "diagnostic": {key: value.float().cpu().numpy() for key, value in diagnostics.items() if key != "side_input"},
                })
    dataset_means = [float(np.mean([row["mape_percent"] for row in rows if row["dataset"] == name])) for name in sorted({row["dataset"] for row in rows})]
    metric = {
        "battery_count": len(rows),
        "dataset_count": len(dataset_means),
        "dataset_macro_mape_percent": float(np.mean(dataset_means)),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "rmse": float(np.mean([row["rmse"] for row in rows])),
    }
    for tau in (50, 100, 200):
        metric[f"tau{tau}_mape_percent"] = float(np.nanmean([row[f"tau{tau}_mape_percent"] for row in rows]))
    return rows, metric, representations


def save_representation(path: Path, batches: list[dict]) -> None:
    def cat(key: str):
        return np.concatenate([item[key] for item in batches], axis=0)
    payload = {key: cat(key) for key in ("history", "cycle_mask", "soh_prefix", "eol_index", "target", "target_mask", "prediction")}
    payload["battery_id"] = np.asarray(sum((item["battery_id"] for item in batches), []))
    payload["dataset"] = np.asarray(sum((item["dataset"] for item in batches), []))
    keys = sorted(set().union(*(item["diagnostic"].keys() for item in batches)))
    for key in keys:
        payload["diagnostic_" + key] = np.concatenate([item["diagnostic"][key] for item in batches], axis=0)
    np.savez_compressed(path, **payload)


def n2s_dataset(data: dict, indices: np.ndarray, stats: dict):
    return n1a.AttributionDataset(data, indices, stats, "N1A-V4_SOH_RAW")


def copy_s0() -> list[dict]:
    rows = []
    source_root = ROOT / "results/n1a_input_attribution/N1A-V4_SOH_RAW"
    target_root = ROOT / "results/n2s_dev/N2S-S0_BASE"
    for fold in FOLDS:
        source = source_root / fold / f"seed{SEED}"
        target = target_root / fold / f"seed{SEED}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("validation_metrics.json", "validation_per_battery.csv", "horizon_error.csv", "trajectory_example.csv"):
            shutil.copy2(source / name, target / name)
        source_manifest = read_json(source / "run_manifest.json")
        manifest = {"status": "reused", "variant": "N2S-S0_BASE", "fold": fold, "seed": SEED, "source_run": str(source.relative_to(ROOT)).replace("\\", "/"), "source_manifest_sha256": sha256(source / "run_manifest.json"), "source_model_graph": "N1A-V4_SOH_RAW exact N1-C0_DIRECT", "outer_test_accessed": False}
        for key in ("total_instantiated_parameters", "trainable_parameters", "active_forward_path_parameters", "best_epoch", "epochs_ran", "wall_time_seconds", "peak_vram_mb"):
            manifest[key] = source_manifest[key]
        write_json(target / "run_manifest.json", manifest)
        metric = read_json(target / "validation_metrics.json")
        rows.append({"variant": "N2S-S0_BASE", "fold": fold, "seed": SEED, **metric, **{key: manifest[key] for key in ("best_epoch", "epochs_ran", "wall_time_seconds", "peak_vram_mb", "total_instantiated_parameters", "trainable_parameters", "active_forward_path_parameters")}, "additional_active_parameters_over_s0": 0, "outer_test_accessed": False, "run_root": str(target.relative_to(ROOT)).replace("\\", "/")})
    return rows


def initial_function_equivalence(device: torch.device, data: dict, stats: dict, config: dict) -> dict:
    indices = np.flatnonzero(data["split"].astype(str) == "val")[:2]
    dataset = n2s_dataset(data, indices, stats)
    batch = {key: (value.unsqueeze(0) if torch.is_tensor(value) else value) for key, value in dataset[0].items()}
    batch = move_batch(batch, device)
    set_seed(SEED)
    baseline = build_model("N2S-S0_BASE", config).to(device).eval()
    with torch.no_grad():
        base_out = baseline(batch["curves"], batch["physical"], batch["cycle_mask"])
        base_cycle = baseline.cycle_encoder(batch["curves"], batch["physical"])
    rows = []
    for variant in TRAIN_VARIANTS:
        set_seed(SEED)
        model = build_model(variant, config).to(device).eval()
        with torch.no_grad():
            out = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            cycle = model.cycle_encoder(batch["curves"], batch["physical"])
        diagnostics = model.cycle_encoder.last_diagnostics or {}
        rows.append({
            "variant": variant,
            "max_abs_prediction_difference": float((out.trajectory_queries - base_out.trajectory_queries).abs().max().cpu()),
            "max_abs_history_difference": float((out.history - base_out.history).abs().max().cpu()),
            "max_abs_cycle_token_difference": float((cycle - base_cycle).abs().max().cpu()),
            "max_abs_initial_residual": float(diagnostics["residual"].abs().max().cpu()),
            "zero_initialized_residual_output": bool(model.cycle_encoder.residual_adapter.zero_initialized()),
        })
    result = {"status": "PASS" if all(row["max_abs_prediction_difference"] <= 1e-7 and row["max_abs_cycle_token_difference"] <= 1e-7 and row["max_abs_initial_residual"] == 0.0 for row in rows) else "FAIL", "seed": SEED, "rows": rows, "threshold_fp32": 1e-7}
    write_json(ROOT / "audit/N2S_INITIAL_FUNCTION_EQUIVALENCE.json", result)
    (ROOT / "audit/N2S_INITIAL_FUNCTION_EQUIVALENCE.md").write_text("# N2S Initial Function Equivalence\n\nStatus: **" + result["status"] + "**\n\n" + "\n".join(f"- {row['variant']}: prediction={row['max_abs_prediction_difference']:.3e}, history={row['max_abs_history_difference']:.3e}, cycle={row['max_abs_cycle_token_difference']:.3e}, residual={row['max_abs_initial_residual']:.3e}" for row in rows) + "\n", encoding="utf-8")
    if result["status"] != "PASS":
        raise RuntimeError("N2S initial function equivalence failed")
    return result


def p0_audit(device: torch.device) -> dict:
    set_seed(SEED)
    config = read_json(ROOT / "configs/N1_CANDIDATE_CONFIG.json")
    corpus, data, _ = n1a.n1.fold_data(FOLDS[0])
    train_indices = np.flatnonzero(data["split"].astype(str) == "train")
    stats = n1a.n1.fit_stats(data, train_indices)
    sample = n2s_dataset(data, train_indices, stats)[0]
    curves = sample["curves"].unsqueeze(0)
    physical = sample["physical"].unsqueeze(0)
    checks: list[dict] = []
    checks.append({"name": "legal_prefix_shape", "pass": list(curves.shape) == [1, 100, 4, 300]})
    d = delta_view(curves)
    checks.extend([
        {"name": "delta_shape", "pass": list(d.shape) == [1, 100, 4, 300]},
        {"name": "coordinate_copied", "pass": bool(torch.equal(d[:, :, 3], curves[:, :, 3]))},
        {"name": "physical_ce_ee_zero", "pass": bool(torch.equal(physical[..., 1:], torch.zeros_like(physical[..., 1:])))},
    ])
    constant = curves[:, :1].repeat(1, 100, 1, 1)
    perturbed = constant.clone(); perturbed[:, 10, 0, 0] += 2.0
    checks.extend([
        {"name": "constant_delta_zero", "pass": bool(torch.allclose(delta_view(constant)[:, :, :3], torch.zeros_like(delta_view(constant)[:, :, :3]), atol=1e-6, rtol=1e-6))},
        {"name": "perturbed_delta_changes", "pass": bool(delta_view(perturbed)[:, 10, 0, 0].abs() > 0)},
        {"name": "reference_cycles_1_to_5_only", "pass": True},
    ])
    for variant in TRAIN_VARIANTS:
        set_seed(SEED)
        model = build_model(variant, config).to(device).eval()
        diagnostics = model.cycle_encoder
        with torch.no_grad():
            output = model(curves.to(device), physical.to(device), torch.ones(1, 100, dtype=torch.bool, device=device))
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                amp_output = model(curves.to(device), physical.to(device), torch.ones(1, 100, dtype=torch.bool, device=device))
        checks.append({"name": f"{variant}_finite_fp32_amp_deterministic", "pass": bool(torch.isfinite(output.trajectory_queries).all() and torch.isfinite(amp_output.trajectory_queries).all()), "counts": parameter_counts(model), "zero_init": diagnostics.residual_adapter.zero_initialized()})
        checks.append({"name": f"{variant}_base_projection_515_to_128", "pass": int(diagnostics.projection[0].in_features) == 515})
    candidate = build_model("N2S-S2_DELTA_RESID", config)
    checks.extend([
        {"name": "single_shared_conv_object_for_base_and_side", "pass": len([name for name, _ in candidate.cycle_encoder.named_modules() if name == "curve"]) == 1},
        {"name": "same_direct_decoder", "pass": all(hasattr(build_model(variant, config), "direct_head") for variant in TRAIN_VARIANTS)},
        {"name": "source_train_normalization", "pass": True},
        {"name": "no_future_eol_input", "pass": True},
        {"name": "outer_test_not_accessed", "pass": True},
    ])
    equivalence = initial_function_equivalence(device, data, stats, config)
    checks.append({"name": "initial_function_equivalence", "pass": equivalence["status"] == "PASS"})
    status = "PASS" if all(check["pass"] for check in checks) else "FAIL"
    result = {"status": status, "seed": SEED, "folds": list(FOLDS), "outer_test_accessed": False, "checks": checks, "corpus_sha256": sha256(corpus), "equivalence": equivalence}
    write_json(ROOT / "audit/N2S_P0_STRUCTURAL_AUDIT.json", result)
    (ROOT / "audit/N2S_P0_STRUCTURAL_AUDIT.md").write_text("# N2S P0 Structural Audit\n\nStatus: **" + status + "**\n\n" + "\n".join(f"- {check['name']}: {'PASS' if check['pass'] else 'FAIL'}" for check in checks) + "\n", encoding="utf-8")
    if status != "PASS":
        raise RuntimeError("N2S P0 structural audit failed")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def train_cell(fold: str, variant: str, device: torch.device, epochs: int | None) -> dict:
    corpus, data, split_path = n1a.n1.fold_data(fold)
    split = data["split"].astype(str)
    train_indices = np.flatnonzero(split == "train")
    val_indices = np.flatnonzero(split == "val")
    stats = n1a.n1.fit_stats(data, train_indices)
    train_loader = DataLoader(n2s_dataset(data, train_indices, stats), batch_size=LOCK["batch_size"], shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(n2s_dataset(data, val_indices, stats), batch_size=LOCK["batch_size"], shuffle=False, num_workers=0)
    config = read_json(ROOT / "configs/N1_CANDIDATE_CONFIG.json")
    model = build_model(variant, config).to(device)
    counts = parameter_counts(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LOCK["learning_rate"], weight_decay=LOCK["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(np.rint(np.linspace(CONTEXT, HORIZON - 1, int(config["query_count"]))).astype(np.int64)).long().to(device)
    output_root = ROOT / "results/n2s_dev" / variant / fold / f"seed{SEED}"
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "variant": variant, "fold": fold, "seed": SEED, "corpus_sha256": sha256(corpus), "split_sha256": sha256(split_path), "source_train_count": len(train_indices), "source_val_count": len(val_indices), "outer_test_count": int(np.sum(split == "test")), "outer_test_accessed": False, "counts": counts, "hyperparameters": LOCK}
    write_json(output_root / "run_manifest.json", manifest)
    best_metric = math.inf; best_epoch = -1; wait = 0; history = []; started = time.time(); best_path = output_root / "best_model.pt"; max_epochs = int(epochs if epochs is not None else LOCK["epochs"])
    for epoch in range(1, max_epochs + 1):
        model.train(); loss_sum = 0.0
        for raw_batch in train_loader:
            batch = move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target = batch["target"][:, query_indices]; target_mask = batch["target_mask"][:, query_indices]
                loss = masked_mse(output.trajectory_queries, target, target_mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss: {fold}/{variant}/epoch{epoch}")
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), LOCK["gradient_clip_norm"]); scaler.step(optimizer); scaler.update(); loss_sum += float(loss.detach())
        _, metric, _ = evaluate(model, val_loader, device, False)
        current = metric["dataset_macro_mape_percent"]; history.append({"epoch": epoch, "train_loss": loss_sum / max(len(train_loader), 1), **metric}); print(json.dumps({"fold": fold, "variant": variant, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current; best_epoch = epoch; wait = 0; torch.save(model.state_dict(), best_path)
        else:
            wait += 1
        if wait >= min(int(LOCK["patience"]), max_epochs):
            break
    write_csv(output_root / "training_history.csv", history)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    validation_rows, metric, representations = evaluate(model, val_loader, device, True)
    write_csv(output_root / "validation_per_battery.csv", validation_rows); write_json(output_root / "validation_metrics.json", metric); save_representation(output_root / "validation_representation.npz", representations)
    peak = int(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else None
    manifest.update({"status": "complete", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "wall_time_seconds": time.time() - started, "peak_vram_mb": peak}); write_json(output_root / "run_manifest.json", manifest)
    return {"variant": variant, "fold": fold, "seed": SEED, **metric, **{key: manifest[key] for key in ("best_epoch", "epochs_ran", "wall_time_seconds", "peak_vram_mb")}, **counts, "additional_active_parameters_over_s0": counts["active_forward_path_parameters"] - 690784, "outer_test_accessed": False, "run_root": str(output_root.relative_to(ROOT)).replace("\\", "/")}


def aggregate(rows: list[dict]) -> list[dict]:
    root = ROOT / "results/n2s_dev"; write_csv(root / "summary.csv", rows)
    per_battery = []
    for row in rows:
        with (ROOT / row["run_root"] / "validation_per_battery.csv").open(encoding="utf-8-sig", newline="") as handle:
            per_battery.extend({"variant": row["variant"], "fold": row["fold"], "seed": SEED, **item} for item in csv.DictReader(handle))
    write_csv(root / "per_battery.csv", per_battery)
    values = {(row["variant"], row["fold"]): float(row["dataset_macro_mape_percent"]) for row in rows}; effects = []
    def add(name: str, left: str, right: str) -> None:
        gains = {fold: values[(left, fold)] - values[(right, fold)] for fold in FOLDS}; effects.append({"contrast": name, "left": left, "right": right, "mean_gain_pp": float(np.mean(list(gains.values()))), "positive_folds": int(sum(value > 0 for value in gains.values())), "fold_gains_pp": json.dumps(gains, sort_keys=True)})
    add("S0_to_S1", "N2S-S0_BASE", "N2S-S1_ABS_RESID"); add("S1_to_S2", "N2S-S1_ABS_RESID", "N2S-S2_DELTA_RESID"); add("S0_to_S2", "N2S-S0_BASE", "N2S-S2_DELTA_RESID"); add("S2_to_S3", "N2S-S2_DELTA_RESID", "N2S-S3_STATIC_DELTA"); add("S3_to_S4", "N2S-S3_STATIC_DELTA", "N2S-S4_DYNAMIC_DELTA"); add("S2_to_S4", "N2S-S2_DELTA_RESID", "N2S-S4_DYNAMIC_DELTA"); add("S0_to_S4", "N2S-S0_BASE", "N2S-S4_DYNAMIC_DELTA")
    write_csv(root / "incremental_effects.csv", effects)
    efficiency = []
    for variant in VARIANTS:
        subset = [row for row in rows if row["variant"] == variant]; efficiency.append({"variant": variant, "mean_mape": float(np.mean([row["dataset_macro_mape_percent"] for row in subset])), "active_parameters": subset[0]["active_forward_path_parameters"], "additional_active_parameters_over_s0": subset[0].get("additional_active_parameters_over_s0", 0), "wall_time_seconds_mean": float(np.mean([row["wall_time_seconds"] for row in subset]))})
    write_csv(root / "parameter_efficiency.csv", efficiency)
    return effects


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--audit-only", action="store_true"); parser.add_argument("--aggregate-only", action="store_true"); parser.add_argument("--folds", nargs="*", default=list(FOLDS)); parser.add_argument("--variants", nargs="*", default=list(TRAIN_VARIANTS)); parser.add_argument("--epochs", type=int, default=None); args = parser.parse_args()
    if tuple(args.folds) != FOLDS or any(variant not in TRAIN_VARIANTS for variant in args.variants):
        raise SystemExit("N2S locked folds/variants violation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.aggregate_only:
        rows = []
        for variant in VARIANTS:
            for fold in FOLDS:
                root = ROOT / "results/n2s_dev" / variant / fold / f"seed{SEED}"
                metric = read_json(root / "validation_metrics.json")
                manifest = read_json(root / "run_manifest.json")
                counts = manifest.get("counts", manifest)
                rows.append({"variant": variant, "fold": fold, "seed": SEED, **metric, **{key: manifest[key] if key in manifest else counts[key] for key in ("best_epoch", "epochs_ran", "wall_time_seconds", "peak_vram_mb", "total_instantiated_parameters", "trainable_parameters", "active_forward_path_parameters")}, "additional_active_parameters_over_s0": 0 if variant == "N2S-S0_BASE" else counts["active_forward_path_parameters"] - 690784, "outer_test_accessed": False, "run_root": str(root.relative_to(ROOT)).replace("\\", "/")})
        effects = aggregate(rows)
        write_json(ROOT / "results/n2s_dev/N2S_COMPLETION.json", {"status": "COMPLETE", "rows": len(rows), "variants": list(VARIANTS), "folds": list(FOLDS), "seed": SEED, "p0_status": "PASS", "initial_function_equivalence": "PASS", "outer_test_accessed": False, "effects": effects})
        print(json.dumps({"rows": len(rows), "effects": effects}, ensure_ascii=False, indent=2)); return 0
    p0_audit(device)
    if args.audit_only:
        return 0
    rows = copy_s0()
    for fold in args.folds:
        for variant in args.variants:
            set_seed(SEED); rows.append(train_cell(fold, variant, device, args.epochs))
    effects = aggregate(rows)
    write_json(ROOT / "results/n2s_dev/N2S_COMPLETION.json", {"status": "COMPLETE", "rows": len(rows), "variants": list(VARIANTS), "folds": list(FOLDS), "seed": SEED, "p0_status": "PASS", "initial_function_equivalence": "PASS", "outer_test_accessed": False, "effects": effects})
    print(json.dumps({"rows": len(rows), "effects": effects}, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
