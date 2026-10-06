"""Run SAED4R's baseline-preserving global/local fusion audit.

B0 is reused from the completed T1 A1 true-anchor artifacts.  B1/B2/B3 keep
the exact H0 direct path and train only a zero-start correction around it.  No
checkpoint or prediction array is written; selected-state gate diagnostics
are reduced to JSON scalars and horizon curves.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
import run_saed0 as saed0
import run_saed3r_attribution as parent
from src.models.saed4r_baseline_preserving_fusion import (
    BaselinePreservingFusionModel,
    active_parameter_count,
    component_hash,
)

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
NEW_CELLS = ("B1", "B2", "B3")
CELLS = ("B0", "B1", "B2", "B3")
CONTEXT = 100
HORIZON = 5000
QUERY_COUNT = 128
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)
OUT = ROOT / "results/saed4r_baseline_preserving_fusion"
LOCK = ROOT / "configs/SAED4R_BASELINE_PRESERVING_GLOBAL_LOCAL_FUSION_LOCK.json"
PROTOCOL = "SAED4R_BASELINE_PRESERVING_GLOBAL_LOCAL_FUSION"
ACTIVE_PARAMETER_COUNT = 1_579_268


class SourceIndexedDataset(saed0.SAEDDataset):
    """SAED-0 tensors with the source-row index retained for order hashing."""

    def __getitem__(self, item: int) -> dict[str, Any]:
        row = super().__getitem__(item)
        row["source_index"] = int(self.indices[item])
        return row


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    if not fields:
        fields = ["status"]
        rows = [{"status": "EMPTY_RESULT"}]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    parent.set_seed(seed)


def tensor_state_hash(module: nn.Module) -> str:
    return parent.tensor_state_hash(module)


def metric_from_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    domains = [{"domain": name, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for name, values in sorted(grouped.items())]
    values = np.asarray([row["risk_mape_percent"] for row in domains], dtype=np.float64)
    metric = {
        "battery_count": len(rows),
        "dataset_count": len(domains),
        "dataset_macro_mape_percent": float(values.mean()),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "rmse": float(np.mean([row["rmse"] for row in rows])),
        "tau50_mape_percent": float(np.nanmean([row["tau50_mape_percent"] for row in rows])),
        "tau100_mape_percent": float(np.nanmean([row["tau100_mape_percent"] for row in rows])),
        "tau200_mape_percent": float(np.nanmean([row["tau200_mape_percent"] for row in rows])),
        "source_domain_risk_std_percent": float(values.std()),
        "source_domain_risk_max_percent": float(values.max()),
        "source_domain_risk_min_percent": float(values.min()),
    }
    return domains, metric


def evaluate(model: BaselinePreservingFusionModel, loader: DataLoader, device: torch.device, collect_behavior: bool = False):
    model.eval()
    rows: list[dict[str, Any]] = []
    gates: list[np.ndarray] = []
    corrections: list[np.ndarray] = []
    gated_corrections: list[np.ndarray] = []
    baselines: list[np.ndarray] = []
    with torch.no_grad():
        for raw in loader:
            batch = saed0.batch_to_device(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
            full = parent.n1.interpolate_queries(output.trajectory_queries.float(), model.base.query_positions.float(), HORIZON)
            rows.extend(parent.n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            if collect_behavior:
                gates.append(output.fusion_gate.float().cpu().numpy())
                corrections.append(output.correction.float().cpu().numpy())
                gated_corrections.append((output.fusion_gate * output.correction).float().cpu().numpy())
                baselines.append(output.baseline_queries.float().cpu().numpy())
    if not rows:
        raise RuntimeError("validation produced no rows")
    domains, metric = metric_from_rows(rows)
    behavior = None
    if collect_behavior:
        behavior = {
            "gate": np.concatenate(gates, axis=0),
            "correction": np.concatenate(corrections, axis=0),
            "gated_correction": np.concatenate(gated_corrections, axis=0),
            "baseline": np.concatenate(baselines, axis=0),
        }
    return rows, domains, metric, behavior


def _interp_curve(query_values: np.ndarray, positions: np.ndarray, offsets: list[int]) -> dict[str, float]:
    x = positions.astype(np.float64) - float(CONTEXT)
    mean_curve = query_values.mean(axis=0)
    return {str(offset): float(np.interp(float(offset), x, mean_curve)) for offset in offsets}


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def behavior_diagnostics(behavior: dict[str, np.ndarray], model: BaselinePreservingFusionModel) -> dict[str, Any]:
    positions = model.base.query_positions.detach().cpu().numpy().astype(np.float64)
    offsets = [50, 100, 200]
    gate = behavior["gate"]
    correction = behavior["correction"]
    gated = behavior["gated_correction"]
    horizon_offsets = positions - float(CONTEXT)
    mean_gate = gate.mean(axis=0)
    diagnostics = {
        "gate_enabled": model.cell == "B3",
        "gate_mode": "learned_horizon_gate" if model.cell == "B3" else "locked_one",
        "gate_mean_by_future_horizon": _interp_curve(gate, positions, offsets),
        "gate_std_by_future_horizon": _interp_curve(gate.std(axis=0, keepdims=True), positions, offsets),
        "gate_horizon_pearson_corr": _pearson(mean_gate, horizon_offsets),
        "gate_horizon_pearson_corr_flattened": _pearson(gate.reshape(-1), np.tile(horizon_offsets, gate.shape[0])),
        "correction_mean_abs_by_future_horizon": _interp_curve(np.abs(correction), positions, offsets),
        "correction_mean_signed_by_future_horizon": _interp_curve(correction, positions, offsets),
        "gated_correction_mean_abs_by_future_horizon": _interp_curve(np.abs(gated), positions, offsets),
        "baseline_residual_mean_abs_by_future_horizon": _interp_curve(np.abs(behavior["baseline"]), positions, offsets),
        "gate_query_axis_std_mean": float(np.mean(gate.std(axis=1))),
        "gate_query_axis_std_max": float(np.max(gate.std(axis=1))),
        "correction_global_mean_abs": float(np.mean(np.abs(correction))),
        "gated_correction_global_mean_abs": float(np.mean(np.abs(gated))),
        "query_positions": [float(value) for value in positions],
        "future_horizon_definition": "physical query position minus observed cycle 100",
    }
    return diagnostics


def initial_behavior_audit(model: BaselinePreservingFusionModel, batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        output = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
        global_summary = model.h0_summary(model.base, batch["curves"], batch["physical"], batch["cycle_mask"])
        exact = batch["anchor_soh"].to(global_summary.dtype).unsqueeze(-1) + model.base.direct_head(global_summary)
        diff = (output.trajectory_queries - exact).abs()
    return {
        "initial_output_max_abs_diff_vs_h0": float(diff.max().item()),
        "initial_output_mean_abs_diff_vs_h0": float(diff.mean().item()),
        "zero_start_exact": bool(float(diff.max().item()) == 0.0),
    }


def _b0_candidates(fold: str, seed: int) -> list[Path]:
    return [
        ROOT / "results/t1_multiseed_within_domain/A1_true_anchor" / fold / f"seed{seed}",
        ROOT / "results/t1_target_coordinate_matched/A1_true_anchor" / fold / f"seed{seed}",
    ]


def load_b0_row(fold: str, seed: int) -> dict[str, Any]:
    candidates = [path for path in _b0_candidates(fold, seed) if (path / "run_manifest.json").is_file() and (path / "validation_metrics.json").is_file()]
    root = next((path for path in candidates if (path / "source_domain_risk.csv").is_file()), candidates[0] if candidates else None)
    if root is None:
        raise FileNotFoundError(f"B0 T1 A1 artifact missing for {fold}/seed{seed}")
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") not in {"COMPLETE", "REUSED_COMPLETE"} or manifest.get("outer_test_accessed") is not False:
        raise RuntimeError(f"B0 reuse audit failed: {root}")
    metrics = json.loads((root / "validation_metrics.json").read_text(encoding="utf-8"))
    risk_path = root / "source_domain_risk.csv"
    risk_rows = list(csv.DictReader(risk_path.open(encoding="utf-8-sig", newline=""))) if risk_path.is_file() else []
    risks = np.asarray([float(row.get("risk_mape_percent", row.get("mape_percent"))) for row in risk_rows], dtype=float)
    row = {
        "cell": "B0", "fold": fold, "seed": seed, **metrics,
        "source_domain_risk_std_percent": float(risks.std()) if risks.size else None,
        "source_domain_risk_max_percent": float(risks.max()) if risks.size else None,
        "source_domain_risk_min_percent": float(risks.min()) if risks.size else None,
        "parameter_count": int(manifest.get("parameter_count", 807652)),
        "active_parameter_count": int(manifest.get("parameter_count", 807652)),
        "best_epoch": manifest.get("best_epoch", "REUSED"),
        "epochs_ran": manifest.get("epochs_ran", "REUSED"),
        "run_root": str(root.relative_to(ROOT)).replace("\\", "/"),
        "outer_test_accessed": False, "reused": True,
    }
    return row


def train_cell(fold: str, cell: str, seed: int, device: torch.device, epochs_override: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    corpus, data, split_path, train_idx, val_idx, stats, _global = saed0.fold_setup(fold)
    train_ds = SourceIndexedDataset(data, train_idx, stats, "N1A-V4_SOH_RAW")
    val_ds = SourceIndexedDataset(data, val_idx, stats, "N1A-V4_SOH_RAW")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    model = BaselinePreservingFusionModel(cell, context_cycles=CONTEXT, horizon=HORIZON, query_count=QUERY_COUNT).to(device)
    if active_parameter_count(model) != ACTIVE_PARAMETER_COUNT:
        raise AssertionError(f"active parameter mismatch: {active_parameter_count(model)}")
    first_batch = saed0.batch_to_device(next(iter(val_loader)), device)
    initial_audit = initial_behavior_audit(model, first_batch, device)
    if not initial_audit["zero_start_exact"]:
        raise AssertionError(f"zero-start audit failed for {cell}/{fold}/seed{seed}: {initial_audit}")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(QUERY_INDICES).long().to(device)
    run_epochs = int(epochs_override if epochs_override is not None else 40)
    patience = min(10, run_epochs)
    output = OUT / cell / fold / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest: dict[str, Any] = {
        "status": "RUNNING", "protocol": PROTOCOL, "cell": cell, "fold": fold, "seed": seed,
        "input_variant": "N1A-V4_SOH_RAW", "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)),
        "outer_test_count": int(np.sum(data["split"].astype(str) == "test")), "outer_test_accessed": False,
        "target_labels_used": True, "source_validation_labels_used": True, "target_domain_labels_used": False,
        "eol_or_lifetime_input": False, "future_soh_input": False, "target_domain_statistics": False, "dataset_id_input": False,
        "corpus_sha256": parent.file_sha256(corpus), "split_sha256": parent.file_sha256(split_path), "lock_sha256": parent.file_sha256(LOCK),
        "optimizer": {"family": "AdamW", "learning_rate": 3e-4, "weight_decay": 1e-4, "batch_size": 32, "epochs": run_epochs, "patience": patience, "gradient_clip_norm": 1.0},
        "parameter_count": int(sum(p.numel() for p in model.parameters())), "active_parameter_count": active_parameter_count(model),
        "initial_model_state_hash": tensor_state_hash(model), "initial_h0_base_hash": component_hash(model.base),
        "initial_auxiliary_hash": component_hash(model.auxiliary_encoder), "initial_correction_hash": component_hash(model.correction_field),
        "initial_gate_hash": component_hash(model.horizon_gate), "initial_behavior_audit": initial_audit,
        "matching_contract": {"h0_path_unchanged": True, "baseline_formula": "SOH_100 + base.direct_head(h0_summary)", "b1_b2_gate": "locked one", "b3_gate": "learned sigmoid horizon gate", "zero_start": True},
        "device": str(device), "started_at": started,
    }
    write_json(output / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history_rows: list[dict[str, Any]] = []
    order_hashes: list[dict[str, Any]] = []
    for epoch in range(1, run_epochs + 1):
        model.train()
        total_loss = 0.0
        order: list[int] = []
        for raw in train_loader:
            batch = saed0.batch_to_device(raw, device)
            if "source_index" in batch:
                order.extend(int(v) for v in batch["source_index"].detach().cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output_batch = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                loss = n1a.masked_mse(output_batch.trajectory_queries, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu())
        order_hashes.append({"epoch": epoch, "source_order_sha256": parent.array_sha256(np.asarray(order, dtype=np.int64)), "sample_count": len(order)})
        _, _, val_metric, _ = evaluate(model, val_loader, device, collect_behavior=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        history_rows.append({"epoch": epoch, "train_loss": total_loss / max(len(train_loader), 1), **val_metric})
        print(json.dumps({"stage": "SAED4R", "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError(f"no selected state for {cell}/{fold}/seed{seed}")
    model.load_state_dict(best_state, strict=True)
    rows, domains, val_metric, behavior = evaluate(model, val_loader, device, collect_behavior=True)
    diagnostics = behavior_diagnostics(behavior, model)
    write_csv(output / "training_history.csv", history_rows)
    write_json(output / "training_order_hashes.json", {"epochs": order_hashes, "loader_seed": seed})
    write_csv(output / "validation_per_battery.csv", rows)
    write_csv(output / "source_domain_risk.csv", domains)
    write_json(output / "validation_metrics.json", val_metric)
    write_json(output / "decoder_diagnostics.json", diagnostics)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history_rows), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "validation_predictions_retained": False, "checkpoint_retained": False, "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(output / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, **val_metric, **diagnostics, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "parameter_count": manifest["parameter_count"], "active_parameter_count": manifest["active_parameter_count"], "wall_time_seconds": manifest["wall_time_seconds"], "run_root": str(output.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False, "reused": False}


def structural_probe() -> dict[str, Any]:
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    models = {cell: BaselinePreservingFusionModel(cell) for cell in NEW_CELLS}
    counts = {cell: active_parameter_count(model) for cell, model in models.items()}
    aux_counts = {cell: int(sum(p.numel() for p in model.auxiliary_encoder.parameters())) for cell, model in models.items()}
    probe = torch.randn(1, 100, 4, 300)
    physical = torch.randn(1, 100, 3)
    mask = torch.ones(1, 100, dtype=torch.bool)
    anchor = torch.full((1,), 0.9)
    stats: dict[str, Any] = {}
    for cell, model in models.items():
        model.eval()
        with torch.no_grad():
            out = model(probe, physical, mask, anchor)
        stats[cell] = {"trajectory_shape": list(out.trajectory_queries.shape), "gate_shape": list(out.fusion_gate.shape), "initial_output_max_abs_diff_vs_h0": initial_behavior_audit(model, {"curves": probe, "physical": physical, "cycle_mask": mask, "anchor_soh": anchor}, torch.device("cpu"))["initial_output_max_abs_diff_vs_h0"], "gate_query_std": float(out.fusion_gate.std().item()), "finite": bool(torch.isfinite(out.trajectory_queries).all() and torch.isfinite(out.fusion_gate).all())}
    result = {
        "protocol": PROTOCOL, "status": "PASS" if all(value == ACTIVE_PARAMETER_COUNT for value in counts.values()) else "FAIL",
        "active_parameter_count": counts, "expected_active_parameter_count": ACTIVE_PARAMETER_COUNT,
        "auxiliary_parameter_count": aux_counts, "expected_auxiliary_parameter_count": 722850,
        "same_local_or_generic_capacity": len(set(aux_counts.values())) == 1,
        "correction_last_projection_zero": all(float(model.correction_field.net[-1].weight.abs().max()) == 0.0 and float(model.correction_field.net[-1].bias.abs().max()) == 0.0 for model in models.values()),
        "b1_b2_gate_locked_one": bool(torch.allclose(models["B1"](probe, physical, mask, anchor).fusion_gate, torch.ones(1, QUERY_COUNT)) and torch.allclose(models["B2"](probe, physical, mask, anchor).fusion_gate, torch.ones(1, QUERY_COUNT))),
        "b3_gate_has_initial_query_variation": stats["B3"]["gate_query_std"] > 1e-10,
        "initial_audits": stats,
    }
    result["status"] = "PASS" if result["status"] == "PASS" and result["same_local_or_generic_capacity"] and result["correction_last_projection_zero"] and result["b1_b2_gate_locked_one"] and result["b3_gate_has_initial_query_variation"] and all(item["finite"] and item["initial_output_max_abs_diff_vs_h0"] == 0.0 for item in stats.values()) else "FAIL"
    write_json(OUT / "SAED4R_STRUCTURAL_AUDIT.json", result)
    return result


def load_completed_rows() -> list[dict[str, Any]]:
    rows = [load_b0_row(fold, seed) for seed in SEEDS for fold in FOLDS]
    for cell in NEW_CELLS:
        for seed in SEEDS:
            for fold in FOLDS:
                root = OUT / cell / fold / f"seed{seed}"
                manifest_path = root / "run_manifest.json"
                metric_path = root / "validation_metrics.json"
                if not manifest_path.is_file() or not metric_path.is_file():
                    continue
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("status") != "COMPLETE":
                    continue
                metric = json.loads(metric_path.read_text(encoding="utf-8"))
                diagnostic = json.loads((root / "decoder_diagnostics.json").read_text(encoding="utf-8")) if (root / "decoder_diagnostics.json").is_file() else {}
                rows.append({"cell": cell, "fold": fold, "seed": seed, **metric, **diagnostic, "active_parameter_count": manifest.get("active_parameter_count"), "best_epoch": manifest.get("best_epoch"), "run_root": str(root.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False, "reused": True})
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: (str(row["cell"]), int(row["seed"]), str(row["fold"])))
    write_csv(OUT / "summary_per_cell_fold_seed.csv", rows)
    by_cell_seed: list[dict[str, Any]] = []
    for cell in CELLS:
        for seed in SEEDS:
            values = [row for row in rows if row["cell"] == cell and int(row["seed"]) == seed]
            by_cell_seed.append({"cell": cell, "seed": seed, "fold_count": len(values), "mean_dataset_macro_mape_percent": float(np.mean([float(row["dataset_macro_mape_percent"]) for row in values])) if values else float("nan"), "mean_source_domain_risk_std_percent": float(np.mean([float(row.get("source_domain_risk_std_percent", np.nan)) for row in values])) if values else float("nan"), "outer_test_accessed": bool(any(bool(row.get("outer_test_accessed", False)) for row in values))})
    write_csv(OUT / "summary_by_cell_seed.csv", by_cell_seed)
    across: list[dict[str, Any]] = []
    for cell in CELLS:
        values = [item for item in by_cell_seed if item["cell"] == cell]
        across.append({"cell": cell, "seed_count": len(values), "mean_of_seed_means_dataset_macro_mape_percent": float(np.mean([item["mean_dataset_macro_mape_percent"] for item in values])), "seed_std_dataset_macro_mape_percent": float(np.std([item["mean_dataset_macro_mape_percent"] for item in values])), "outer_test_accessed": bool(any(item["outer_test_accessed"] for item in values))})
    write_csv(OUT / "summary_across_seeds.csv", across)
    contrasts: list[dict[str, Any]] = []
    for left, right in (("B1", "B0"), ("B2", "B0"), ("B3", "B0"), ("B3", "B2")):
        for seed in SEEDS:
            lmap = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in rows if row["cell"] == left and int(row["seed"]) == seed}
            rmap = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in rows if row["cell"] == right and int(row["seed"]) == seed}
            if set(lmap) != set(FOLDS) or set(rmap) != set(FOLDS):
                continue
            deltas = {fold: lmap[fold] - rmap[fold] for fold in FOLDS}
            contrasts.append({"left_cell": left, "right_cell": right, "seed": seed, "mean_gain_pp_left_vs_right": float(np.mean([-value for value in deltas.values()])), "positive_fold_count": int(sum(value < 0 for value in deltas.values())), "fold_delta_pp_left_minus_right": deltas})
    write_csv(OUT / "contrasts_by_seed.csv", contrasts)
    summary_contrasts: dict[str, Any] = {}
    for left, right in (("B1", "B0"), ("B2", "B0"), ("B3", "B0"), ("B3", "B2")):
        values = [row for row in contrasts if row["left_cell"] == left and row["right_cell"] == right]
        summary_contrasts[f"{left}_vs_{right}"] = {"seed_count": len(values), "mean_gain_pp_across_seed_means": float(np.mean([row["mean_gain_pp_left_vs_right"] for row in values])) if values else float("nan"), "positive_seed_count": int(sum(row["mean_gain_pp_left_vs_right"] > 0 for row in values)), "positive_fold_count_total": int(sum(row["positive_fold_count"] for row in values))}
    decision = {"status": "COMPLETE" if len(rows) == len(CELLS) * len(FOLDS) * len(SEEDS) and len(contrasts) == 12 else "INCOMPLETE", "protocol": PROTOCOL, "key_comparisons": ["B1 versus B0: generic capacity correction", "B2 versus B0: local electrochemical correction", "B3 versus B2: horizon gate"], "contrasts": summary_contrasts, "cell_means": across, "outer_test_accessed": False, "target_domain_labels_used": False, "selected_gate_artifact_required": True}
    write_json(OUT / "SAED4R_DECISION.json", decision)
    write_json(OUT / "SAED4R_COMPLETION.json", {"status": decision["status"], "protocol": PROTOCOL, "folds": list(FOLDS), "seeds": list(SEEDS), "cells": list(CELLS), "fit_count": len(rows), "trained_fit_count": len([row for row in rows if row["cell"] != "B0"]), "b0_reuse_count": len([row for row in rows if row["cell"] == "B0"]), "outer_test_accessed": False, "checkpoint_retained": False, "prediction_arrays_retained": False})
    return decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--cells", nargs="*", default=list(NEW_CELLS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    if not args.folds or not set(args.folds).issubset(set(FOLDS)) or not args.cells or not set(args.cells).issubset(set(NEW_CELLS)) or not args.seeds or not set(args.seeds).issubset(set(SEEDS)):
        raise SystemExit(f"folds subset {FOLDS}; cells subset {NEW_CELLS}; seeds subset {SEEDS}")
    OUT.mkdir(parents=True, exist_ok=True)
    probe = structural_probe()
    if args.probe_only:
        print(json.dumps(probe, ensure_ascii=False, indent=2), flush=True)
        return 0 if probe["status"] == "PASS" else 1
    if probe["status"] != "PASS":
        raise SystemExit("SAED4R structural probe failed; no training started")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in args.seeds:
        for cell in args.cells:
            for fold in args.folds:
                root = OUT / cell / fold / f"seed{seed}"
                manifest_path = root / "run_manifest.json"
                metric_path = root / "validation_metrics.json"
                reusable = False
                if manifest_path.is_file() and metric_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    reusable = manifest.get("status") == "COMPLETE" and manifest.get("protocol") == PROTOCOL and manifest.get("lock_sha256") == parent.file_sha256(LOCK) and int(manifest.get("optimizer", {}).get("epochs", -1)) == int(args.epochs if args.epochs is not None else 40) and int(manifest.get("active_parameter_count", -1)) == ACTIVE_PARAMETER_COUNT
                if reusable:
                    print(json.dumps({"stage": "SAED4R", "cell": cell, "fold": fold, "seed": seed, "status": "REUSE_COMPLETE"}, ensure_ascii=False), flush=True)
                else:
                    train_cell(fold, cell, seed, device, args.epochs)
    rows = load_completed_rows()
    decision = aggregate(rows)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    return 0 if decision["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
