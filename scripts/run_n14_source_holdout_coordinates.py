"""N14: parameter-matched input-coordinate audit on unseen source domains.

Outer target batteries are pruned before Dataset construction. Inner holdout
batteries enter neither the optimizer nor checkpoint selection. The chosen
checkpoint is assessed on that source-internal unseen domain exactly once.
All checkpoints exist only in memory. Interrupted incomplete fits restart;
completed fit artifacts are reused under lock/script hash checks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
import run_n1_candidate_screen as n1
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n13_outer_lodo as shared

LOCK_PATH = ROOT / "configs" / "N14_SOURCE_HOLDOUT_COORDINATE_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text())
OUT = ROOT / "results" / "n14_source_holdout_coordinates"
CELLS = tuple(LOCK["cells"])
TASKS = tuple(LOCK["development_tasks"])
SEEDS = tuple(LOCK["seeds"])
HORIZON = int(LOCK["horizon"])
SCRIPT_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
LOCK_HASH = shared.sha256_file(LOCK_PATH)
DATA_CACHE: dict[tuple[str, str], tuple[Any, ...]] = {}
STATS_CACHE: dict[tuple[str, str], dict[str, np.ndarray]] = {}
CORPUS_HASH_CACHE: dict[str, str] = {}


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def transformed_soh(soh: torch.Tensor, mask: torch.Tensor, stats: dict[str, np.ndarray], cell: str) -> torch.Tensor:
    # Use float64 subtraction to limit cancellation in the translation audit.
    y = soh.double()
    if cell == "I0_ABSOLUTE_PREFIX":
        center = torch.as_tensor(float(stats["physical_mean"][0]), dtype=y.dtype, device=y.device)
    elif cell == "I1_MEAN_CENTERED_PREFIX":
        weights = mask.to(y.dtype)
        center = ((y * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1.0)).unsqueeze(-1)
    elif cell == "I2_STATE_CENTERED_PREFIX":
        center = y[..., 99:100]
    else:
        raise ValueError(cell)
    return ((y - center) / float(stats["physical_std"][0])).float()


class CoordinateDataset(n1a.AttributionDataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, np.ndarray], cell: str) -> None:
        super().__init__(data, indices, stats, "N1A-V4_SOH_RAW")
        self.cell = cell

    def __getitem__(self, item: int) -> dict[str, Any]:
        row = super().__getitem__(item)
        if not bool(row["cycle_mask"][99]):
            raise RuntimeError("latest SOH anchor is not observable")
        row["anchor_soh"] = row["soh_prefix"][99].clone()
        if self.cell != "I0_ABSOLUTE_PREFIX":
            row["physical"][:, 0] = transformed_soh(row["soh_prefix"], row["cycle_mask"], self.stats, self.cell)
        return row


class CoordinateModel(nn.Module):
    def __init__(self, cell: str, device: torch.device) -> None:
        super().__init__()
        self.cell = cell
        self.base = n7.build_base(device)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, soh_prefix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.base(curves, physical, cycle_mask)
        return output.trajectory_queries, torch.zeros_like(output.trajectory_queries)


def load_task(task: dict[str, str]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, Path]:
    cache_key = (task["outer_fold"], task["inner_holdout"])
    if cache_key in DATA_CACHE:
        return DATA_CACHE[cache_key]
    path = ROOT / "cache" / "fold_corpora" / f"{task['outer_fold']}.npz"
    with np.load(path, allow_pickle=False) as pack:
        split_all = pack["split"].astype(str)
        keep = np.flatnonzero(np.isin(split_all, ["train", "val"]))
        data = {}
        for key in pack.files:
            values = pack[key]
            data[key] = values[keep] if values.ndim > 0 and len(values) == len(split_all) else values
    split = data["split"].astype(str)
    domains = data["canonical_dataset_id"].astype(str)
    if np.any(split == "test") or np.any(domains == task["outer_fold"]):
        raise RuntimeError("outer target survived pruning")
    unseen = domains == task["inner_holdout"]
    train = np.flatnonzero((split == "train") & ~unseen)
    val = np.flatnonzero((split == "val") & ~unseen)
    inner = np.flatnonzero(unseen)
    if min(len(train), len(val), len(inner)) == 0:
        raise RuntimeError(f"empty nested source split for {task}")
    if set(data["file_name"][inner]) & set(data["file_name"][np.r_[train, val]]):
        raise RuntimeError("inner battery leakage")
    result = (data, train, val, inner, path)
    DATA_CACHE[cache_key] = result
    return result


def id_hash(data: dict[str, np.ndarray], indices: np.ndarray) -> str:
    return hashlib.sha256("\n".join(str(v) for v in data["file_name"][indices]).encode()).hexdigest()


def translation_diagnostic(model: CoordinateModel, loader: DataLoader, stats: dict[str, np.ndarray], device: torch.device) -> dict[str, Any]:
    model.eval()
    features_max, drift_sum, count = {}, {}, {}
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device)
            original, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
            for delta in (-0.5, -0.25, 0.25, 0.5):
                shifted = batch["physical"].clone()
                # SOH-only coordinate shift; V/I/Q intentionally held fixed.
                shifted[:, :, 0] = transformed_soh(batch["soh_prefix"].double() + delta, batch["cycle_mask"], stats, model.cell)
                predicted, _ = model(batch["curves"], shifted, batch["cycle_mask"], batch["soh_prefix"] + delta)
                key = str(delta)
                diff = (predicted - original).abs().float()
                features_max[key] = max(features_max.get(key, 0.0), float((shifted[:, :, 0] - batch["physical"][:, :, 0]).abs().max().item()))
                drift_sum[key] = drift_sum.get(key, 0.0) + float(diff.sum().item()) * 20.0
                count[key] = count.get(key, 0) + diff.numel()
    return {"soh_only_shift_encoded": list(features_max), "max_input_feature_difference": features_max,
            "mean_residual_drift_soh_pp": {k: drift_sum[k] / count[k] for k in count},
            "scope": "selected model, source-validation only; artificial SOH-channel counterfactual with raw curves fixed",
            "causal_limit": "Does not establish invariance to physically changing capacity, chemistry or operating protocol."}


def fit(task: dict[str, str], seed: int, cell: str, device: torch.device, out: Path, epochs: int = 40) -> dict[str, Any]:
    name = task_name(task)
    run = out / cell / name / f"seed{seed}"
    manifest_path = run / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text())
        if old.get("status") == "COMPLETE":
            if old["lock_sha256"] != LOCK_HASH or old["runner_sha256"] != SCRIPT_HASH:
                raise RuntimeError(f"stale result at {run}")
            print(json.dumps({"reused": True, "cell": cell, "task": name, "seed": seed}), flush=True)
            return old["summary_row"]
    shared.set_seed(seed)
    data, train_idx, val_idx, inner_idx, corpus = load_task(task)
    cache_key = (task["outer_fold"], task["inner_holdout"])
    if cache_key not in STATS_CACHE:
        STATS_CACHE[cache_key] = n1.fit_stats(data, train_idx)
    stats = STATS_CACHE[cache_key]
    if str(corpus) not in CORPUS_HASH_CACHE:
        CORPUS_HASH_CACHE[str(corpus)] = shared.sha256_file(corpus)
    train_ds = CoordinateDataset(data, train_idx, stats, cell)
    val_ds = CoordinateDataset(data, val_idx, stats, cell)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    model = CoordinateModel(cell, device)
    initial_hash = shared.tensor_state_hash(model.base)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != LOCK["parameter_count_all_cells"]:
        raise RuntimeError("parameter mismatch")
    manifest = {"status": "RUNNING", "protocol": LOCK["protocol"], "cell": cell, "task": task, "seed": seed,
                "lock_sha256": LOCK_HASH, "runner_sha256": SCRIPT_HASH, "corpus_sha256": CORPUS_HASH_CACHE[str(corpus)],
                "initial_core_hash": initial_hash, "parameter_count": parameters, "outer_target_accessed": False,
                "inner_holdout_used_for_training": False, "inner_holdout_used_for_epoch_selection": False,
                "source_train_count": len(train_idx), "source_val_count": len(val_idx), "inner_holdout_count": len(inner_idx),
                "train_id_sha256": id_hash(data, train_idx), "selection_id_sha256": id_hash(data, val_idx), "inner_holdout_id_sha256": id_hash(data, inner_idx),
                "normalization_statistics": {k: v.tolist() for k, v in stats.items()},
                "checkpoint_retained": False, "started_at": time.time()}
    shared.write_json(manifest_path, manifest)
    opt = LOCK["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt["learning_rate"], weight_decay=opt["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    qidx = torch.as_tensor(n6.QUERY_INDICES, dtype=torch.long, device=device)
    best_value, best_epoch, stale, best_state = math.inf, -1, 0, None
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                raw_q, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
                loss = n6.masked_loss(shared.final_queries(raw_q, batch["anchor_soh"]), target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), opt["gradient_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        _, metrics, _ = shared.evaluate(model, val_loader, device)
        current = metrics["dataset_macro_mape_percent"]
        if not np.isfinite(current):
            raise RuntimeError(f"nonfinite selection metric at {name}/{cell}/{seed}")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **metrics})
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch % 5 == 0 or epoch == 1:
            print(json.dumps({"stage": "N14", "cell": cell, "task": name, "seed": seed, "epoch": epoch, "best_epoch": best_epoch, "source_val_mape": current}), flush=True)
        if stale >= opt["patience"]:
            break
    if best_state is None:
        raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True)
    selected_hash = shared.tensor_state_hash(model)
    val_rows, val_metric, _ = shared.evaluate(model, val_loader, device)
    risk_rows, risk = shared.source_profile(val_rows)
    # This Dataset is first materialized only after the state is selected.
    inner_loader = DataLoader(CoordinateDataset(data, inner_idx, stats, cell), batch_size=32, shuffle=False, num_workers=0)
    inner_rows, inner_metric, _ = shared.evaluate(model, inner_loader, device)
    diagnostics = translation_diagnostic(model, val_loader, stats, device)
    row = {"cell": cell, "task": name, "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": seed,
           "source_val_mape_percent": val_metric["dataset_macro_mape_percent"], "inner_holdout_mape_percent": inner_metric["dataset_macro_mape_percent"],
           "inner_holdout_battery_count": inner_metric["battery_count"], "best_epoch": best_epoch, "epochs_ran": len(history),
           "parameter_count": parameters, "initial_core_hash": initial_hash, "wall_time_seconds": time.time() - started}
    shared.write_csv(run / "training_history.csv", history)
    shared.write_csv(run / "source_validation_per_battery.csv", val_rows)
    shared.write_csv(run / "inner_holdout_per_battery.csv", inner_rows)
    shared.write_csv(run / "source_domain_risk.csv", risk_rows)
    shared.write_json(run / "source_validation_metrics.json", val_metric)
    shared.write_json(run / "inner_holdout_metrics.json", inner_metric)
    shared.write_json(run / "source_risk_profile.json", risk)
    shared.write_json(run / "translation_diagnostic.json", diagnostics)
    manifest.update({"status": "COMPLETE", "selected_model_sha256": selected_hash, "best_epoch": best_epoch, "epochs_ran": len(history),
                     "inner_holdout_evaluated_after_selection": True, "summary_row": row, "finished_at": time.time()})
    shared.write_json(manifest_path, manifest)
    print(json.dumps({"stage": "N14_FIT_COMPLETE", **row}), flush=True)
    return row


def aggregate(out: Path) -> dict[str, Any]:
    rows = []
    for cell in CELLS:
        for task in TASKS:
            for seed in SEEDS:
                path = out / cell / task_name(task) / f"seed{seed}" / "run_manifest.json"
                if path.is_file():
                    manifest = json.loads(path.read_text())
                    if manifest["status"] == "COMPLETE":
                        rows.append(manifest["summary_row"])
    shared.write_csv(out / "summary_per_task_seed.csv", rows)
    by_fit = {(r["cell"], r["task"], r["seed"]): r for r in rows}
    for task in TASKS:
        for seed in SEEDS:
            matched = [by_fit[(cell, task_name(task), seed)] for cell in CELLS if (cell, task_name(task), seed) in by_fit]
            if len(set(r["initial_core_hash"] for r in matched)) > 1:
                raise RuntimeError("initial core matching failed")
    completion = {"status": "COMPLETE" if len(rows) == 36 else "PARTIAL", "expected_fits": 36,
                  "completed_fits": len(rows), "protocol": LOCK["protocol"], "outer_target_accessed": False, "checkpoints_retained": False}
    if len(rows) == 36:
        summaries, contrasts = [], []
        for cell in CELLS:
            current = [r for r in rows if r["cell"] == cell]
            summaries.append({"cell": cell, "inner_holdout_mape_percent": float(np.mean([r["inner_holdout_mape_percent"] for r in current])),
                              "source_validation_mape_percent": float(np.mean([r["source_val_mape_percent"] for r in current])), "parameter_count": current[0]["parameter_count"]})
            if cell == CELLS[0]:
                continue
            gains = [by_fit[(CELLS[0], r["task"], r["seed"])]["inner_holdout_mape_percent"] - r["inner_holdout_mape_percent"] for r in current]
            task_gains = {task_name(task): float(np.mean([by_fit[(CELLS[0], task_name(task), seed)]["inner_holdout_mape_percent"] - by_fit[(cell, task_name(task), seed)]["inner_holdout_mape_percent"] for seed in SEEDS])) for task in TASKS}
            seed_gains = {str(seed): float(np.mean([by_fit[(CELLS[0], task_name(task), seed)]["inner_holdout_mape_percent"] - by_fit[(cell, task_name(task), seed)]["inner_holdout_mape_percent"] for task in TASKS])) for seed in SEEDS}
            contrasts.append({"cell": cell, "mean_inner_gain_pp": float(np.mean(gains)), "positive_pairs": sum(g > 0 for g in gains),
                              "positive_task_means": sum(g > 0 for g in task_gains.values()), "positive_seed_means": sum(g > 0 for g in seed_gains.values()),
                              "task_mean_gain_pp": task_gains, "seed_mean_gain_pp": seed_gains,
                              "screening_pass": bool(np.mean(gains) >= 0.03 and sum(g > 0 for g in gains) >= 9 and sum(g > 0 for g in task_gains.values()) >= 3 and all(g > 0 for g in seed_gains.values()))})
        latest_mean = [by_fit[(CELLS[1], task_name(task), seed)]["inner_holdout_mape_percent"] - by_fit[(CELLS[2], task_name(task), seed)]["inner_holdout_mape_percent"] for task in TASKS for seed in SEEDS]
        decision = {"status": "PROMOTE_INPUT_COORDINATE_SCREEN" if any(r["screening_pass"] for r in contrasts) else "STOP_INPUT_COORDINATE_NO_STABLE_GAIN",
                    "contrasts": contrasts, "latest_minus_mean_gain_pp": float(np.mean(latest_mean)),
                    "latest_vs_mean_positive_pairs": sum(g > 0 for g in latest_mean), "novel_final_architecture_established": False}
        shared.write_csv(out / "summary_by_cell.csv", summaries)
        shared.write_json(out / "DECISION.json", decision)
        completion["decision"] = decision["status"]
    shared.write_json(out / "COMPLETION.json", completion)
    return completion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="*", default=list(CELLS), choices=CELLS)
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if args.smoke:
        cache_root = (ROOT / "cache").resolve()
        with tempfile.TemporaryDirectory(prefix="n14_smoke_", dir=cache_root) as temp:
            out = Path(temp).resolve()
            if not out.is_relative_to(cache_root):
                raise RuntimeError("temporary directory escaped the workspace cache")
            rows = [fit(TASKS[0], SEEDS[0], cell, device, out, epochs=2) for cell in CELLS]
            if len(set(r["initial_core_hash"] for r in rows)) != 1:
                raise RuntimeError("smoke initial hashes differ")
            print(json.dumps({"smoke": "PASS", "matching_initial_hashes": True, "outer_target_accessed": False, "temporary_outputs_deleted_on_exit": True}), flush=True)
    else:
        for cell in args.cells:
            for task in TASKS:
                for seed in args.seeds:
                    fit(task, seed, cell, device, OUT)
                    # Update progress after each completed fit for resume.
                    shared.write_json(OUT / "PROGRESS.json", {"completed_fits": len(list(OUT.rglob("inner_holdout_metrics.json"))), "last_cell": cell, "last_task": task_name(task), "last_seed": seed})
        print(json.dumps(aggregate(OUT)), flush=True)


if __name__ == "__main__":
    main()
