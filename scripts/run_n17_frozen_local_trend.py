"""Exact H0 recovery followed by a frozen, horizon-local mechanism probe."""
from __future__ import annotations

import argparse
import copy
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
import run_n14_source_holdout_coordinates as n14
import run_n13_trend_conditioned_correction as n13

shared, n1, n1a, n6 = n14.shared, n14.n1, n14.n1a, n14.n6
LOCK_PATH = ROOT / "configs" / "N17_FROZEN_LOCAL_TREND_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text())
LOCK_HASH = shared.sha256_file(LOCK_PATH)
SCRIPT_HASH = shared.sha256_file(Path(__file__))
PARENT_HASH = shared.sha256_file(ROOT / "scripts" / "run_n14_source_holdout_coordinates.py")
CORRECTION_IMPLEMENTATION_HASH = shared.sha256_file(Path(n13.__file__))
OUT = ROOT / "results" / "n17_frozen_local_trend"
BASE_CELL = "I0_ABSOLUTE_PREFIX"
CELLS = tuple(LOCK["cells"])


def baseline(task: dict[str, str], seed: int) -> tuple[dict[str, Any], Path]:
    path = n14.OUT / BASE_CELL / n14.task_name(task) / f"seed{seed}" / "run_manifest.json"
    record = json.loads(path.read_text())
    if record["status"] != "COMPLETE" or record["runner_sha256"] != PARENT_HASH or record["lock_sha256"] != n14.LOCK_HASH:
        raise RuntimeError("original H0 provenance differs")
    return record, path


def recover(task: dict[str, str], seed: int, device: torch.device) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    original, _ = baseline(task, seed)
    shared.set_seed(seed)
    data, train, val, inner, _ = n14.load_task(task)
    stats = n1.fit_stats(data, train)
    train_loader = DataLoader(n14.CoordinateDataset(data, train, stats, BASE_CELL), batch_size=32,
                              shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(n14.CoordinateDataset(data, val, stats, BASE_CELL), batch_size=32, shuffle=False, num_workers=0)
    model = n14.CoordinateModel(BASE_CELL, device)
    gates = {"initial_core": shared.tensor_state_hash(model.base) == original["initial_core_hash"],
             "train_ids": n14.id_hash(data, train) == original["train_id_sha256"],
             "selection_ids": n14.id_hash(data, val) == original["selection_id_sha256"],
             "inner_ids": n14.id_hash(data, inner) == original["inner_holdout_id_sha256"],
             "normalization": {k: v.tolist() for k, v in stats.items()} == original["normalization_statistics"]}
    if not all(gates.values()):
        raise RuntimeError(gates)
    opt = n14.LOCK["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt["learning_rate"], weight_decay=opt["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    qidx = torch.as_tensor(n6.QUERY_INDICES, device=device, dtype=torch.long)
    for epoch in range(1, original["best_epoch"] + 1):
        model.train()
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
        # Reproduce the original validation-iterator RNG exposure every epoch.
        shared.evaluate(model, val_loader, device)
    selected_hash = shared.tensor_state_hash(model)
    gates["exact_selected_tensor_hash"] = selected_hash == original["selected_model_sha256"]
    if not gates["exact_selected_tensor_hash"]:
        raise RuntimeError(f"Exact recovery failed; do not fit corrections: {selected_hash} != {original['selected_model_sha256']}")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    _, val_metric, _ = shared.evaluate(model, val_loader, device)
    gates["validation_metric"] = abs(val_metric["dataset_macro_mape_percent"] - original["summary_row"]["source_val_mape_percent"]) < 1e-6
    if not all(gates.values()):
        raise RuntimeError(gates)
    record = {"status": "PASS", "matching_gates": gates, "selected_model_sha256": selected_hash,
              "replayed_epochs": original["best_epoch"], "checkpoint_retained": False,
              "inner_evaluated_during_recovery": False, "outer_target_accessed": False}
    return model, {"data": data, "train": train, "val": val, "inner": inner, "stats": stats}, record


def slopes(soh: torch.Tensor) -> torch.Tensor:
    def fit(start: int, stop: int) -> torch.Tensor:
        y = soh[:, start:stop].float()
        x = torch.arange(stop - start, dtype=y.dtype, device=y.device)
        x = x - x.mean()
        return ((y - y.mean(dim=1, keepdim=True)) * x).sum(dim=1) / (x.square().sum() + 1e-8)
    recent, medium, previous = fit(80, 100), fit(50, 100), fit(60, 80)
    return torch.stack([recent * 1000, medium * 1000, (recent - previous) * 1000], dim=-1)


def collect(model: nn.Module, pack: dict[str, Any], indices: np.ndarray, device: torch.device) -> list[dict[str, Any]]:
    loader = DataLoader(n14.CoordinateDataset(pack["data"], indices, pack["stats"], BASE_CELL),
                        batch_size=32, shuffle=False, num_workers=0)
    chunks = []
    model.eval()
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device)
            raw_q, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
            chunks.append({"base_q": shared.final_queries(raw_q, batch["anchor_soh"]).detach(),
                           "slope": slopes(batch["soh_prefix"]).detach(), "target": batch["target"],
                           "mask": batch["target_mask"], "battery_id": batch["battery_id"], "dataset": batch["dataset"]})
    return chunks


def raw_correction(field: nn.Module, slope: torch.Tensor, positions: torch.Tensor, cell: str) -> torch.Tensor:
    tau = ((positions.float() - 99) / 200).clamp(0, 1).unsqueeze(0).expand(slope.shape[0], -1)
    if cell == CELLS[0]:
        first = torch.stack([tau.pow(3), tau.pow(4), tau.pow(5)], dim=-1)
    else:
        first = slope.unsqueeze(1).expand(-1, tau.shape[1], -1)
    features = torch.cat([first, torch.stack([tau, tau.square()], dim=-1)], dim=-1)
    return field(features)


def local_weight(positions: torch.Tensor) -> torch.Tensor:
    return (1 - (positions.float() - 99) / 200).clamp(0, 1)


def evaluate(field: nn.Module, chunks: list[dict[str, Any]], positions: torch.Tensor, cell: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    field.eval()
    rows, local_risks, near_deltas = [], [], []
    long_max = 0.0
    with torch.no_grad():
        dense_positions = torch.arange(5000, device=positions.device, dtype=torch.float32)
        weight = local_weight(dense_positions).unsqueeze(0)
        for chunk in chunks:
            base = n1a.interpolate_queries(chunk["base_q"].float(), positions.float(), 5000)
            raw = raw_correction(field, chunk["slope"], positions, cell).float()
            # Apply the compact support after interpolation: no leaked tail.
            delta = n1a.interpolate_queries(raw, positions.float(), 5000) * weight
            prediction = base + delta
            long_max = max(long_max, float((prediction[:, 299:] - base[:, 299:]).abs().max().cpu()))
            near_deltas.append(float(delta[:, 100:299].abs().mean().cpu()) * 20)
            pred = prediction.cpu().numpy()
            target, mask = chunk["target"].cpu().numpy(), chunk["mask"].cpu().numpy()
            rows.extend(n1.metric_rows(pred, target, mask, chunk["battery_id"], chunk["dataset"]))
            near = mask.astype(bool).copy()
            near[:, :100], near[:, 300:] = False, False
            local_risks.extend(n1.metric_rows(pred, target, near, chunk["battery_id"], chunk["dataset"]))
    domains = sorted({row["dataset"] for row in rows})
    macro = lambda values: float(np.mean([np.mean([r["mape_percent"] for r in values if r["dataset"] == d]) for d in domains]))
    metric = {"dataset_macro_mape_percent": macro(rows), "battery_count": len(rows),
              "near200_dataset_macro_mape_percent": macro(local_risks),
              "tau50_mape_percent": float(np.nanmean([r["tau50_mape_percent"] for r in rows])),
              "tau100_mape_percent": float(np.nanmean([r["tau100_mape_percent"] for r in rows])),
              "tau200_mape_percent": float(np.nanmean([r["tau200_mape_percent"] for r in rows]))}
    diagnostics = {"long_horizon_max_difference_encoded": long_max,
                   "near_correction_abs_mean_soh_pp": float(np.mean(near_deltas)), "h_ge_200_identical_to_H0": long_max == 0}
    if long_max != 0:
        raise RuntimeError("correction leaked beyond its locked support")
    return rows, metric, diagnostics


def fit_fields(task: dict[str, str], seed: int, device: torch.device, out: Path, epochs: int = 40) -> list[dict[str, Any]]:
    name = n14.task_name(task)
    records = []
    for cell in CELLS:
        path = out / cell / name / f"seed{seed}" / "run_manifest.json"
        if path.is_file():
            existing = json.loads(path.read_text())
            if existing["status"] == "COMPLETE":
                if existing["runner_sha256"] != SCRIPT_HASH or existing["lock_sha256"] != LOCK_HASH:
                    raise RuntimeError("stale complete probe result")
                records.append(existing["summary_row"])
    if len(records) == len(CELLS):
        return records
    started = time.time()
    model, pack, recovery = recover(task, seed, device)
    original, base_path = baseline(task, seed)
    shared.write_json(out / "recovery" / name / f"seed{seed}" / "recovery.json", recovery)
    source_train = collect(model, pack, pack["train"], device)
    source_val = collect(model, pack, pack["val"], device)
    positions = model.query_positions.detach()
    cached = {key: torch.cat([chunk[key] for chunk in source_train], dim=0) for key in ("base_q", "slope", "target", "mask")}
    qidx = torch.as_tensor(n6.QUERY_INDICES, device=device, dtype=torch.long)
    selected, outputs = {}, {}
    for cell in CELLS:
        shared.set_seed(seed + 17000)
        field = n13.TrendCorrection().to(device)
        if sum(p.numel() for p in field.parameters()) != 225:
            raise RuntimeError("correction capacity differs")
        initial_field_hash = shared.tensor_state_hash(field)
        initial = raw_correction(field, cached["slope"], positions, cell)
        if bool(initial.abs().max() != 0):
            raise RuntimeError("not exactly zero-start")
        opt = LOCK["stage2_optimizer"]
        optimizer = torch.optim.AdamW(field.parameters(), lr=opt["learning_rate"], weight_decay=opt["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        loader = DataLoader(torch.arange(len(cached["base_q"])), batch_size=32, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(seed + 17000))
        _, initial_metric, _ = evaluate(field, source_val, positions, cell)
        best, best_epoch, best_state, stale = initial_metric["dataset_macro_mape_percent"], 0, copy.deepcopy(field.state_dict()), 0
        history = [{"epoch": 0, "train_loss": None, **initial_metric}]
        for epoch in range(1, epochs + 1):
            field.train()
            losses = []
            for index in loader:
                index = index.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    correction = raw_correction(field, cached["slope"][index], positions, cell)
                    query = cached["base_q"][index] + correction * local_weight(positions)
                    target_q, mask_q = n1a.query_targets(cached["target"][index], cached["mask"][index], qidx)
                    loss = n6.masked_loss(query, target_q, mask_q)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(field.parameters(), opt["gradient_clip_norm"])
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach().cpu()))
            _, metric, _ = evaluate(field, source_val, positions, cell)
            value = metric["dataset_macro_mape_percent"]
            if not np.isfinite(value):
                raise RuntimeError("nonfinite selection metric")
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **metric})
            if value < best:
                best, best_epoch, best_state, stale = value, epoch, copy.deepcopy(field.state_dict()), 0
            else:
                stale += 1
            if stale >= opt["patience"]:
                break
        field.load_state_dict(best_state, strict=True)
        selected[cell] = field
        outputs[cell] = {"history": history, "best_epoch": best_epoch, "initial_field_hash": initial_field_hash}
    if outputs[CELLS[0]]["initial_field_hash"] != outputs[CELLS[1]]["initial_field_hash"]:
        raise RuntimeError("paired correction initial states differ")
    if shared.tensor_state_hash(model) != recovery["selected_model_sha256"]:
        raise RuntimeError("frozen H0 weights changed")
    # Neither held-out-domain forward pass nor labels are touched until both selections end.
    inner_chunks = collect(model, pack, pack["inner"], device)
    records = []
    for cell in CELLS:
        run = out / cell / name / f"seed{seed}"
        field, info = selected[cell], outputs[cell]
        val_rows, val_metric, val_diag = evaluate(field, source_val, positions, cell)
        inner_rows, inner_metric, inner_diag = evaluate(field, inner_chunks, positions, cell)
        row = {"cell": cell, "task": name, "seed": seed, "source_val_mape_percent": val_metric["dataset_macro_mape_percent"],
               "inner_holdout_mape_percent": inner_metric["dataset_macro_mape_percent"],
               "inner_near200_mape_percent": inner_metric["near200_dataset_macro_mape_percent"],
               "baseline_inner_holdout_mape_percent": original["summary_row"]["inner_holdout_mape_percent"],
               "gain_pp": original["summary_row"]["inner_holdout_mape_percent"] - inner_metric["dataset_macro_mape_percent"],
               "best_epoch": info["best_epoch"], "epochs_ran": len(info["history"]) - 1, "wall_time_seconds": time.time() - started}
        shared.write_csv(run / "training_history.csv", info["history"])
        shared.write_csv(run / "source_validation_per_battery.csv", val_rows)
        shared.write_csv(run / "inner_holdout_per_battery.csv", inner_rows)
        shared.write_json(run / "source_validation_metrics.json", val_metric)
        shared.write_json(run / "inner_holdout_metrics.json", inner_metric)
        shared.write_json(run / "locality_diagnostics.json", {"source_validation": val_diag, "inner_holdout": inner_diag})
        manifest = {"status": "COMPLETE", "protocol": LOCK["protocol"], "cell": cell, "task": task, "seed": seed,
                    "runner_sha256": SCRIPT_HASH, "lock_sha256": LOCK_HASH, "parent_runner_sha256": PARENT_HASH,
                    "correction_implementation_sha256": CORRECTION_IMPLEMENTATION_HASH,
                    "baseline_manifest": str(base_path.relative_to(ROOT)).replace("\\", "/"), "recovery": recovery,
                    "initial_field_sha256": info["initial_field_hash"], "selected_field_sha256": shared.tensor_state_hash(field),
                    "base_parameters": 807652, "trainable_parameters": 225, "total_parameters": 807877,
                    "best_epoch": info["best_epoch"], "epochs_ran": len(info["history"]) - 1, "checkpoint_retained": False,
                    "outer_target_accessed": False, "inner_holdout_used_for_training": False,
                    "inner_holdout_used_for_epoch_selection": False, "inner_evaluated_after_both_selections": True,
                    "frozen_core_unchanged": True, "zero_start_max_difference": 0.0, "summary_row": row}
        shared.write_json(run / "run_manifest.json", manifest)
        print(json.dumps({"stage": "N17_FIT_COMPLETE", **row}), flush=True)
        records.append(row)
    return records


def aggregate(rows: list[dict[str, Any]]) -> None:
    shared.write_csv(OUT / "summary_per_task_seed.csv", rows)
    keys = [(n14.task_name(task), seed) for task in LOCK["development_tasks"] for seed in LOCK["seeds"]]
    lookup = {(r["cell"], r["task"], r["seed"]): r for r in rows}
    comparisons = []
    for control in ("H0_REUSED", CELLS[0]):
        gains = [(task, seed, (lookup[(CELLS[1], task, seed)]["baseline_inner_holdout_mape_percent"] if control == "H0_REUSED"
                              else lookup[(control, task, seed)]["inner_holdout_mape_percent"])
                 - lookup[(CELLS[1], task, seed)]["inner_holdout_mape_percent"]) for task, seed in keys]
        task_gains = {task: float(np.mean([g for t, _, g in gains if t == task])) for task, _ in keys}
        seed_gains = {str(seed): float(np.mean([g for _, s, g in gains if s == seed])) for _, seed in keys}
        mean = float(np.mean([g for _, _, g in gains]))
        gate = LOCK["promotion_gate"]
        passed = mean >= gate["mean_gain_pp_min"] and sum(v > 0 for v in task_gains.values()) >= 3 and all(v > 0 for v in seed_gains.values()) and sum(g > 0 for _, _, g in gains) >= 9 and min(task_gains.values()) >= -.15
        comparisons.append({"control": control, "mean_gain_pp": mean, "positive_pairs": sum(g > 0 for _, _, g in gains),
                            "task_mean_gain_pp": task_gains, "seed_mean_gain_pp": seed_gains, "passes": passed})
    means = {cell: float(np.mean([r["inner_holdout_mape_percent"] for r in rows if r["cell"] == cell])) for cell in CELLS}
    means["H0_REUSED"] = float(np.mean([r["baseline_inner_holdout_mape_percent"] for r in rows if r["cell"] == CELLS[0]]))
    decision = {"status": "PROMOTE_LOCAL_TREND_DIAGNOSTIC" if all(c["passes"] for c in comparisons) else "STOP_LOCAL_TREND_NO_STABLE_GAIN",
                "mean_inner_mape_percent": means, "comparisons": comparisons, "novel_final_architecture_established": False}
    shared.write_json(OUT / "DECISION.json", decision)
    shared.write_json(OUT / "COMPLETION.json", {"status": "COMPLETE", "correction_fits": len(rows), "base_replays": 12,
                                                "outer_target_accessed": False, "checkpoint_retained": False, "decision": decision["status"]})
    print(json.dumps(decision), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        cache = (ROOT / "cache").resolve()
        with tempfile.TemporaryDirectory(prefix="n17_smoke_", dir=cache) as temp:
            out = Path(temp).resolve()
            if not out.is_relative_to(cache):
                raise RuntimeError("temporary outputs escaped cache")
            fit_fields(LOCK["development_tasks"][0], LOCK["seeds"][0], device, out, epochs=2)
            print(json.dumps({"smoke": "PASS", "outputs_deleted_on_exit": True}), flush=True)
    else:
        for task in LOCK["development_tasks"]:
            for seed in LOCK["seeds"]:
                baseline(task, seed)
        rows = [row for task in LOCK["development_tasks"] for seed in LOCK["seeds"]
                for row in fit_fields(task, seed, device, OUT)]
        aggregate(rows)


if __name__ == "__main__":
    main()
