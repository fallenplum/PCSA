"""N19: prefix-observable elapsed-time coordinate screen.

The completed N14 I0 controls are reused exactly.  All candidate cells have
807,652 parameters and the same H0 forward path; only an existing zero physical
input slot receives a source-standardized prefix duration coordinate.  The
absolute and battery-relative variants are compared with a within-battery
permutation control.  No outer target or inner labels enter fitting or selection.
"""
from __future__ import annotations

import argparse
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
import run_n14_source_holdout_coordinates as n14

shared, n1, n1a, n6 = n14.shared, n14.n1, n14.n1a, n14.n6
LOCK_PATH = ROOT / "configs" / "N19_ELAPSED_TIME_COORDINATE_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text())
LOCK_HASH = shared.sha256_file(LOCK_PATH)
SCRIPT_HASH = shared.sha256_file(Path(__file__))
PARENT_HASH = shared.sha256_file(ROOT / "scripts" / "run_n14_source_holdout_coordinates.py")
FEATURE_PATH = ROOT / "results" / "li_prefix_operating_features" / "prefix_operating_features.npz"
FEATURE_MANIFEST_PATH = ROOT / "results" / "li_prefix_operating_features" / "MANIFEST.json"
OUT = ROOT / "results" / "n19_elapsed_time_coordinates"
BASE_CELL = "I0_ABSOLUTE_PREFIX"
CELLS = tuple(LOCK["cells"])
STATS_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
FEATURES: dict[str, np.ndarray] = {}
FEATURE_INDEX: dict[str, int] = {}
FEATURE_SHA256 = ""


def baseline(task: dict[str, str], seed: int) -> tuple[dict[str, Any], Path]:
    path = n14.OUT / BASE_CELL / n14.task_name(task) / f"seed{seed}" / "run_manifest.json"
    record = json.loads(path.read_text())
    if record["status"] != "COMPLETE" or record["runner_sha256"] != PARENT_HASH or record["lock_sha256"] != n14.LOCK_HASH:
        raise RuntimeError(f"stale or incomplete H0 control: {path}")
    return record, path


def load_features() -> None:
    global FEATURES, FEATURE_INDEX, FEATURE_SHA256
    if not FEATURE_PATH.is_file() or not FEATURE_MANIFEST_PATH.is_file():
        raise FileNotFoundError("N19 prefix feature package is missing")
    manifest = json.loads(FEATURE_MANIFEST_PATH.read_text())
    FEATURE_SHA256 = str(manifest["feature_sha256"])
    if shared.sha256_file(FEATURE_PATH) != FEATURE_SHA256 or FEATURE_SHA256 != LOCK["feature_sha256"]:
        raise RuntimeError("prefix feature hash mismatch")
    with np.load(FEATURE_PATH, allow_pickle=False) as z:
        names = z["file_name"].astype(str)
        if len(names) != 576 or len(set(names)) != len(names):
            raise RuntimeError("unexpected prefix feature package")
        FEATURES = {key: z[key].copy() for key in z.files}
    duration = FEATURES["cycle_duration_seconds"]
    if duration.shape != (576, 100) or not np.all(np.isfinite(duration) & (duration > 0)):
        raise RuntimeError("invalid duration features")
    if not np.all(FEATURES["duration_valid"]):
        raise RuntimeError("missing prefix durations")
    FEATURE_INDEX = {name: idx for idx, name in enumerate(FEATURES["file_name"].astype(str))}


def feature_matrix(data: dict[str, np.ndarray]) -> np.ndarray:
    if not FEATURES:
        load_features()
    out = np.empty((len(data["file_name"]), 100), dtype=np.float32)
    for row_idx, name in enumerate(data["file_name"].astype(str)):
        if name not in FEATURE_INDEX:
            raise RuntimeError(f"prefix feature missing for {name}")
        feature_idx = FEATURE_INDEX[name]
        if str(FEATURES["canonical_dataset_id"][feature_idx]) != str(data["canonical_dataset_id"][row_idx]):
            raise RuntimeError(f"feature domain mismatch for {name}")
        out[row_idx] = FEATURES["cycle_duration_seconds"][feature_idx]
    return out


def stable_permutation(name: str, length: int = 100) -> np.ndarray:
    digest = hashlib.sha256(("N19-within-battery-permutation:" + name).encode()).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
    return np.random.default_rng(seed).permutation(length)


def fit_input_stats(data: dict[str, np.ndarray], train: np.ndarray, task: dict[str, str]) -> dict[str, Any]:
    key = (task["outer_fold"], task["inner_holdout"])
    if key not in STATS_CACHE:
        original = n1.fit_stats(data, train)
        duration = feature_matrix(data)
        log_duration = np.log1p(duration)
        relative = duration / np.median(duration, axis=1, keepdims=True)
        log_relative = np.log1p(relative)
        shuffled = np.stack([log_relative[i, stable_permutation(str(data["file_name"][i]))] for i in range(len(data["file_name"]))])
        STATS_CACHE[key] = {
            "original": original,
            "absolute_duration_mean": float(np.mean(log_duration[train])),
            "absolute_duration_std": max(float(np.std(log_duration[train])), 1e-6),
            "relative_duration_mean": float(np.mean(log_relative[train])),
            "relative_duration_std": max(float(np.std(log_relative[train])), 1e-6),
            "shuffled_relative_mean": float(np.mean(shuffled[train])),
            "shuffled_relative_std": max(float(np.std(shuffled[train])), 1e-6),
            "duration_min_seconds": float(np.min(duration[train])),
            "duration_max_seconds": float(np.max(duration[train])),
        }
    return STATS_CACHE[key]


class ElapsedTimeDataset(n14.CoordinateDataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, Any], cell: str):
        super().__init__(data, indices, stats["original"], BASE_CELL)
        self.elapsed_stats, self.elapsed_cell = stats, cell

    def __getitem__(self, item: int) -> dict[str, Any]:
        row = super().__getitem__(item)
        index = int(self.indices[item])
        name = str(self.data["file_name"][index])
        feature_idx = FEATURE_INDEX[name]
        duration = FEATURES["cycle_duration_seconds"][feature_idx].astype(np.float32)
        log_duration = np.log1p(duration)
        if self.elapsed_cell == "T1_ABSOLUTE_LOG_DURATION":
            mean, std = self.elapsed_stats["absolute_duration_mean"], self.elapsed_stats["absolute_duration_std"]
            value = (log_duration - mean) / std
        elif self.elapsed_cell in ("T2_RELATIVE_LOG_DURATION", "T3_SHUFFLED_RELATIVE_CONTROL"):
            relative = duration / float(np.median(duration))
            value = np.log1p(relative)
            if self.elapsed_cell == "T3_SHUFFLED_RELATIVE_CONTROL":
                value = value[stable_permutation(name)]
            mean, std = self.elapsed_stats["relative_duration_mean"], self.elapsed_stats["relative_duration_std"]
            value = (value - mean) / std
        else:
            raise ValueError(self.elapsed_cell)
        row["physical"][:, 1] = torch.from_numpy(value.astype(np.float32))
        return row


def source_semantics_audit() -> None:
    load_features()
    rows = []
    source_checks = []
    for task in LOCK["development_tasks"]:
        data, train, _, _, _ = n14.load_task(task)
        ids = [FEATURE_INDEX[str(name)] for name in data["file_name"][train]]
        duration = FEATURES["cycle_duration_seconds"][ids].astype(float)
        domains = data["canonical_dataset_id"][train].astype(str)
        temp = FEATURES["temperature_valid"][ids].astype(bool)
        monotonic = FEATURES["time_nondecreasing_fraction"][ids]
        source_checks.append({"duration_all_positive": bool(np.all(duration > 0)),
                              "duration_all_valid": bool(np.all(FEATURES["duration_valid"][ids])),
                              "time_all_nondecreasing": bool(np.min(monotonic) >= 1.0 - 1e-9)})
        for domain in sorted(set(domains)):
            selected = domains == domain
            x = duration[selected]
            rows.append({"task": n14.task_name(task), "dataset": domain, "battery_count": int(selected.sum()),
                         "duration_median_seconds": float(np.median(x)),
                         "duration_p10_seconds": float(np.quantile(x, .1)),
                         "duration_p90_seconds": float(np.quantile(x, .9)),
                         "temperature_valid_cycle_fraction": float(np.mean(temp[selected])),
                         "time_nondecreasing_min": float(np.min(monotonic[selected]))})
    shared.write_csv(OUT / "source_input_semantics.csv", rows)
    shared.write_json(OUT / "INPUT_SEMANTICS_AUDIT.json", {
        "status": "PASS_SOURCE_PREFIX_AVAILABLE", "scope": "task-specific source-train prefixes only; no inner/outer outcomes used",
        "feature_sha256": FEATURE_SHA256,
        "source_checks": source_checks,
        "temperature_universal": False,
        "temperature_is_not_used_in_cells": True,
        "absolute_duration_domain_scale_present": True,
        "relative_duration_is_battery_median_normalized": True,
        "novel_architecture_established": False})


def fit(task: dict[str, str], seed: int, cell: str, device: torch.device, out: Path, epochs: int = 40) -> dict[str, Any]:
    base, base_path = baseline(task, seed)
    name = n14.task_name(task)
    run = out / cell / name / f"seed{seed}"
    manifest_path = run / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text())
        if old["status"] == "COMPLETE":
            if old["lock_sha256"] != LOCK_HASH or old["runner_sha256"] != SCRIPT_HASH:
                raise RuntimeError("stale completed result")
            return old["summary_row"]
    shared.set_seed(seed)
    data, train, val, inner, corpus = n14.load_task(task)
    stats = fit_input_stats(data, train, task)
    train_loader = DataLoader(ElapsedTimeDataset(data, train, stats, cell), batch_size=32, shuffle=True,
                              num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(ElapsedTimeDataset(data, val, stats, cell), batch_size=32, shuffle=False, num_workers=0)
    model = n14.CoordinateModel(BASE_CELL, device)
    initial_hash = shared.tensor_state_hash(model.base)
    gates = {"initial_core": initial_hash == base["initial_core_hash"],
             "train_ids": n14.id_hash(data, train) == base["train_id_sha256"],
             "selection_ids": n14.id_hash(data, val) == base["selection_id_sha256"],
             "inner_ids": n14.id_hash(data, inner) == base["inner_holdout_id_sha256"],
             "original_normalization": {k: v.tolist() for k, v in stats["original"].items()} == base["normalization_statistics"],
             "parameters": sum(p.numel() for p in model.parameters()) == base["parameter_count"] == LOCK["parameters_all_cells"]}
    if not all(gates.values()):
        raise RuntimeError(gates)
    if str(corpus) not in n14.CORPUS_HASH_CACHE:
        n14.CORPUS_HASH_CACHE[str(corpus)] = shared.sha256_file(corpus)
    manifest = {"status": "RUNNING", "protocol": LOCK["protocol"], "cell": cell, "task": task, "seed": seed,
                "runner_sha256": SCRIPT_HASH, "parent_runner_sha256": PARENT_HASH, "lock_sha256": LOCK_HASH,
                "feature_sha256": FEATURE_SHA256,
                "corpus_sha256": n14.CORPUS_HASH_CACHE[str(corpus)], "initial_core_hash": initial_hash,
                "baseline_manifest": str(base_path.relative_to(ROOT)).replace("\\", "/"), "matching_gates": gates,
                "train_id_sha256": n14.id_hash(data, train), "selection_id_sha256": n14.id_hash(data, val),
                "inner_holdout_id_sha256": n14.id_hash(data, inner),
                "input_statistics": {k: ({kk: vv.tolist() for kk, vv in v.items()} if k == "original" else v) for k, v in stats.items()},
                "outer_target_accessed": False, "inner_holdout_used_for_training": False,
                "inner_holdout_used_for_epoch_selection": False, "source_train_count": len(train),
                "source_val_count": len(val), "inner_holdout_count": len(inner),
                "parameter_count": LOCK["parameters_all_cells"], "checkpoint_retained": False, "started_at": time.time()}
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
        _, metric, _ = shared.evaluate(model, val_loader, device)
        current = metric["dataset_macro_mape_percent"]
        if not np.isfinite(current):
            raise RuntimeError("nonfinite selection risk")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **metric})
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps({"stage": "N19", "cell": cell, "task": name, "seed": seed, "epoch": epoch,
                              "best_epoch": best_epoch, "source_val_mape": current}), flush=True)
        if stale >= opt["patience"]:
            break
    if best_state is None:
        raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, _ = shared.evaluate(model, val_loader, device)
    inner_loader = DataLoader(ElapsedTimeDataset(data, inner, stats, cell), batch_size=32, shuffle=False, num_workers=0)
    inner_rows, inner_metric, _ = shared.evaluate(model, inner_loader, device)
    risk_rows, risk = shared.source_profile(val_rows)
    row = {"cell": cell, "task": name, "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"],
           "seed": seed, "source_val_mape_percent": val_metric["dataset_macro_mape_percent"],
           "inner_holdout_mape_percent": inner_metric["dataset_macro_mape_percent"],
           "baseline_inner_holdout_mape_percent": base["summary_row"]["inner_holdout_mape_percent"],
           "gain_pp": base["summary_row"]["inner_holdout_mape_percent"] - inner_metric["dataset_macro_mape_percent"],
           "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count": LOCK["parameters_all_cells"],
           "initial_core_hash": initial_hash, "wall_time_seconds": time.time() - started}
    for file, values in (("training_history.csv", history), ("source_validation_per_battery.csv", val_rows),
                         ("inner_holdout_per_battery.csv", inner_rows), ("source_domain_risk.csv", risk_rows)):
        shared.write_csv(run / file, values)
    for file, values in (("source_validation_metrics.json", val_metric), ("inner_holdout_metrics.json", inner_metric),
                         ("source_risk_profile.json", risk)):
        shared.write_json(run / file, values)
    manifest.update({"status": "COMPLETE", "selected_model_sha256": shared.tensor_state_hash(model), "best_epoch": best_epoch,
                     "epochs_ran": len(history), "inner_holdout_evaluated_after_selection": True,
                     "summary_row": row, "finished_at": time.time()})
    shared.write_json(manifest_path, manifest)
    print(json.dumps({"stage": "N19_FIT_COMPLETE", **row}), flush=True)
    return row


def contrast(rows: list[dict[str, Any]], candidate: str, control: str) -> dict[str, Any]:
    lookup = {(row["cell"], row["task"], row["seed"]): row["inner_holdout_mape_percent"] for row in rows}
    gains = [{"task": n14.task_name(task), "seed": seed,
              "gain_pp": lookup[(control, n14.task_name(task), seed)] - lookup[(candidate, n14.task_name(task), seed)]}
             for task in LOCK["development_tasks"] for seed in LOCK["seeds"]]
    task_means = {n14.task_name(task): float(np.mean([r["gain_pp"] for r in gains if r["task"] == n14.task_name(task)]))
                  for task in LOCK["development_tasks"]}
    seed_means = {str(seed): float(np.mean([r["gain_pp"] for r in gains if r["seed"] == seed])) for seed in LOCK["seeds"]}
    gate = LOCK["promotion_gate"]
    mean = float(np.mean([r["gain_pp"] for r in gains]))
    passed = (mean >= gate["mean_gain_pp_min"] and sum(v > 0 for v in task_means.values()) >= gate["positive_tasks_min"]
              and sum(v > 0 for v in seed_means.values()) >= gate["positive_seeds_min"]
              and sum(r["gain_pp"] > 0 for r in gains) >= gate["positive_pairs_min"]
              and min(task_means.values()) >= gate["worst_task_gain_pp_min"])
    return {"candidate": candidate, "control": control, "passes": passed, "mean_gain_pp": mean,
            "positive_pairs": sum(r["gain_pp"] > 0 for r in gains), "task_mean_gain_pp": task_means, "seed_mean_gain_pp": seed_means}


def aggregate(rows: list[dict[str, Any]]) -> None:
    for task in LOCK["development_tasks"]:
        for seed in LOCK["seeds"]:
            b, _ = baseline(task, seed)
            rows.append({**b["summary_row"], "cell": "T0_H0_REUSED", "reused": True})
    shared.write_csv(OUT / "summary_per_task_seed.csv", rows)
    means = {cell: float(np.mean([r["inner_holdout_mape_percent"] for r in rows if r["cell"] == cell]))
             for cell in ("T0_H0_REUSED", *CELLS)}
    comparisons = [contrast(rows, candidate, control) for candidate, control in (
        (CELLS[0], "T0_H0_REUSED"), (CELLS[1], "T0_H0_REUSED"), (CELLS[2], "T0_H0_REUSED"),
        (CELLS[1], CELLS[0]), (CELLS[1], CELLS[2]))]
    promoted = comparisons[1]["passes"] and comparisons[4]["passes"]
    decision = {"status": "PROMOTE_ELAPSED_TIME_SCREEN" if promoted else "STOP_ELAPSED_TIME_COORDINATE_NO_STABLE_GAIN",
                "mean_inner_mape_percent": means, "comparisons": comparisons,
                "novel_final_architecture_established": False, "outer_target_accessed": False,
                "promotion_requires": "T2 passes the locked gate versus BOTH H0 and T3; T1 alone cannot promote"}
    shared.write_json(OUT / "DECISION.json", decision)
    shared.write_json(OUT / "COMPLETION.json", {"status": "COMPLETE", "expected_new_fits": 36, "completed_new_fits": len(rows) - 12,
                                                "baseline_fits_reused": 12, "checkpoint_retained": False,
                                                "decision": decision["status"], "outer_target_accessed": False})
    print(json.dumps(decision), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_features()
    if args.smoke:
        cache = (ROOT / "cache").resolve()
        with tempfile.TemporaryDirectory(prefix="n19_smoke_", dir=cache) as temp:
            output = Path(temp).resolve()
            if not output.is_relative_to(cache):
                raise RuntimeError("temporary directory escaped workspace cache")
            for cell in CELLS:
                fit(LOCK["development_tasks"][0], LOCK["seeds"][0], cell, device, output, epochs=2)
            print(json.dumps({"smoke": "PASS", "outputs_deleted_on_exit": True}), flush=True)
    else:
        for task in LOCK["development_tasks"]:
            for seed in LOCK["seeds"]:
                baseline(task, seed)
        source_semantics_audit()
        rows = [fit(task, seed, cell, device, OUT) for task in LOCK["development_tasks"]
                for seed in LOCK["seeds"] for cell in CELLS]
        aggregate(rows)


if __name__ == "__main__":
    main()
