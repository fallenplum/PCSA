"""Source-internal 2x2 capacity coordinate / size-metadata control.

The Q0 H0 controls are exactly reused from N14. Model parameters and optimizer
are unchanged; only the capacity input coordinate and specification access
change. No outer target or inner labels enter fitting or epoch selection.
"""
from __future__ import annotations

import argparse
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
LOCK_PATH = ROOT / "configs" / "N16_CAPACITY_COORDINATE_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text())
LOCK_HASH = shared.sha256_file(LOCK_PATH)
SCRIPT_HASH = shared.sha256_file(Path(__file__))
PARENT_HASH = shared.sha256_file(ROOT / "scripts" / "run_n14_source_holdout_coordinates.py")
OUT = ROOT / "results" / "n16_capacity_coordinates"
BASE_CELL = "I0_ABSOLUTE_PREFIX"
CELLS = tuple(LOCK["cells"])
STATS_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def baseline(task: dict[str, str], seed: int) -> tuple[dict[str, Any], Path]:
    path = n14.OUT / BASE_CELL / n14.task_name(task) / f"seed{seed}" / "run_manifest.json"
    record = json.loads(path.read_text())
    if record["status"] != "COMPLETE" or record["runner_sha256"] != PARENT_HASH or record["lock_sha256"] != n14.LOCK_HASH:
        raise RuntimeError(f"stale or incomplete Q0 control: {path}")
    return record, path


def fit_input_stats(data: dict[str, np.ndarray], train: np.ndarray, task: dict[str, str]) -> dict[str, Any]:
    key = (task["outer_fold"], task["inner_holdout"])
    if key not in STATS_CACHE:
        original = n1.fit_stats(data, train)
        cap = data["nominal_capacity"][train].astype(np.float64)
        if np.any(~np.isfinite(cap)) or np.any(cap <= 0):
            raise RuntimeError("invalid source nominal capacity")
        q = data["cycle_curve_data"][train, :, 2, :].astype(np.float32) / cap[:, None, None]
        log_cap = np.log(cap)
        STATS_CACHE[key] = {"original": original, "relative_q_mean": float(q.mean()),
                            "relative_q_std": max(float(q.std()), 1e-6), "log_capacity_mean": float(log_cap.mean()),
                            "log_capacity_std": max(float(log_cap.std()), 1e-6)}
    return STATS_CACHE[key]


class CapacityDataset(n14.CoordinateDataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, Any], cell: str):
        super().__init__(data, indices, stats["original"], BASE_CELL)
        self.capacity_stats, self.capacity_cell = stats, cell

    def __getitem__(self, item: int) -> dict[str, Any]:
        row = super().__getitem__(item)
        index = int(self.indices[item])
        nominal = float(self.data["nominal_capacity"][index])
        if not np.isfinite(nominal) or nominal <= 0:
            raise RuntimeError("nominal capacity is unavailable at inference")
        stats = self.capacity_stats
        if self.capacity_cell in ("Q1_NOMINAL_NORMALIZED", "Q3_NORMALIZED_WITH_NOMINAL"):
            relative = self.data["cycle_curve_data"][index, :, 2, :].astype(np.float32) / nominal
            row["curves"][:, 2, :] = torch.from_numpy(((relative - stats["relative_q_mean"]) / stats["relative_q_std"]).astype(np.float32))
        if self.capacity_cell in ("Q2_RAW_WITH_NOMINAL", "Q3_NORMALIZED_WITH_NOMINAL"):
            row["physical"][:, 1] = (math.log(nominal) - stats["log_capacity_mean"]) / stats["log_capacity_std"]
        return row


def source_semantics_audit() -> None:
    rows = []
    for task in LOCK["development_tasks"]:
        data, train, _, _, _ = n14.load_task(task)
        domains = data["canonical_dataset_id"][train].astype(str)
        capacity = data["nominal_capacity"][train].astype(float)
        qpeak = data["cycle_curve_data"][train, :, 2, :].astype(float).max(axis=-1)
        real_soh = .2 * data["soh_input"][train] + .8
        for domain in sorted(set(domains)):
            selected = domains == domain
            rows.append({"task": n14.task_name(task), "dataset": domain, "source_train_batteries": int(selected.sum()),
                         "nominal_capacity_median_Ah": float(np.median(capacity[selected])),
                         "capacity_peak_median_Ah": float(np.median(qpeak[selected])),
                         "capacity_peak_over_nominal_median": float(np.median(qpeak[selected] / capacity[selected, None])),
                         "observable_soh_median": float(np.median(real_soh[selected]))})
    shared.write_csv(OUT / "source_input_semantics.csv", rows)
    shared.write_json(OUT / "INPUT_SEMANTICS_AUDIT.json", {
        "status": "PASS_SOURCE_AVAILABLE", "scope": "source-train prefix only; no inner/outer outcomes used",
        "source_nominal_capacity_positive": True, "current_already_c_rate": True, "capacity_coordinate": "Ah",
        "current_do_not_divide_again": True, "coordinate_is_not_claimed_measured_SOC": True,
        "Q_over_nominal_not_equal_to_SOH_in_all_domains": True,
        "reason": "Partial windows and acquisition protocols differ; RWTH/ISU observable capacity peaks do not equal full-cycle SOH.",
        "prior_art": LOCK["primary_reference"], "novel_architecture_established": False})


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
    train_loader = DataLoader(CapacityDataset(data, train, stats, cell), batch_size=32, shuffle=True,
                              num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(CapacityDataset(data, val, stats, cell), batch_size=32, shuffle=False, num_workers=0)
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
            print(json.dumps({"stage": "N16", "cell": cell, "task": name, "seed": seed, "epoch": epoch,
                              "best_epoch": best_epoch, "source_val_mape": current}), flush=True)
        if stale >= opt["patience"]:
            break
    if best_state is None:
        raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, _ = shared.evaluate(model, val_loader, device)
    inner_loader = DataLoader(CapacityDataset(data, inner, stats, cell), batch_size=32, shuffle=False, num_workers=0)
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
    print(json.dumps({"stage": "N16_FIT_COMPLETE", **row}), flush=True)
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
            rows.append({**b["summary_row"], "cell": "Q0_RAW_REUSED", "reused": True})
    shared.write_csv(OUT / "summary_per_task_seed.csv", rows)
    means = {cell: float(np.mean([r["inner_holdout_mape_percent"] for r in rows if r["cell"] == cell]))
             for cell in ("Q0_RAW_REUSED", *CELLS)}
    comparisons = [contrast(rows, candidate, control) for candidate, control in (
        (CELLS[0], "Q0_RAW_REUSED"), (CELLS[1], "Q0_RAW_REUSED"), (CELLS[2], "Q0_RAW_REUSED"),
        (CELLS[2], CELLS[1]), (CELLS[2], CELLS[0]))]
    promoted = comparisons[0]["passes"] or (comparisons[2]["passes"] and comparisons[3]["passes"])
    decision = {"status": "PROMOTE_CAPACITY_COORDINATE_SCREEN" if promoted else "STOP_CAPACITY_COORDINATE_NO_STABLE_GAIN",
                "mean_inner_mape_percent": means, "comparisons": comparisons,
                "novel_final_architecture_established": False, "outer_target_accessed": False}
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
    if args.smoke:
        cache = (ROOT / "cache").resolve()
        with tempfile.TemporaryDirectory(prefix="n16_smoke_", dir=cache) as temp:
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
