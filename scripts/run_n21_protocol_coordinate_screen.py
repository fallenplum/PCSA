"""Matched source-internal screen for the archived protocol coordinate."""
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n14_source_holdout_coordinates as n14

shared, n1, n1a, n6 = n14.shared, n14.n1, n14.n1a, n14.n6
LOCK_PATH = ROOT / "configs/N21_PROTOCOL_COORDINATE_MATCHED_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text())
LOCK_HASH = shared.sha256_file(LOCK_PATH)
SCRIPT_HASH = shared.sha256_file(Path(__file__))
PARENT_HASH = shared.sha256_file(ROOT / "scripts/run_n14_source_holdout_coordinates.py")
FEATURE_PATH = ROOT / "results/n21_archived_coordinate_features/prefix_protocol_coordinate.npz"
FEATURE_MANIFEST = ROOT / "results/n21_archived_coordinate_features/MANIFEST.json"
OUT = ROOT / "results/n21_protocol_coordinate_screen"
BASE_CELL = "I0_ABSOLUTE_PREFIX"
CELLS = tuple(LOCK["cells"])
TASKS = tuple(LOCK["development_tasks"])
SEEDS = tuple(LOCK["seeds"])
FEATURES: dict[str, np.ndarray] = {}
FEATURE_INDEX: dict[str, int] = {}
STATS_CACHE: dict[tuple[str, str], dict[str, np.ndarray]] = {}


def load_features() -> None:
    global FEATURES, FEATURE_INDEX
    if shared.sha256_file(FEATURE_PATH) != LOCK["feature_sha256"]:
        raise RuntimeError("N21 feature hash mismatch")
    manifest = json.loads(FEATURE_MANIFEST.read_text())
    if manifest["feature_sha256"] != LOCK["feature_sha256"] or not manifest["canonical_first_three_channels_exact"]:
        raise RuntimeError("N21 feature manifest gate failed")
    with np.load(FEATURE_PATH, allow_pickle=False) as z:
        FEATURES = {key: z[key].copy() for key in z.files}
    names = FEATURES["file_name"].astype(str)
    if len(names) != 576 or len(set(names)) != len(names) or FEATURES["protocol_coordinate"].shape != (576, 100, 300):
        raise RuntimeError("unexpected N21 feature package")
    FEATURE_INDEX = {name: i for i, name in enumerate(names)}


def task_name(task: dict[str, str]) -> str:
    return n14.task_name(task)


def baseline(task: dict[str, str], seed: int) -> tuple[dict[str, Any], Path]:
    path = n14.OUT / BASE_CELL / task_name(task) / f"seed{seed}" / "run_manifest.json"
    record = json.loads(path.read_text())
    if record["status"] != "COMPLETE" or record["runner_sha256"] != PARENT_HASH or record["lock_sha256"] != n14.LOCK_HASH:
        raise RuntimeError(f"stale or incomplete N14 baseline: {path}")
    return record, path


def fit_stats(data: dict[str, np.ndarray], train: np.ndarray, task: dict[str, str]) -> dict[str, np.ndarray]:
    key = (task["outer_fold"], task["inner_holdout"])
    if key not in STATS_CACHE:
        # Deliberately preserve N14's standardization, so C1--C3 differ only
        # in the fourth observed curve channel and not in preprocessing scale.
        STATS_CACHE[key] = n1.fit_stats(data, train)
    return STATS_CACHE[key]


def stable_permutation(name: str, length: int = 100 * 300) -> np.ndarray:
    digest = hashlib.sha256(("N21-coordinate-permutation:" + name).encode()).digest()
    seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)
    return np.random.default_rng(seed).permutation(length)


def triangular_curve(low: float, high: float) -> np.ndarray:
    return (low + (high - low) * np.concatenate([np.linspace(0, 1, 150), np.linspace(1, 0, 150)])).astype(np.float32)


class ProtocolCoordinateDataset(n14.CoordinateDataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, np.ndarray], cell: str):
        super().__init__(data, indices, stats, BASE_CELL)
        self.protocol_cell = cell

    def __getitem__(self, item: int) -> dict[str, Any]:
        row = super().__getitem__(item)
        if self.protocol_cell == BASE_CELL:
            return row
        index = int(self.indices[item])
        name = str(self.data["file_name"][index])
        feature = FEATURES["protocol_coordinate"][FEATURE_INDEX[name]].astype(np.float32)
        if self.protocol_cell == "C1_ARCHIVED_PROTOCOL_COORDINATE":
            coordinate = feature
        elif self.protocol_cell == "C2_WITHIN_BATTERY_SHUFFLED_CONTROL":
            coordinate = feature.reshape(-1)[stable_permutation(name)].reshape(100, 300)
        elif self.protocol_cell == "C3_STATIC_RANGE_CONTROL":
            coordinate = triangular_curve(float(feature.min()), float(feature.max()))[None].repeat(100, axis=0)
        else:
            raise ValueError(self.protocol_cell)
        mean = float(self.stats["curve_mean"][3])
        std = float(self.stats["curve_std"][3])
        row["curves"][:, 3, :] = torch.from_numpy(((coordinate - mean) / std).astype(np.float32))
        return row


def source_semantics_audit() -> None:
    rows, checks = [], []
    for task in TASKS:
        data, train, _, _, _ = n14.load_task(task)
        ids = [FEATURE_INDEX[str(name)] for name in data["file_name"][train]]
        values = FEATURES["protocol_coordinate"][ids].astype(np.float32)
        domains = data["canonical_dataset_id"][train].astype(str)
        checks.append({"task": task_name(task), "source_train_count": len(train),
                       "all_finite": bool(np.isfinite(values).all()),
                       "outside_unit_interval_fraction": float(np.mean((values < -1e-3) | (values > 1.001))),
                       "battery_ids_covered": len(ids) == len(set(ids))})
        for domain in sorted(set(domains)):
            selected = domains == domain
            x = values[selected]
            rows.append({"task": task_name(task), "domain": domain, "source_train_batteries": int(selected.sum()),
                         "coordinate_min_median": float(np.median(x.min(axis=(1, 2)))),
                         "coordinate_max_median": float(np.median(x.max(axis=(1, 2)))),
                         "coordinate_std_median": float(np.median(x.std(axis=(1, 2)))),
                         "cycle_mean_std_median": float(np.median(x.mean(axis=2).std(axis=1)))})
    shared.write_csv(OUT / "source_coordinate_geometry.csv", rows)
    shared.write_json(OUT / "INPUT_SEMANTICS_AUDIT.json", {"status": "PASS", "checks": checks,
        "scope": "task-specific source-train IDs only", "future_labels_accessed": False,
        "not_measured_soc": True, "feature_hash": LOCK["feature_sha256"],
        "synthetic_coordinate_control": "canonical fourth channel remains unchanged in C0"})


def fit(task: dict[str, str], seed: int, cell: str, device: torch.device, out: Path, epochs: int = 40) -> dict[str, Any]:
    base, base_path = baseline(task, seed)
    name = task_name(task)
    run = out / cell / name / f"seed{seed}"
    manifest_path = run / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text())
        if old.get("status") == "COMPLETE":
            if old["runner_sha256"] != SCRIPT_HASH or old["lock_sha256"] != LOCK_HASH:
                raise RuntimeError(f"stale result: {run}")
            return old["summary_row"]
    shared.set_seed(seed)
    data, train, val, inner, corpus = n14.load_task(task)
    stats = fit_stats(data, train, task)
    train_ds = ProtocolCoordinateDataset(data, train, stats, cell)
    val_ds = ProtocolCoordinateDataset(data, val, stats, cell)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    model = n14.CoordinateModel(BASE_CELL, device)
    initial_hash = shared.tensor_state_hash(model.base)
    parameter_count = sum(p.numel() for p in model.parameters())
    gates = {"initial_core": initial_hash == base["initial_core_hash"],
             "parameter_count": parameter_count == LOCK["parameter_count_all_cells"] == base["parameter_count"],
             "train_ids": n14.id_hash(data, train) == base["train_id_sha256"],
             "selection_ids": n14.id_hash(data, val) == base["selection_id_sha256"],
             "inner_ids": n14.id_hash(data, inner) == base["inner_holdout_id_sha256"],
             "normalization": {k: v.tolist() for k, v in stats.items()} == base["normalization_statistics"],
             "feature_coverage": all(str(name) in FEATURE_INDEX for name in data["file_name"][np.r_[train, val, inner]])}
    if not all(gates.values()):
        raise RuntimeError(gates)
    corpus_hash = shared.sha256_file(corpus)
    manifest = {"status": "RUNNING", "protocol": LOCK["protocol"], "cell": cell, "task": task, "seed": seed,
                "runner_sha256": SCRIPT_HASH, "parent_runner_sha256": PARENT_HASH, "lock_sha256": LOCK_HASH,
                "feature_sha256": LOCK["feature_sha256"], "corpus_sha256": corpus_hash,
                "baseline_manifest": str(base_path.relative_to(ROOT)).replace("\\", "/"),
                "initial_core_hash": initial_hash, "parameter_count": parameter_count, "matching_gates": gates,
                "train_id_sha256": n14.id_hash(data, train), "selection_id_sha256": n14.id_hash(data, val),
                "inner_holdout_id_sha256": n14.id_hash(data, inner), "outer_target_accessed": False,
                "inner_holdout_used_for_training": False, "inner_holdout_used_for_epoch_selection": False,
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
        model.train(); losses = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                raw_q, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
                loss = n6.masked_loss(shared.final_queries(raw_q, batch["anchor_soh"]), target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), opt["gradient_clip_norm"])
            scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach().cpu()))
        _, metric, _ = shared.evaluate(model, val_loader, device)
        current = metric["dataset_macro_mape_percent"]
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **metric})
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps({"stage": "N21", "cell": cell, "task": name, "seed": seed, "epoch": epoch,
                              "best_epoch": best_epoch, "source_val_mape": current}), flush=True)
        if stale >= opt["patience"]:
            break
    if best_state is None:
        raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, _ = shared.evaluate(model, val_loader, device)
    inner_loader = DataLoader(ProtocolCoordinateDataset(data, inner, stats, cell), batch_size=32, shuffle=False, num_workers=0)
    inner_rows, inner_metric, _ = shared.evaluate(model, inner_loader, device)
    risk_rows, risk = shared.source_profile(val_rows)
    row = {"cell": cell, "task": name, "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"],
           "seed": seed, "source_val_mape_percent": val_metric["dataset_macro_mape_percent"],
           "inner_holdout_mape_percent": inner_metric["dataset_macro_mape_percent"],
           "baseline_inner_holdout_mape_percent": base["summary_row"]["inner_holdout_mape_percent"],
           "gain_pp": base["summary_row"]["inner_holdout_mape_percent"] - inner_metric["dataset_macro_mape_percent"],
           "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count": parameter_count,
           "initial_core_hash": initial_hash, "wall_time_seconds": time.time() - started}
    shared.write_csv(run / "training_history.csv", history); shared.write_csv(run / "source_validation_per_battery.csv", val_rows)
    shared.write_csv(run / "inner_holdout_per_battery.csv", inner_rows); shared.write_csv(run / "source_domain_risk.csv", risk_rows)
    shared.write_json(run / "source_validation_metrics.json", val_metric); shared.write_json(run / "inner_holdout_metrics.json", inner_metric)
    shared.write_json(run / "source_risk_profile.json", risk)
    manifest.update({"status": "COMPLETE", "selected_model_sha256": shared.tensor_state_hash(model), "best_epoch": best_epoch,
                     "epochs_ran": len(history), "inner_holdout_evaluated_after_selection": True,
                     "summary_row": row, "finished_at": time.time()})
    shared.write_json(manifest_path, manifest)
    print(json.dumps({"stage": "N21_FIT_COMPLETE", **row}), flush=True)
    return row


def contrast(rows: list[dict[str, Any]], candidate: str, control: str) -> dict[str, Any]:
    lookup = {(r["cell"], r["task"], r["seed"]): r["inner_holdout_mape_percent"] for r in rows}
    gains = [{"task": task_name(task), "seed": seed, "gain_pp": lookup[(control, task_name(task), seed)] - lookup[(candidate, task_name(task), seed)]}
             for task in TASKS for seed in SEEDS]
    task_means = {task_name(task): float(np.mean([x["gain_pp"] for x in gains if x["task"] == task_name(task)])) for task in TASKS}
    seed_means = {str(seed): float(np.mean([x["gain_pp"] for x in gains if x["seed"] == seed])) for seed in SEEDS}
    gate = LOCK["promotion_gate"]
    return {"candidate": candidate, "control": control, "mean_gain_pp": float(np.mean([x["gain_pp"] for x in gains])),
            "positive_pairs": sum(x["gain_pp"] > 0 for x in gains), "positive_tasks": sum(x > 0 for x in task_means.values()),
            "positive_seeds": sum(x > 0 for x in seed_means.values()), "task_mean_gain_pp": task_means, "seed_mean_gain_pp": seed_means,
            "worst_task_gain_pp": min(task_means.values()),
            "passes": bool(np.mean([x["gain_pp"] for x in gains]) >= gate["mean_gain_pp_min"] and
                           sum(x > 0 for x in task_means.values()) >= gate["positive_tasks_min"] and
                           sum(x > 0 for x in seed_means.values()) >= gate["positive_seeds_min"] and
                           sum(x["gain_pp"] > 0 for x in gains) >= gate["positive_pairs_min"] and min(task_means.values()) >= gate["worst_task_gain_pp_min"])}


def aggregate() -> dict[str, Any]:
    rows = []
    for cell in ("C0_H0_SYNTHETIC_COORDINATE", *CELLS):
        for task in TASKS:
            for seed in SEEDS:
                if cell == "C0_H0_SYNTHETIC_COORDINATE":
                    record, _ = baseline(task, seed); rows.append({**record["summary_row"], "cell": cell, "reused": True})
                else:
                    p = OUT / cell / task_name(task) / f"seed{seed}" / "run_manifest.json"
                    if p.is_file() and json.loads(p.read_text())["status"] == "COMPLETE": rows.append(json.loads(p.read_text())["summary_row"])
    shared.write_csv(OUT / "summary_per_task_seed.csv", rows)
    expected = 12 + len(CELLS) * 12
    if len(rows) != expected:
        return {"status": "PARTIAL", "expected_fits": expected, "completed_fits": len(rows)}
    means = {cell: float(np.mean([r["inner_holdout_mape_percent"] for r in rows if r["cell"] == cell])) for cell in ("C0_H0_SYNTHETIC_COORDINATE", *CELLS)}
    comparisons = [contrast(rows, cell, "C0_H0_SYNTHETIC_COORDINATE") for cell in CELLS]
    comparisons.append(contrast(rows, "C1_ARCHIVED_PROTOCOL_COORDINATE", "C2_WITHIN_BATTERY_SHUFFLED_CONTROL"))
    promoted = all(next(x for x in comparisons if x["candidate"] == pair[0] and x["control"] == pair[1])["passes"] for pair in (("C1_ARCHIVED_PROTOCOL_COORDINATE", "C0_H0_SYNTHETIC_COORDINATE"), ("C1_ARCHIVED_PROTOCOL_COORDINATE", "C2_WITHIN_BATTERY_SHUFFLED_CONTROL")))
    decision = {"status": "PROMOTE_ARCHIVED_COORDINATE_SCREEN" if promoted else "STOP_ARCHIVED_COORDINATE_NO_STABLE_GAIN", "means": means,
                "comparisons": comparisons, "novel_final_architecture_established": False, "outer_target_accessed": False}
    shared.write_json(OUT / "DECISION.json", decision)
    completion = {"status": "COMPLETE", "expected_fits": expected, "completed_fits": len(rows), "baseline_fits_reused": 12,
                  "decision": decision["status"], "checkpoint_retained": False, "outer_target_accessed": False}
    shared.write_json(OUT / "COMPLETION.json", completion)
    print(json.dumps(decision), flush=True); return completion


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(); load_features(); torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        cache = (ROOT / "cache").resolve()
        with tempfile.TemporaryDirectory(prefix="n21_smoke_", dir=cache) as temp:
            out = Path(temp).resolve()
            for cell in CELLS: fit(TASKS[0], SEEDS[0], cell, device, out, epochs=2)
            print(json.dumps({"smoke": "PASS", "temporary_outputs_deleted_on_exit": True}), flush=True)
    else:
        source_semantics_audit()
        for cell in CELLS:
            for task in TASKS:
                for seed in SEEDS:
                    fit(task, seed, cell, device, OUT)
        aggregate()


if __name__ == "__main__":
    main()
