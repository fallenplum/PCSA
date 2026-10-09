"""Outer LODO evaluation for the baseline-preserving T2R correction field.

The H0 direct result is reused from the completed N13 outer protocol.  New
cells keep the exact H0 path and add the same zero-start correction capacity:
one control feeds a zero history summary, while the candidate feeds the
observed masked history summary.  Source validation selects the in-memory
state; the target fold is evaluated exactly once afterwards.  Checkpoints and
dense predictions are never written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n13_outer_lodo as outer
import run_t2r_baseline_preserving_correction as t2r

LOCK_PATH = ROOT / "configs" / "N22_OUTER_T2R_CORRECTION_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "n22_outer_t2r_correction"
SMOKE_OUT = ROOT / "results" / "n22_outer_t2r_smoke"
FOLDS = tuple(LOCK["folds"])
SEEDS = tuple(int(x) for x in LOCK["seeds"])
NEW_CELLS = ("C1_HORIZON_ONLY_CONTROL", "C2_HISTORY_HORIZON_FIELD")
ALL_CELLS = ("C0_H0_REUSED", *NEW_CELLS)
CONTEXT = int(LOCK["context_cycles"])
HORIZON = int(LOCK["horizon"])
QUERY_COUNT = int(LOCK["query_count"])
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)
BASE_ROOT = ROOT / "results" / "n13_outer_lodo"
PROTOCOL = LOCK["protocol"]
SCRIPT_PATH = Path(__file__)
SCRIPT_SHA256 = hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()
PARENT_SHA256 = hashlib.sha256((ROOT / "scripts" / "run_n13_outer_lodo.py").read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        fields = ["status"]
        rows = [{"status": "EMPTY"}]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_state_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class N22Model(nn.Module):
    """Exact H0 plus the shared T2R field; use_history defines the control."""

    def __init__(self, cell: str, device: torch.device) -> None:
        super().__init__()
        if cell not in NEW_CELLS:
            raise ValueError(cell)
        self.cell = cell
        self.use_history = cell == "C2_HISTORY_HORIZON_FIELD"
        self.base = outer.n7.build_base(device)
        self.correction = t2r.CorrectionField(
            self.base,
            use_state=False,
            hidden_dim=int(outer.n6.DIRECT_CONFIG["hidden_dim"]),
            dropout=float(outer.n6.DIRECT_CONFIG["dropout"]),
        ).to(device)
        self.alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.query_positions = self.base.query_positions

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, anchor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base_output = self.base(curves, physical, cycle_mask)
        history = base_output.history if self.use_history else torch.zeros_like(base_output.history)
        delta = self.correction(history, anchor, cycle_mask)
        return base_output.trajectory_queries + self.alpha * delta, delta


def metric_from_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not rows:
        raise RuntimeError("empty evaluation")
    by_domain: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    domain_means = [float(np.mean(values)) for values in by_domain.values()]
    def safe_nanmean(values: list[float]) -> float | None:
        array = np.asarray(values, dtype=float)
        return None if not np.isfinite(array).any() else float(np.nanmean(array))

    return [{"domain": name, "battery_count": len(by_domain[name]), "risk_mape_percent": float(np.mean(by_domain[name]))} for name in sorted(by_domain)], {
        "battery_count": len(rows),
        "dataset_count": len(domain_means),
        "dataset_macro_mape_percent": float(np.mean(domain_means)),
        "battery_macro_mape_percent": float(np.mean([float(row["mape_percent"]) for row in rows])),
        "mae": float(np.mean([float(row["mae"]) for row in rows])),
        "rmse": float(np.mean([float(row["rmse"]) for row in rows])),
        "tau50_mape_percent": safe_nanmean([float(row["tau50_mape_percent"]) for row in rows]),
        "tau100_mape_percent": safe_nanmean([float(row["tau100_mape_percent"]) for row in rows]),
        "tau200_mape_percent": safe_nanmean([float(row["tau200_mape_percent"]) for row in rows]),
    }


def evaluate(model: N22Model, loader: DataLoader, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    corrections: list[np.ndarray] = []
    with torch.no_grad():
        for raw in loader:
            batch = outer.n1a.batch_to_device(raw, device)
            raw_queries, delta = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
            queries = raw_queries + batch["anchor_soh"].to(raw_queries.dtype).unsqueeze(-1)
            full = outer.n1a.interpolate_queries(queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(outer.n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            corrections.append(delta.float().cpu().numpy())
    domains, metric = metric_from_rows(rows)
    correction_array = np.concatenate(corrections, axis=0)
    diagnostics = {
        "cell": model.cell,
        "use_history": model.use_history,
        "alpha": float(model.alpha.detach().cpu()),
        "correction_abs_mean_encoded": float(np.mean(np.abs(correction_array))),
        "correction_abs_max_encoded": float(np.max(np.abs(correction_array))),
        "correction_mean_abs_by_query_encoded": np.mean(np.abs(correction_array), axis=0).astype(float).tolist(),
    }
    return rows, metric, {"domains": domains, **diagnostics}


def source_risk(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_domain: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk_rows = [{"domain": name, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for name, values in sorted(by_domain.items())]
    values = np.asarray([row["risk_mape_percent"] for row in risk_rows], dtype=float)
    return risk_rows, {"source_domain_risk_std_percent": float(values.std()), "source_domain_risk_max_percent": float(values.max()), "source_domain_risk_min_percent": float(values.min()), "worst_domain": risk_rows[int(np.argmax(values))]["domain"]}


def h0_manifest(fold: str, seed: int) -> dict[str, Any]:
    path = BASE_ROOT / "H0_DIRECT" / fold / f"seed{seed}" / "run_manifest.json"
    record = read_json(path)
    if record["status"] != "COMPLETE" or record["protocol"] != "N13_OUTER_LODO_V1" or record["outer_test_accessed"] is not True or record["parameter_count_base"] != 807652:
        raise RuntimeError(f"invalid N13 H0 control: {path}")
    return record


def train_fit(fold: str, seed: int, cell: str, device: torch.device, out_root: Path, epochs_override: int | None = None, access_test: bool = True) -> dict[str, Any]:
    run = out_root / cell / fold / f"seed{seed}"
    existing_manifest_path = run / "run_manifest.json"
    if not (out_root == SMOKE_OUT) and existing_manifest_path.is_file():
        existing_manifest = read_json(existing_manifest_path)
        if existing_manifest.get("status") == "COMPLETE":
            if existing_manifest.get("protocol") != PROTOCOL or existing_manifest.get("lock_sha256") != sha256_file(LOCK_PATH) or existing_manifest.get("cell") != cell or existing_manifest.get("fold") != fold or int(existing_manifest.get("seed")) != seed:
                raise RuntimeError(f"completed artifact hash mismatch: {run}")
            validation_metric = read_json(run / "source_validation_metrics.json")
            test_metric = read_json(run / "test_metrics.json") if (run / "test_metrics.json").is_file() else None
            return {"cell": cell, "fold": fold, "seed": seed, "status": "COMPLETE", "validation_dataset_macro_mape_percent": validation_metric["dataset_macro_mape_percent"], "validation_battery_macro_mape_percent": validation_metric["battery_macro_mape_percent"], "test_dataset_macro_mape_percent": None if test_metric is None else test_metric["dataset_macro_mape_percent"], "test_battery_macro_mape_percent": None if test_metric is None else test_metric["battery_macro_mape_percent"], "test_battery_count": 0 if test_metric is None else test_metric["battery_count"], "best_epoch": existing_manifest["best_epoch"], "epochs_ran": existing_manifest["epochs_ran"], "initial_core_hash": existing_manifest["initial_core_hash"], "zero_start_max_abs_diff": existing_manifest["zero_start_max_abs_diff"], "parameter_count_total": existing_manifest["parameter_count_total"], "selected_alpha": existing_manifest.get("selected_alpha"), "outer_test_accessed": existing_manifest["outer_test_accessed"], "run_root": str(run.relative_to(ROOT)).replace("\\", "/"), "reused_complete": True}
        # A stale RUNNING directory is safe to replace because no checkpoint is retained.
        import shutil
        shutil.rmtree(run)
    set_seed(seed)
    data, train_idx, val_idx, test_idx, split_path = outer.load_outer_fold(fold)
    stats = outer.n1.fit_stats(data, train_idx)
    train_ds = outer.n13.CoordinateDataset(data, train_idx, stats, train_idx.copy())
    val_ds = outer.n13.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    train_loader = DataLoader(train_ds, batch_size=int(LOCK["optimizer"]["batch_size"]), shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=int(LOCK["optimizer"]["batch_size"]), shuffle=False, num_workers=0)
    reference = h0_manifest(fold, seed)
    set_seed(seed)
    model = N22Model(cell, device).to(device)
    base_hash = tensor_state_hash(model.base)
    if base_hash != reference["initial_core_hash"]:
        raise RuntimeError(f"base initialization mismatch {fold}/{seed}: {base_hash} != {reference['initial_core_hash']}")
    first = outer.n1a.batch_to_device(next(iter(val_loader)), device)
    model.eval()
    with torch.no_grad():
        reference_output = model.base(first["curves"], first["physical"], first["cycle_mask"]).trajectory_queries
        candidate_output, initial_delta = model(first["curves"], first["physical"], first["cycle_mask"], first["anchor_soh"])
    zero_start_diff = float(torch.max(torch.abs(candidate_output - reference_output)).item())
    if zero_start_diff != 0.0 or float(model.alpha.detach().cpu()) != 0.0:
        raise RuntimeError(f"zero-start failure {cell}/{fold}/{seed}: {zero_start_diff}")
    parameter_count = int(sum(p.numel() for p in model.parameters()))
    if parameter_count != int(LOCK["architecture"]["total_parameter_count"]):
        raise RuntimeError(f"parameter mismatch {parameter_count}")
    run.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING", "protocol": PROTOCOL, "cell": cell, "fold": fold, "seed": seed,
        "backbone": "exact H0 N1-C0 GlobalConv + four-layer Transformer + masked mean + direct head",
        "input_variant": LOCK["input_variant"], "use_history": model.use_history,
        "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)), "target_test_count": int(len(test_idx)),
        "outer_test_accessed": False, "target_domain_labels_used_during_training": False,
        "split_sha256": sha256_file(split_path), "corpus_sha256": sha256_file(ROOT / "cache" / "fold_corpora" / f"{fold}.npz"),
        "lock_sha256": sha256_file(LOCK_PATH), "runner_sha256": SCRIPT_SHA256, "parent_runner_sha256": PARENT_SHA256,
        "initial_core_hash": base_hash, "zero_start_max_abs_diff": zero_start_diff,
        "initial_delta_abs_mean": float(initial_delta.abs().mean().cpu()), "alpha_initial": float(model.alpha.detach().cpu()),
        "parameter_count_base": int(sum(p.numel() for p in model.base.parameters())), "parameter_count_correction": int(sum(p.numel() for p in model.correction.parameters())), "parameter_count_total": parameter_count,
        "checkpoint_artifact_retained": False, "dense_predictions_retained": False, "hyperparameters": LOCK["optimizer"], "started_at": time.time(),
    }
    write_json(run / "run_manifest.json", manifest)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(LOCK["optimizer"]["learning_rate"]), weight_decay=float(LOCK["optimizer"]["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(QUERY_INDICES).long().to(device)
    best_metric = math.inf; best_epoch = -1; stale = 0; best_state: dict[str, torch.Tensor] | None = None; history: list[dict[str, Any]] = []; order_hashes: list[dict[str, Any]] = []
    run_epochs = int(epochs_override if epochs_override is not None else LOCK["optimizer"]["epochs"])
    patience = min(int(LOCK["optimizer"]["patience"]), run_epochs)
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train(); losses: list[float] = []; order: list[int] = []
        for raw in train_loader:
            batch = outer.n1a.batch_to_device(raw, device); order.extend(int(x) for x in batch["source_index"].detach().cpu().tolist()); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                raw_queries, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
                target_q, mask_q = outer.n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                predicted_q = raw_queries + batch["anchor_soh"].to(raw_queries.dtype).unsqueeze(-1)
                loss = outer.n6.masked_loss(predicted_q, target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), float(LOCK["optimizer"]["gradient_clip_norm"])); scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach().cpu()))
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(order)})
        _, val_metric, _ = evaluate(model, val_loader, device); current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "alpha": float(model.alpha.detach().cpu()), **val_metric})
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps({"stage": "N22", "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "best_epoch": best_epoch, "val_mape": current}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric, best_epoch, stale = current, epoch, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError(f"no selected state {cell}/{fold}/{seed}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, val_diag = evaluate(model, val_loader, device); val_risk_rows, val_risk = source_risk(val_rows)
    write_csv(run / "training_history.csv", history); write_json(run / "training_order_hashes.json", {"epochs": order_hashes, "loader_seed": seed}); write_csv(run / "source_validation_per_battery.csv", val_rows); write_csv(run / "source_domain_risk.csv", val_risk_rows); write_json(run / "source_validation_metrics.json", val_metric); write_json(run / "source_risk_profile.json", val_risk)
    test_metric: dict[str, Any] | None = None; test_rows: list[dict[str, Any]] = []
    if access_test:
        test_ds = outer.n13.CoordinateDataset(data, test_idx, stats, test_idx.copy()); test_loader = DataLoader(test_ds, batch_size=int(LOCK["optimizer"]["batch_size"]), shuffle=False, num_workers=0)
        test_rows, test_metric, test_diag = evaluate(model, test_loader, device)
        for row in test_rows:
            row.update({"model": cell, "fold": fold, "seed": seed, "context_cycles": CONTEXT})
        write_csv(run / "test_per_battery.csv", test_rows); write_json(run / "test_metrics.json", test_metric); write_json(run / "decoder_diagnostics.json", {"validation": val_diag, "test": test_diag, "selected_alpha": float(model.alpha.detach().cpu())})
        manifest["outer_test_accessed"] = True
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "selected_alpha": float(model.alpha.detach().cpu()), "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(run / "run_manifest.json", manifest)
    result = {"cell": cell, "fold": fold, "seed": seed, "status": "COMPLETE", "validation_dataset_macro_mape_percent": val_metric["dataset_macro_mape_percent"], "validation_battery_macro_mape_percent": val_metric["battery_macro_mape_percent"], "test_dataset_macro_mape_percent": None if test_metric is None else test_metric["dataset_macro_mape_percent"], "test_battery_macro_mape_percent": None if test_metric is None else test_metric["battery_macro_mape_percent"], "test_battery_count": 0 if test_metric is None else test_metric["battery_count"], "best_epoch": best_epoch, "epochs_ran": len(history), "initial_core_hash": base_hash, "zero_start_max_abs_diff": zero_start_diff, "parameter_count_total": parameter_count, "selected_alpha": float(model.alpha.detach().cpu()), "outer_test_accessed": bool(manifest["outer_test_accessed"]), "run_root": str(run.relative_to(ROOT)).replace("\\", "/")}
    del model, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(json.dumps({"stage": "N22_FIT_COMPLETE", **result}, ensure_ascii=False), flush=True)
    return result


def load_h0_test_rows() -> list[dict[str, Any]]:
    rows = []
    for row in read_csv(BASE_ROOT / "test_per_battery_all.csv"):
        if row.get("model") == "H0_DIRECT":
            item = dict(row); item["seed"] = int(item["seed"]); item["mape_percent"] = float(item["mape_percent"]); rows.append(item)
    expected = len(FOLDS) * len(SEEDS)
    if len({(r["fold"], r["seed"]) for r in rows}) != expected:
        raise RuntimeError("N13 H0 test controls incomplete")
    return rows


def bootstrap_ci(values: np.ndarray, seed: int, repeats: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed); draws = rng.choice(np.asarray(values, dtype=float), size=(repeats, len(values)), replace=True).mean(axis=1); return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def aggregate(fit_rows: list[dict[str, Any]], out_root: Path) -> dict[str, Any]:
    h0_rows = load_h0_test_rows()
    candidate_test_rows: list[dict[str, Any]] = []
    for row in fit_rows:
        path = ROOT / str(row["run_root"]) / "test_per_battery.csv"
        candidate_test_rows.extend({**item, "mape_percent": float(item["mape_percent"]), "seed": int(item["seed"])} for item in read_csv(path))
    all_test = [{**r, "model": "C0_H0_REUSED"} for r in h0_rows] + candidate_test_rows
    write_csv(out_root / "test_per_battery_all.csv", all_test)
    by_battery: dict[tuple[str, str, str], list[float]] = {}
    for row in all_test:
        by_battery.setdefault((str(row["model"]), str(row["dataset"]), str(row["battery_id"])), []).append(float(row["mape_percent"]))
    battery_rows = [{"model": model, "dataset": dataset, "battery_id": battery, "seed_mean_mape_percent": float(np.mean(values)), "seed_count": len(values)} for (model, dataset, battery), values in sorted(by_battery.items())]
    write_csv(out_root / "test_per_battery_seed_averaged.csv", battery_rows)
    by_dataset: dict[tuple[str, str], list[float]] = {}
    for row in battery_rows:
        by_dataset.setdefault((row["model"], row["dataset"]), []).append(float(row["seed_mean_mape_percent"]))
    dataset_rows = [{"model": model, "dataset": dataset, "battery_count": len(values), "battery_mean_mape_percent": float(np.mean(values))} for (model, dataset), values in sorted(by_dataset.items())]
    write_csv(out_root / "test_per_dataset_seed_averaged.csv", dataset_rows)
    summaries = []
    for cell in ALL_CELLS:
        vals = np.asarray([float(row["battery_mean_mape_percent"]) for row in dataset_rows if row["model"] == cell], dtype=float); low, high = bootstrap_ci(vals, 20261022 + len(cell))
        summaries.append({"model": cell, "dataset_count": len(vals), "equal_dataset_macro_mape_percent": float(vals.mean()), "bootstrap95_low": low, "bootstrap95_high": high})
    write_csv(out_root / "summary_by_model.csv", summaries)
    fold_seed_rows = []
    for fold in FOLDS:
        for seed in SEEDS:
            for cell in ALL_CELLS:
                values = [float(r["mape_percent"]) for r in all_test if r.get("model") == cell and r.get("fold") == fold and int(r.get("seed")) == seed]
                fold_seed_rows.append({"model": cell, "fold": fold, "seed": seed, "battery_count": len(values), "test_battery_macro_mape_percent": float(np.mean(values))})
    write_csv(out_root / "summary_per_fold_seed.csv", fold_seed_rows)
    lookup = {(r["model"], r["fold"], int(r["seed"])): float(r["test_battery_macro_mape_percent"]) for r in fold_seed_rows}
    contrasts = []
    for candidate in NEW_CELLS:
        for control in ("C0_H0_REUSED", "C1_HORIZON_ONLY_CONTROL") if candidate == "C2_HISTORY_HORIZON_FIELD" else ("C0_H0_REUSED",):
            pairs = [{"fold": fold, "seed": seed, "gain_pp": lookup[(control, fold, seed)] - lookup[(candidate, fold, seed)]} for fold in FOLDS for seed in SEEDS]
            fold_means = {fold: float(np.mean([x["gain_pp"] for x in pairs if x["fold"] == fold])) for fold in FOLDS}; seed_means = {str(seed): float(np.mean([x["gain_pp"] for x in pairs if x["seed"] == seed])) for seed in SEEDS}; domain_gains = {fold: fold_means[fold] for fold in FOLDS}; ci_low, ci_high = bootstrap_ci(np.asarray(list(fold_means.values())), 20261023 + len(contrasts))
            gate = LOCK["promotion_gate"]; mean_gain = float(np.mean([x["gain_pp"] for x in pairs])); positive_domains = int(sum(x > 0 for x in fold_means.values())); positive_seeds = int(sum(x > 0 for x in seed_means.values())); positive_pairs = int(sum(x["gain_pp"] > 0 for x in pairs)); suffix = "vs_h0" if control == "C0_H0_REUSED" else "vs_capacity_control"
            contrasts.append({"candidate": candidate, "control": control, "mean_gain_pp": mean_gain, "bootstrap95_low_domain": ci_low, "bootstrap95_high_domain": ci_high, "positive_target_domains": positive_domains, "positive_seeds": positive_seeds, "positive_fit_pairs": positive_pairs, "target_domain_gain_pp": domain_gains, "seed_gain_pp": seed_means, "gate": suffix, "passes": bool(mean_gain >= gate["mean_gain_pp_min_vs_h0"] if control == "C0_H0_REUSED" else mean_gain >= gate["mean_gain_pp_min_vs_capacity_control"])})
    # Apply the remaining count gates after the compact row is built.
    for row in contrasts:
        if row["control"] == "C0_H0_REUSED":
            row["passes"] = bool(row["passes"] and row["positive_target_domains"] >= LOCK["promotion_gate"]["positive_target_domains_min_vs_h0"] and row["positive_seeds"] >= LOCK["promotion_gate"]["positive_seeds_min_vs_h0"] and row["positive_fit_pairs"] >= LOCK["promotion_gate"]["positive_fit_pairs_min_vs_h0"])
        else:
            row["passes"] = bool(row["passes"] and row["positive_target_domains"] >= LOCK["promotion_gate"]["positive_target_domains_min_vs_capacity_control"] and row["positive_seeds"] >= LOCK["promotion_gate"]["positive_seeds_min_vs_capacity_control"] and row["positive_fit_pairs"] >= LOCK["promotion_gate"]["positive_fit_pairs_min_vs_capacity_control"])
    c2_h0 = next(x for x in contrasts if x["candidate"] == "C2_HISTORY_HORIZON_FIELD" and x["control"] == "C0_H0_REUSED"); c2_c1 = next(x for x in contrasts if x["candidate"] == "C2_HISTORY_HORIZON_FIELD" and x["control"] == "C1_HORIZON_ONLY_CONTROL")
    decision_status = "PROMOTE_T2R_HISTORY_HORIZON_FIELD_OUTER" if c2_h0["passes"] and c2_c1["passes"] else "STOP_T2R_HISTORY_HORIZON_FIELD_OUTER_NO_STABLE_GAIN"
    decision = {"protocol": PROTOCOL, "status": decision_status, "means": {r["model"]: r["equal_dataset_macro_mape_percent"] for r in summaries}, "comparisons": contrasts, "outer_test_accessed": True, "checkpoint_artifacts_retained": False, "final_architecture_established": False}
    write_json(out_root / "N22_DECISION.json", decision); write_json(out_root / "N22_COMPLETION.json", {"status": "COMPLETE", "protocol": PROTOCOL, "expected_new_fits": len(NEW_CELLS) * len(FOLDS) * len(SEEDS), "completed_new_fits": len(fit_rows), "reused_h0_fits": len(FOLDS) * len(SEEDS), "outer_test_accessed": True, "checkpoint_artifacts_retained": False, "decision": decision_status})
    return decision


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--smoke", action="store_true"); parser.add_argument("--aggregate-only", action="store_true"); args = parser.parse_args()
    if args.aggregate_only:
        rows = []
        for cell in NEW_CELLS:
            for fold in FOLDS:
                for seed in SEEDS:
                    path = OUT / cell / fold / f"seed{seed}" / "run_manifest.json"
                    if path.is_file():
                        m = read_json(path); rows.append({"cell": cell, "fold": fold, "seed": seed, "run_root": str(path.parent.relative_to(ROOT)).replace("\\", "/"), "status": m["status"]})
        print(json.dumps(aggregate(rows, OUT), ensure_ascii=False, indent=2)); return 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    out_root = SMOKE_OUT if args.smoke else OUT
    if args.smoke and out_root.exists():
        import shutil; shutil.rmtree(out_root)
    if not args.smoke and OUT.exists() and (OUT / "N22_COMPLETION.json").exists():
        raise RuntimeError("formal N22 outputs already completed; refuse overwrite")
    folds = (FOLDS[0],) if args.smoke else FOLDS; seeds = (SEEDS[0],) if args.smoke else SEEDS; epochs = 2 if args.smoke else None; rows = []
    for cell in NEW_CELLS:
        for fold in folds:
            for seed in seeds:
                rows.append(train_fit(fold, seed, cell, device, out_root, epochs_override=epochs, access_test=not args.smoke))
    if args.smoke:
        write_json(out_root / "SMOKE_COMPLETION.json", {"status": "PASS", "rows": rows, "outer_test_accessed": False}); print(json.dumps({"smoke": "PASS", "temporary_outputs": str(out_root)})); return 0
    decision = aggregate(rows, out_root); print(json.dumps(decision, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
