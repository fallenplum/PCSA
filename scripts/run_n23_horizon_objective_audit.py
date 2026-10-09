"""N23 loss-only audit for the exact H0 direct anchored baseline.

W0 is reused from the completed T1 true-anchor multi-seed development fits.
W1 changes only the query weighting in the source-train loss.  No checkpoint
or dense prediction artifact is retained and the outer test split is never
materialized.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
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
import run_t1_target_coordinate_matched as t1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
from paper_bdtf.core import sha256, write_json

LOCK_PATH = ROOT / "configs" / "N23_HORIZON_OBJECTIVE_AUDIT_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "n23_horizon_objective_audit"
SMOKE_OUT = ROOT / "results" / "n23_horizon_objective_audit_smoke"
FOLDS = tuple(LOCK["folds"])
SEEDS = tuple(int(x) for x in LOCK["seeds"])
QUERY_INDICES = n6.QUERY_INDICES.astype(np.int64)
CONTEXT, HORIZON, QUERY_COUNT = 100, 5000, 128
W1_CELL = "W1_LINEAR_HORIZON_WEIGHT"
W0_CELL = "W0_H0_REUSED"
PRIOR_ROOTS = {
    2024: ROOT / "results" / "t1_target_coordinate_matched" / "A1_true_anchor",
    42: ROOT / "results" / "t1_multiseed_within_domain" / "A1_true_anchor",
    3407: ROOT / "results" / "t1_multiseed_within_domain" / "A1_true_anchor",
}


def write_json_safe(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY"}]
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def tensor_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def horizon_weights(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    positions = torch.from_numpy(QUERY_INDICES.astype(np.float32)).to(device=device, dtype=dtype)
    raw = 1.0 + (positions - float(CONTEXT)) / float(HORIZON - 1 - CONTEXT)
    return raw / raw.mean()


def weighted_masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    effective = mask.to(prediction.dtype) * weights.view(1, -1).to(prediction.dtype)
    return ((prediction - target).square() * effective).sum() / effective.sum().clamp_min(1.0)


def source_metric(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for raw in loader:
            batch = move(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            prediction = output.trajectory_queries + batch["anchor_soh"].to(output.trajectory_queries.dtype).unsqueeze(-1)
            prediction = n1a.interpolate_queries(prediction.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1a.n1.metric_rows(
                prediction.float().cpu().numpy(),
                batch["target"].cpu().numpy(),
                batch["target_mask"].cpu().numpy(),
                batch["battery_id"],
                batch["dataset"],
            ))
    if not rows:
        raise RuntimeError("empty source validation")
    domains = sorted({str(row["dataset"]) for row in rows})
    domain_means = [float(np.mean([row["mape_percent"] for row in rows if str(row["dataset"]) == name])) for name in domains]
    metric = {
        "battery_count": len(rows),
        "dataset_count": len(domains),
        "dataset_macro_mape_percent": float(np.mean(domain_means)),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "rmse": float(np.mean([row["rmse"] for row in rows])),
        "tau50_mape_percent": float(np.nanmean([row["tau50_mape_percent"] for row in rows])),
        "tau100_mape_percent": float(np.nanmean([row["tau100_mape_percent"] for row in rows])),
        "tau200_mape_percent": float(np.nanmean([row["tau200_mape_percent"] for row in rows])),
    }
    return rows, metric


def profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk = [{"domain": name, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for name, values in sorted(grouped.items())]
    values = np.asarray([row["risk_mape_percent"] for row in risk], dtype=float)
    return risk, {
        "source_domain_risk_std_percent": float(values.std()),
        "source_domain_risk_max_percent": float(values.max()),
        "source_domain_risk_min_percent": float(values.min()),
        "worst_domain": risk[int(np.argmax(values))]["domain"],
    }


def reuse_w0(fold: str, seed: int) -> dict[str, Any]:
    root = PRIOR_ROOTS[seed] / fold / f"seed{seed}"
    manifest_path = root / "run_manifest.json"
    metrics_path = root / "validation_metrics.json"
    risk_path = root / "risk_profile.json"
    if not all(path.is_file() for path in (manifest_path, metrics_path, risk_path)):
        raise FileNotFoundError(root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    risk = json.loads(risk_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or manifest.get("outer_test_accessed") is not False or int(manifest.get("parameter_count", 0)) != 807652:
        raise RuntimeError(f"invalid W0 reuse artifact: {manifest_path}")
    return {"cell": W0_CELL, "fold": fold, "seed": seed, "status": "REUSED_COMPLETE", **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "initial_model_state_hash": manifest["initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(root.relative_to(ROOT)).replace("\\", "/"), "reused_from": str(root.relative_to(ROOT)).replace("\\", "/")}


def train_w1(fold: str, seed: int, device: torch.device, out_root: Path, epochs_override: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, split_path = t1.load_fold(fold)
    stats = n1a.n1.fit_stats(data, train_idx)
    train_ds = t1.CoordinateDataset(data, train_idx, stats, train_idx.copy())
    val_ds = t1.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    set_seed(seed)
    model = n7.build_base(device)
    initial_hash = tensor_hash(model)
    query_indices = torch.from_numpy(QUERY_INDICES).long().to(device)
    weights = horizon_weights(device)
    run = out_root / W1_CELL / fold / f"seed{seed}"
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True, exist_ok=True)
    corpus_path = ROOT / "cache" / "fold_corpora" / f"{fold}.npz"
    manifest = {
        "status": "RUNNING", "protocol": LOCK["protocol"], "cell": W1_CELL, "fold": fold, "seed": seed,
        "backbone": LOCK["backbone"], "input_variant": LOCK["input_variant"], "anchor": LOCK["anchor"],
        "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)), "outer_test_accessed": False,
        "target_labels_used": False, "split_sha256": sha256_file(split_path), "corpus_sha256": sha256_file(corpus_path),
        "lock_sha256": sha256_file(LOCK_PATH), "runner_sha256": sha256_file(Path(__file__)), "initial_model_state_hash": initial_hash,
        "parameter_count": int(sum(p.numel() for p in model.parameters())), "checkpoint_artifact_retained": False,
        "dense_predictions_retained": False, "query_indices": QUERY_INDICES.tolist(), "normalized_query_weights": weights.cpu().tolist(),
        "hyperparameters": {"batch_size": n6.BATCH_SIZE, "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": n6.EPOCHS if epochs_override is None else epochs_override, "patience": n6.PATIENCE, "gradient_clip_norm": n6.GRAD_CLIP},
        "started_at": time.time(),
    }
    write_json_safe(run / "run_manifest.json", manifest)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_metric, best_epoch, stale = math.inf, -1, 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    order_hashes: list[dict[str, Any]] = []
    started = time.time()
    run_epochs = n6.EPOCHS if epochs_override is None else int(epochs_override)
    for epoch in range(1, run_epochs + 1):
        model.train(); losses: list[float] = []; order: list[int] = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            order.extend(int(value) for value in batch["source_index"].detach().cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                predicted_q = output.trajectory_queries + batch["anchor_soh"].to(output.trajectory_queries.dtype).unsqueeze(-1)
                loss = weighted_masked_mse(predicted_q, target_q, mask_q, weights)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP); scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach().cpu()))
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(order)})
        val_rows, val_metric = source_metric(model, val_loader, device)
        current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"cell": W1_CELL, "fold": fold, "seed": seed, "epoch": epoch, "train_loss": float(np.mean(losses)), **val_metric})
        print(json.dumps({"stage": "N23", "cell": W1_CELL, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric, best_epoch, stale = current, epoch, 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= n6.PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"no selected state for {fold}/{seed}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric = source_metric(model, val_loader, device)
    risk_rows, risk_metrics = profile(val_rows)
    write_csv(run / "training_history.csv", history)
    write_json_safe(run / "training_order_hashes.json", {"epochs": order_hashes, "loader_seed": seed})
    write_csv(run / "validation_per_battery.csv", val_rows)
    write_csv(run / "source_domain_risk.csv", risk_rows)
    write_json_safe(run / "validation_metrics.json", val_metric)
    write_json_safe(run / "risk_profile.json", risk_metrics)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_hash(model), "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json_safe(run / "run_manifest.json", manifest)
    return {"cell": W1_CELL, "fold": fold, "seed": seed, "status": "COMPLETE", **val_metric, **risk_metrics, "best_epoch": best_epoch, "epochs_ran": len(history), "initial_model_state_hash": initial_hash, "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run.relative_to(ROOT)).replace("\\", "/")}


def aggregate(rows: list[dict[str, Any]], out_root: Path) -> dict[str, Any]:
    write_csv(out_root / "summary_per_fold_seed.csv", rows)
    summaries: list[dict[str, Any]] = []
    for cell in (W0_CELL, W1_CELL):
        values = [row for row in rows if row["cell"] == cell]
        summaries.append({"cell": cell, "fit_count": len(values), "seed_count": len({int(row["seed"]) for row in values}), "fold_count": len({str(row["fold"]) for row in values}), "mean_dataset_macro_mape_percent": float(np.mean([float(row["dataset_macro_mape_percent"]) for row in values])), "mean_tau50_mape_percent": float(np.nanmean([float(row["tau50_mape_percent"]) for row in values])), "mean_tau100_mape_percent": float(np.nanmean([float(row["tau100_mape_percent"]) for row in values])), "mean_tau200_mape_percent": float(np.nanmean([float(row["tau200_mape_percent"]) for row in values])), "mean_source_domain_risk_std_percent": float(np.mean([float(row["source_domain_risk_std_percent"]) for row in values])), "outer_test_accessed": any(bool(row["outer_test_accessed"]) for row in values)})
    write_csv(out_root / "summary_by_cell.csv", summaries)
    w0 = {(str(row["fold"]), int(row["seed"])): row for row in rows if row["cell"] == W0_CELL}
    w1 = {(str(row["fold"]), int(row["seed"])): row for row in rows if row["cell"] == W1_CELL}
    pairs = []
    for fold in FOLDS:
        for seed in SEEDS:
            left, right = w0[(fold, seed)], w1[(fold, seed)]
            pairs.append({"fold": fold, "seed": seed, "w0_mape": float(left["dataset_macro_mape_percent"]), "w1_mape": float(right["dataset_macro_mape_percent"]), "gain_pp_w0_minus_w1": float(left["dataset_macro_mape_percent"]) - float(right["dataset_macro_mape_percent"]), "w0_tau50": float(left["tau50_mape_percent"]), "w1_tau50": float(right["tau50_mape_percent"]), "w0_tau100": float(left["tau100_mape_percent"]), "w1_tau100": float(right["tau100_mape_percent"]), "w0_tau200": float(left["tau200_mape_percent"]), "w1_tau200": float(right["tau200_mape_percent"])})
    write_csv(out_root / "paired_fold_seed_contrasts.csv", pairs)
    seed_means = {str(seed): float(np.mean([row["gain_pp_w0_minus_w1"] for row in pairs if int(row["seed"]) == seed])) for seed in SEEDS}
    fold_means = {fold: float(np.mean([row["gain_pp_w0_minus_w1"] for row in pairs if row["fold"] == fold])) for fold in FOLDS}
    mean_gain = float(np.mean([row["gain_pp_w0_minus_w1"] for row in pairs]))
    gate = LOCK["promotion_gate"]
    decision = {
        "protocol": LOCK["protocol"], "status": "PROMOTE_TO_OUTER_AUDIT" if mean_gain >= gate["mean_gain_pp_min"] and sum(value > 0 for value in seed_means.values()) >= gate["positive_seed_count_min"] and sum(value > 0 for value in fold_means.values()) >= gate["positive_fold_count_min"] and float(np.mean([row["w0_tau200"] - row["w1_tau200"] for row in pairs])) >= gate["tau200_gain_pp_min"] else "STOP_HORIZON_OBJECTIVE_NO_DEVELOPMENT_GATE",
        "mean_gain_pp_w0_minus_w1": mean_gain, "seed_mean_gain_pp": seed_means, "fold_mean_gain_pp": fold_means,
        "positive_seed_count": int(sum(value > 0 for value in seed_means.values())), "positive_fold_count": int(sum(value > 0 for value in fold_means.values())),
        "tau50_gain_pp": float(np.mean([row["w0_tau50"] - row["w1_tau50"] for row in pairs])), "tau100_gain_pp": float(np.mean([row["w0_tau100"] - row["w1_tau100"] for row in pairs])), "tau200_gain_pp": float(np.mean([row["w0_tau200"] - row["w1_tau200"] for row in pairs])),
        "outer_test_accessed": False, "checkpoint_artifacts_retained": False,
    }
    write_json_safe(out_root / "N23_DECISION.json", decision)
    write_json_safe(out_root / "N23_COMPLETION.json", {"status": "COMPLETE", "protocol": LOCK["protocol"], "expected_w0_reused": len(FOLDS) * len(SEEDS), "expected_w1_fits": len(FOLDS) * len(SEEDS), "w0_rows": len(w0), "w1_rows": len(w1), "outer_test_accessed": False, "checkpoint_artifacts_retained": False, "decision": decision["status"]})
    return decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    out_root = SMOKE_OUT if args.smoke else OUT
    if args.aggregate_only:
        rows = [reuse_w0(fold, seed) for fold in FOLDS for seed in SEEDS]
        for fold in FOLDS:
            for seed in SEEDS:
                manifest_path = OUT / W1_CELL / fold / f"seed{seed}" / "run_manifest.json"
                if manifest_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    metrics = json.loads(manifest_path.parent.joinpath("validation_metrics.json").read_text(encoding="utf-8"))
                    risk = json.loads(manifest_path.parent.joinpath("risk_profile.json").read_text(encoding="utf-8"))
                    rows.append({"cell": W1_CELL, "fold": fold, "seed": seed, "status": manifest["status"], **metrics, **risk, "best_epoch": manifest.get("best_epoch"), "epochs_ran": manifest.get("epochs_ran"), "initial_model_state_hash": manifest.get("initial_model_state_hash"), "selected_model_state_hash": manifest.get("selected_model_state_hash"), "outer_test_accessed": manifest.get("outer_test_accessed"), "run_root": str(manifest_path.parent.relative_to(ROOT)).replace("\\", "/")})
        if len(rows) != 24:
            raise RuntimeError(f"aggregate requires 24 rows, found {len(rows)}")
        aggregate(rows, OUT)
        return 0
    if out_root.exists():
        shutil.rmtree(out_root)
    folds = (FOLDS[0],) if args.smoke else FOLDS
    seeds = (SEEDS[0],) if args.smoke else SEEDS
    rows = [reuse_w0(fold, seed) for fold in folds for seed in seeds]
    for fold in folds:
        for seed in seeds:
            rows.append(train_w1(fold, seed, device, out_root, epochs_override=2 if args.smoke else None))
    if args.smoke:
        write_json_safe(out_root / "SMOKE_COMPLETION.json", {"status": "PASS", "rows": rows, "outer_test_accessed": False})
        print(json.dumps({"smoke": "PASS", "temporary_outputs": str(out_root)}, ensure_ascii=False))
        return 0
    decision = aggregate(rows, out_root)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
