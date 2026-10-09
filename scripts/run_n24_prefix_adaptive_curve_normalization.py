"""N24 source-to-target curve-coordinate shift audit."""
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n23_horizon_objective_audit as n23
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7

LOCK_PATH = ROOT / "configs" / "N24_PREFIX_ADAPTIVE_CURVE_NORMALIZATION_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "n24_prefix_adaptive_curve_normalization"
SMOKE_OUT = ROOT / "results" / "n24_prefix_adaptive_curve_normalization_smoke"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
W0_CELL = "W0_H0_REUSED"
W1_CELL = "W1_PREFIX_ADAPTIVE_CURVE"
QUERY_INDICES = n6.QUERY_INDICES.astype(np.int64)
CONTEXT, HORIZON = 100, 5000


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        fields = ["status"]; rows = [{"status": "EMPTY"}]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore"); writer.writeheader(); writer.writerows(rows)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AdaptiveDataset(n23.t1.CoordinateDataset):
    """H0 tensors with prefix-only 50/50 curve-center adaptation."""

    def __getitem__(self, item: int) -> dict[str, Any]:
        source_index = int(self.indices[item])
        row = super().__getitem__(item)
        raw = self.data["cycle_curve_data"][source_index].astype(np.float32, copy=False)
        valid = self.data["cycle_attn_mask"][source_index].astype(bool)
        if not valid.any():
            valid[:] = True
        prefix_mean = raw[valid, :3, :].mean(axis=(0, 1), keepdims=True)
        source_mean = self.stats["curve_mean"][:3].reshape(1, 3, 1).astype(np.float32)
        source_std = self.stats["curve_std"][:3].reshape(1, 3, 1).astype(np.float32)
        source_view = (raw[:, :3, :] - source_mean) / source_std
        prefix_view = (raw[:, :3, :] - prefix_mean) / source_std
        adapted = raw.copy()
        adapted[:, :3, :] = 0.5 * source_view + 0.5 * prefix_view
        adapted[:, 3:, :] = (raw[:, 3:, :] - self.stats["curve_mean"][3:].reshape(1, -1, 1)) / self.stats["curve_std"][3:].reshape(1, -1, 1)
        row["curves"] = torch.from_numpy(adapted.astype(np.float32, copy=False))
        return row


def set_seed(seed: int) -> None:
    n23.set_seed(seed)


def reuse_w0(fold: str, seed: int) -> dict[str, Any]:
    row = n23.reuse_w0(fold, seed)
    row["cell"] = W0_CELL
    return row


def train_w1(fold: str, seed: int, device: torch.device, out_root: Path, epochs_override: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, split_path = n23.t1.load_fold(fold)
    stats = n1a.n1.fit_stats(data, train_idx)
    train_ds = AdaptiveDataset(data, train_idx, stats, train_idx.copy())
    val_ds = AdaptiveDataset(data, val_idx, stats, val_idx.copy())
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    set_seed(seed)
    model = n7.build_base(device)
    initial_hash = n23.tensor_hash(model)
    query_indices = torch.from_numpy(QUERY_INDICES).long().to(device)
    run = out_root / W1_CELL / fold / f"seed{seed}"
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True, exist_ok=True)
    corpus_path = ROOT / "cache" / "fold_corpora" / f"{fold}.npz"
    epochs = n6.EPOCHS if epochs_override is None else int(epochs_override)
    manifest = {"status": "RUNNING", "protocol": LOCK["protocol"], "cell": W1_CELL, "fold": fold, "seed": seed, "backbone": LOCK["backbone"], "input_variant": LOCK["input_variant"], "anchor": LOCK["anchor"], "adaptive_transform": LOCK["adaptive_transform"], "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)), "outer_test_accessed": False, "target_labels_used": False, "split_sha256": sha256_file(split_path), "corpus_sha256": sha256_file(corpus_path), "lock_sha256": sha256_file(LOCK_PATH), "runner_sha256": sha256_file(Path(__file__)), "initial_model_state_hash": initial_hash, "parameter_count": int(sum(p.numel() for p in model.parameters())), "checkpoint_artifact_retained": False, "dense_predictions_retained": False, "hyperparameters": {"batch_size": n6.BATCH_SIZE, "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": epochs, "patience": n6.PATIENCE, "gradient_clip_norm": n6.GRAD_CLIP}, "started_at": time.time()}
    write_json(run / "run_manifest.json", manifest)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_metric, best_epoch, stale = math.inf, -1, 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []; order_hashes: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train(); losses: list[float] = []; order: list[int] = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device); order.extend(int(x) for x in batch["source_index"].detach().cpu().tolist()); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                prediction = output.trajectory_queries + batch["anchor_soh"].to(output.trajectory_queries.dtype).unsqueeze(-1)
                loss = n6.masked_loss(prediction, target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP); scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach().cpu()))
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(order)})
        _, val_metric = n23.source_metric(model, val_loader, device); current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"cell": W1_CELL, "fold": fold, "seed": seed, "epoch": epoch, "train_loss": float(np.mean(losses)), **val_metric})
        print(json.dumps({"stage": "N24", "cell": W1_CELL, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric, best_epoch, stale = current, epoch, 0; best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= n6.PATIENCE: break
    if best_state is None: raise RuntimeError(f"no selected state for {fold}/{seed}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric = n23.source_metric(model, val_loader, device); risk_rows, risk_metrics = n23.profile(val_rows)
    write_csv(run / "training_history.csv", history); write_json(run / "training_order_hashes.json", {"epochs": order_hashes, "loader_seed": seed}); write_csv(run / "validation_per_battery.csv", val_rows); write_csv(run / "source_domain_risk.csv", risk_rows); write_json(run / "validation_metrics.json", val_metric); write_json(run / "risk_profile.json", risk_metrics)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": n23.tensor_hash(model), "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(run / "run_manifest.json", manifest)
    return {"cell": W1_CELL, "fold": fold, "seed": seed, "status": "COMPLETE", **val_metric, **risk_metrics, "best_epoch": best_epoch, "epochs_ran": len(history), "initial_model_state_hash": initial_hash, "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run.relative_to(ROOT)).replace("\\", "/")}


def aggregate(rows: list[dict[str, Any]], out_root: Path) -> dict[str, Any]:
    write_csv(out_root / "summary_per_fold_seed.csv", rows)
    summaries = []
    for cell in (W0_CELL, W1_CELL):
        vals = [r for r in rows if r["cell"] == cell]
        summaries.append({"cell": cell, "fit_count": len(vals), "seed_count": len({int(r["seed"]) for r in vals}), "fold_count": len({r["fold"] for r in vals}), "mean_dataset_macro_mape_percent": float(np.mean([float(r["dataset_macro_mape_percent"]) for r in vals])), "mean_tau50_mape_percent": float(np.nanmean([float(r["tau50_mape_percent"]) for r in vals])), "mean_tau100_mape_percent": float(np.nanmean([float(r["tau100_mape_percent"]) for r in vals])), "mean_tau200_mape_percent": float(np.nanmean([float(r["tau200_mape_percent"]) for r in vals])), "mean_source_domain_risk_std_percent": float(np.mean([float(r["source_domain_risk_std_percent"]) for r in vals])), "outer_test_accessed": any(bool(r["outer_test_accessed"]) for r in vals)})
    write_csv(out_root / "summary_by_cell.csv", summaries)
    w0 = {(r["fold"], int(r["seed"])): r for r in rows if r["cell"] == W0_CELL}; w1 = {(r["fold"], int(r["seed"])): r for r in rows if r["cell"] == W1_CELL}
    pairs = []
    for fold in FOLDS:
        for seed in SEEDS:
            a, b = w0[(fold, seed)], w1[(fold, seed)]
            pairs.append({"fold": fold, "seed": seed, "w0_mape": float(a["dataset_macro_mape_percent"]), "w1_mape": float(b["dataset_macro_mape_percent"]), "gain_pp_w0_minus_w1": float(a["dataset_macro_mape_percent"]) - float(b["dataset_macro_mape_percent"]), "w0_tau50": float(a["tau50_mape_percent"]), "w1_tau50": float(b["tau50_mape_percent"]), "w0_tau100": float(a["tau100_mape_percent"]), "w1_tau100": float(b["tau100_mape_percent"]), "w0_tau200": float(a["tau200_mape_percent"]), "w1_tau200": float(b["tau200_mape_percent"])})
    write_csv(out_root / "paired_fold_seed_contrasts.csv", pairs)
    seed_means = {str(seed): float(np.mean([p["gain_pp_w0_minus_w1"] for p in pairs if int(p["seed"]) == seed])) for seed in SEEDS}; fold_means = {fold: float(np.mean([p["gain_pp_w0_minus_w1"] for p in pairs if p["fold"] == fold])) for fold in FOLDS}; mean_gain = float(np.mean([p["gain_pp_w0_minus_w1"] for p in pairs])); gate = LOCK["promotion_gate"]
    decision = {"protocol": LOCK["protocol"], "status": "PROMOTE_TO_OUTER_AUDIT" if mean_gain >= gate["mean_gain_pp_min"] and sum(v > 0 for v in seed_means.values()) >= gate["positive_seed_count_min"] and sum(v > 0 for v in fold_means.values()) >= gate["positive_fold_count_min"] else "STOP_PREFIX_ADAPTIVE_CURVE_NO_DEVELOPMENT_GATE", "mean_gain_pp_w0_minus_w1": mean_gain, "seed_mean_gain_pp": seed_means, "fold_mean_gain_pp": fold_means, "positive_seed_count": int(sum(v > 0 for v in seed_means.values())), "positive_fold_count": int(sum(v > 0 for v in fold_means.values())), "tau50_gain_pp": float(np.mean([p["w0_tau50"] - p["w1_tau50"] for p in pairs])), "tau100_gain_pp": float(np.mean([p["w0_tau100"] - p["w1_tau100"] for p in pairs])), "tau200_gain_pp": float(np.mean([p["w0_tau200"] - p["w1_tau200"] for p in pairs])), "outer_test_accessed": False, "checkpoint_artifacts_retained": False}
    write_json(out_root / "N24_DECISION.json", decision); write_json(out_root / "N24_COMPLETION.json", {"status": "COMPLETE", "protocol": LOCK["protocol"], "w0_rows": len(w0), "w1_rows": len(w1), "outer_test_accessed": False, "checkpoint_artifacts_retained": False, "decision": decision["status"]})
    return decision


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--smoke", action="store_true"); parser.add_argument("--aggregate-only", action="store_true"); args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda": torch.set_float32_matmul_precision("high")
    if args.aggregate_only:
        rows = [reuse_w0(fold, seed) for fold in FOLDS for seed in SEEDS]
        for fold in FOLDS:
            for seed in SEEDS:
                p = OUT / W1_CELL / fold / f"seed{seed}" / "run_manifest.json"
                if p.is_file():
                    m = json.loads(p.read_text()); metrics = json.loads(p.parent.joinpath("validation_metrics.json").read_text()); risk = json.loads(p.parent.joinpath("risk_profile.json").read_text()); rows.append({"cell": W1_CELL, "fold": fold, "seed": seed, "status": m["status"], **metrics, **risk, "best_epoch": m.get("best_epoch"), "epochs_ran": m.get("epochs_ran"), "initial_model_state_hash": m.get("initial_model_state_hash"), "selected_model_state_hash": m.get("selected_model_state_hash"), "outer_test_accessed": m.get("outer_test_accessed"), "run_root": str(p.parent.relative_to(ROOT)).replace("\\", "/")})
        if len(rows) != 24: raise RuntimeError(f"aggregate requires 24 rows, found {len(rows)}")
        aggregate(rows, OUT); return 0
    out_root = SMOKE_OUT if args.smoke else OUT
    if out_root.exists(): shutil.rmtree(out_root)
    folds = (FOLDS[0],) if args.smoke else FOLDS; seeds = (SEEDS[0],) if args.smoke else SEEDS
    rows = [reuse_w0(fold, seed) for fold in folds for seed in seeds]
    for fold in folds:
        for seed in seeds: rows.append(train_w1(fold, seed, device, out_root, epochs_override=2 if args.smoke else None))
    if args.smoke:
        write_json(out_root / "SMOKE_COMPLETION.json", {"status": "PASS", "rows": rows, "outer_test_accessed": False}); print(json.dumps({"smoke": "PASS", "temporary_outputs": str(out_root)}, ensure_ascii=False)); return 0
    print(json.dumps(aggregate(rows, OUT), ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
