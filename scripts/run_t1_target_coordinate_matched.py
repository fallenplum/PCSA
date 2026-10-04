"""T1 matched target-coordinate screening on the locked RAW+SOH backbone.

The three cells share the same model, optimizer, seeded data order and
checkpoint-selection rule.  A1 changes only the output coordinate by adding
the same battery's encoded SOH at cycle 100.  A2 keeps the anchor marginal
distribution but uses a fixed within-split derangement, and uses that same
permutation for source validation so train/evaluation coordinates agree.

Only source-train and source-validation rows are put into Dataset objects.
The outer test split is never indexed for training, selection or metrics.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
from n5r_pipeline import FOLDS, load_fold

# The canonical corpus is intentionally kept in the primary checkout.  This
# experiment worktree contains the code and audit artifacts only; point the
# existing locked loader at the read-only primary data location without
# copying the 30 MB corpus into this worktree.
PRIMARY_DATA = ROOT.parent / "battery-tsfm-bdtf-paper" / "data" / "paper_canonical_data_v1"
if PRIMARY_DATA.is_dir():
    import paper_bdtf.core as _paper_core

    _paper_core.DATA = PRIMARY_DATA
    n1.DATA = PRIMARY_DATA

SEED = 2024
INPUT_VARIANT = "N1A-V4_SOH_RAW"
CONTEXT = 100
HORIZON = 5000
CELLS = ("A0_absolute", "A1_true_anchor", "A2_permuted_anchor")
FORMAL_OUT = ROOT / "results/t1_target_coordinate_matched"
SMOKE_OUT = ROOT / "results/t1_target_coordinate_matched_smoke"
LOCK_PATH = ROOT / "configs/T1_TARGET_COORDINATE_MATCHED_LOCK.json"

EXPECTED_FOLD = {
    "HUST": 1.6144737415332473,
    "ISU_ILCC": 1.7581679044785548,
    "RWTH": 2.078903504254512,
    "MATR": 1.8576988221786055,
}
EXPECTED_MEAN = 1.82731099311123


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY_RESULT"}]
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


def sha256_ints(values: np.ndarray) -> str:
    values = np.asarray(values, dtype=np.int64)
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()


def tensor_state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_derangement(indices: np.ndarray, seed: int) -> tuple[np.ndarray, str]:
    """Return a deterministic no-fixed-point donor map over ``indices``."""
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) < 2:
        raise RuntimeError("A2 needs at least two batteries in every source split")
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        order = rng.permutation(len(indices))
        if not np.any(order == np.arange(len(indices))):
            donor = indices[order]
            return donor, sha256_ints(donor)
    # A deterministic rotation is a guaranteed fallback and preserves the
    # complete anchor multiset exactly.
    donor = np.roll(indices, 1)
    return donor, sha256_ints(donor)


class CoordinateDataset(n1a.AttributionDataset):
    """N1A-V4 tensors plus a raw encoded anchor and source-row audit fields."""

    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, np.ndarray], anchor_indices: np.ndarray) -> None:
        super().__init__(data, indices, stats, INPUT_VARIANT)
        self.anchor_indices = np.asarray(anchor_indices, dtype=np.int64)
        if len(self.anchor_indices) != len(self.indices):
            raise ValueError("anchor map length mismatch")

    def __getitem__(self, item: int) -> dict[str, Any]:
        source_index = int(self.indices[item])
        donor_index = int(self.anchor_indices[item])
        row = super().__getitem__(item)
        row["anchor_soh"] = torch.tensor(float(self.data["soh_input"][donor_index, CONTEXT - 1]), dtype=torch.float32)
        row["source_index"] = source_index
        row["anchor_source_index"] = donor_index
        return row


def final_queries(raw_queries: torch.Tensor, anchor: torch.Tensor | None, cell: str) -> torch.Tensor:
    if cell == "A0_absolute":
        return raw_queries
    if anchor is None:
        raise RuntimeError(f"{cell} requires anchor")
    return raw_queries + anchor.to(raw_queries.dtype).unsqueeze(-1)


def evaluate_cell(model: nn.Module, loader: DataLoader, device: torch.device, cell: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            queries = final_queries(output.trajectory_queries, batch.get("anchor_soh"), cell)
            full = n1a.interpolate_queries(queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
    if not rows:
        raise RuntimeError("validation produced no rows")
    by_dataset = []
    for name in sorted({row["dataset"] for row in rows}):
        by_dataset.append(float(np.mean([row["mape_percent"] for row in rows if row["dataset"] == name])))
    metric = {
        "battery_count": len(rows),
        "dataset_count": len(by_dataset),
        "dataset_macro_mape_percent": float(np.mean(by_dataset)),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "rmse": float(np.mean([row["rmse"] for row in rows])),
        "tau50_mape_percent": float(np.nanmean([row["tau50_mape_percent"] for row in rows])),
        "tau100_mape_percent": float(np.nanmean([row["tau100_mape_percent"] for row in rows])),
        "tau200_mape_percent": float(np.nanmean([row["tau200_mape_percent"] for row in rows])),
    }
    return rows, metric


def source_domain_profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_domain: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk_rows = [{"domain": domain, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for domain, values in sorted(by_domain.items())]
    risks = np.asarray([row["risk_mape_percent"] for row in risk_rows], dtype=float)
    order = np.argsort(risks)[::-1]
    q = max(1, int(math.ceil(len(risks) / 4.0)))
    return risk_rows, {
        "source_validation_domain_count": int(len(risks)),
        "dataset_macro_mape_percent": float(np.mean(risks)),
        "source_domain_risk_std_percent": float(np.std(risks)),
        "source_domain_risk_max_percent": float(np.max(risks)),
        "source_domain_risk_min_percent": float(np.min(risks)),
        "worst_quartile_count": int(q),
        "worst_quartile_mean_mape_percent": float(np.mean(risks[order[:q]])),
        "worst_domain": str(risk_rows[int(order[0])]["domain"]),
        "worst_quartile_domains": [risk_rows[int(index)]["domain"] for index in order[:q]],
    }


def domain_manifest(data: dict[str, np.ndarray], train_idx: np.ndarray, val_idx: np.ndarray, fold: str) -> dict[str, Any]:
    train_domains = data["canonical_dataset_id"][train_idx].astype(str)
    val_domains = data["canonical_dataset_id"][val_idx].astype(str)
    return {
        "held_out_target_domain": fold,
        "train_domain_counts": {name: int(np.sum(train_domains == name)) for name in sorted(set(train_domains))},
        "val_domain_counts": {name: int(np.sum(val_domains == name)) for name in sorted(set(val_domains))},
        "outer_test_accessed": False,
    }


def train_cell(fold: str, cell: str, seed: int, device: torch.device, output_root: Path, epochs_override: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, split_path = load_fold(fold)
    # Dataset objects only receive source train/validation rows.  The corpus
    # adapter may materialize a fold cache, but no outer-test row is indexed.
    stats = n1.fit_stats(data, train_idx)
    if cell == "A2_permuted_anchor":
        train_anchor, train_perm_hash = make_derangement(train_idx, seed + 17001)
        val_anchor, val_perm_hash = make_derangement(val_idx, seed + 17002)
    else:
        train_anchor, train_perm_hash = train_idx.copy(), sha256_ints(train_idx)
        val_anchor, val_perm_hash = val_idx.copy(), sha256_ints(val_idx)
    train_ds = CoordinateDataset(data, train_idx, stats, train_anchor)
    val_ds = CoordinateDataset(data, val_idx, stats, val_anchor)
    train_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=train_generator)
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    model = n7.build_base(device)
    initial_hash = tensor_state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(n6.QUERY_INDICES).long().to(device)
    run_epochs = int(epochs_override if epochs_override is not None else n6.EPOCHS)
    patience = min(int(n6.DIRECT_CONFIG["patience"]), run_epochs)
    run_root = output_root / cell / fold / f"seed{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING",
        "protocol": "T1_TARGET_COORDINATE_MATCHED_SCREENING",
        "cell": cell,
        "fold": fold,
        "seed": seed,
        "backbone": "N1-C0 GlobalConv + 4-layer Transformer",
        "input_variant": INPUT_VARIANT,
        "coordinate": {"A0_absolute": "raw output", "A1_true_anchor": "raw output + same-battery encoded SOH_K", "A2_permuted_anchor": "raw output + fixed permuted encoded SOH_K"}[cell],
        "loss": "masked query MSE after coordinate transform; encoded SOH",
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_accessed": False,
        "target_labels_used": False,
        "split_sha256": sha256_file(split_path),
        "lock_sha256": sha256_file(LOCK_PATH),
        "n1_config_sha256": sha256_file(ROOT / "configs/N1_CANDIDATE_CONFIG.json"),
        "hyperparameters": {"batch_size": n6.BATCH_SIZE, "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": run_epochs, "patience": patience, "gradient_clip_norm": n6.GRAD_CLIP},
        "domain_audit": domain_manifest(data, train_idx, val_idx, fold),
        "anchor_contract": {"source": "raw encoded soh_input[:,99]", "train_permutation_sha256": train_perm_hash, "val_permutation_sha256": val_perm_hash, "train_fixed_points": int(np.sum(train_anchor == train_idx)), "val_fixed_points": int(np.sum(val_anchor == val_idx)), "a2_eval_uses_permuted_anchor": cell == "A2_permuted_anchor"},
        "initial_model_state_hash": initial_hash,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "checkpoint_artifact_retained": False,
        "device": str(device),
        "started_at": time.time(),
    }
    write_json(run_root / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history_rows: list[dict[str, Any]] = []
    order_hashes: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train()
        train_loss = 0.0
        batches = 0
        epoch_order: list[int] = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            epoch_order.extend(int(value) for value in batch["source_index"].detach().cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                predicted_q = final_queries(output.trajectory_queries, batch["anchor_soh"], cell)
                loss = n6.masked_loss(predicted_q, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().cpu())
            batches += 1
        order_hashes.append({"epoch": epoch, "source_order_sha256": sha256_ints(np.asarray(epoch_order, dtype=np.int64)), "sample_count": len(epoch_order)})
        _, val_metric = evaluate_cell(model, val_loader, device, cell)
        current = float(val_metric["dataset_macro_mape_percent"])
        history_rows.append({"cell": cell, "fold": fold, "epoch": epoch, "train_loss": train_loss / max(batches, 1), **val_metric})
        print(json.dumps({"stage": "T1", "cell": cell, "fold": fold, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
        raise RuntimeError(f"T1 produced no selected state for {cell}/{fold}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric = evaluate_cell(model, val_loader, device, cell)
    risk_rows, risk_metrics = source_domain_profile(val_rows)
    write_csv(run_root / "training_history.csv", history_rows)
    write_json(run_root / "training_order_hashes.json", {"epochs": order_hashes, "same_loader_seed": seed})
    write_csv(run_root / "validation_per_battery.csv", val_rows)
    write_csv(run_root / "source_domain_risk.csv", risk_rows)
    write_json(run_root / "validation_metrics.json", val_metric)
    write_json(run_root / "risk_profile.json", risk_metrics)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history_rows), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "checkpoint_artifact_retained": False, "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(run_root / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, "status": "COMPLETE", **val_metric, **risk_metrics, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "initial_model_state_hash": initial_hash, "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}


def aggregate(rows: list[dict[str, Any]], output_root: Path, seed: int) -> dict[str, Any]:
    write_csv(output_root / "summary_per_fold.csv", rows)
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault(str(row["cell"]), []).append(row)
    summary: list[dict[str, Any]] = []
    for cell in CELLS:
        values = by_cell.get(cell, [])
        item: dict[str, Any] = {"cell": cell, "fold_count": len(values), "seed": seed}
        for metric in ("dataset_macro_mape_percent", "source_domain_risk_std_percent", "source_domain_risk_max_percent", "worst_quartile_mean_mape_percent", "source_domain_risk_min_percent"):
            item[f"mean_{metric}"] = float(np.mean([float(row[metric]) for row in values])) if values else float("nan")
        item["outer_test_accessed"] = bool(any(bool(row["outer_test_accessed"]) for row in values))
        item["initial_hashes"] = sorted({str(row["initial_model_state_hash"]) for row in values})
        summary.append(item)
    write_csv(output_root / "summary_by_cell.csv", [{key: value for key, value in item.items() if key != "initial_hashes"} for item in summary])
    r0 = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in by_cell.get("A0_absolute", [])}
    differences = {fold: value - EXPECTED_FOLD[fold] for fold, value in r0.items() if fold in EXPECTED_FOLD}
    gate = {"status": "PASS" if set(r0) == set(EXPECTED_FOLD) and max((abs(value) for value in differences.values()), default=math.inf) <= 1e-9 and abs(float(np.mean(list(r0.values()))) - EXPECTED_MEAN) <= 1e-9 else "FAIL", "expected_mean_dataset_macro_mape_percent": EXPECTED_MEAN, "observed_mean_dataset_macro_mape_percent": float(np.mean(list(r0.values()))) if r0 else float("nan"), "expected_fold_values": EXPECTED_FOLD, "observed_fold_values": r0, "fold_difference_pp": differences, "max_abs_fold_difference_pp": max((abs(value) for value in differences.values()), default=float("nan")), "tolerance_pp": 1e-9}
    write_json(output_root / "A0_REPRODUCTION_GATE.json", gate)
    contrasts: list[dict[str, Any]] = []
    for cell in ("A1_true_anchor", "A2_permuted_anchor"):
        if len(by_cell.get(cell, [])) == len(FOLDS) and len(by_cell.get("A0_absolute", [])) == len(FOLDS):
            a0 = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in by_cell["A0_absolute"]}
            current = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in by_cell[cell]}
            deltas = {fold: current[fold] - a0[fold] for fold in FOLDS}
            contrasts.append({"cell": cell, "mean_mape_pp_vs_A0": float(np.mean(list(current.values())) - np.mean(list(a0.values()))), "mean_gain_pp_vs_A0": float(np.mean(list(a0.values())) - np.mean(list(current.values()))), "better_folds_vs_A0": int(sum(deltas[fold] < 0 for fold in FOLDS)), "fold_delta_pp_current_minus_A0": deltas})
    write_json(output_root / "contrasts_vs_A0.json", contrasts)
    a0_mean = next((x["mean_dataset_macro_mape_percent"] for x in summary if x["cell"] == "A0_absolute"), float("nan"))
    a1_mean = next((x["mean_dataset_macro_mape_percent"] for x in summary if x["cell"] == "A1_true_anchor"), float("nan"))
    a2_mean = next((x["mean_dataset_macro_mape_percent"] for x in summary if x["cell"] == "A2_permuted_anchor"), float("nan"))
    a1_rows = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in by_cell.get("A1_true_anchor", [])}
    a2_rows = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in by_cell.get("A2_permuted_anchor", [])}
    screening = {"a1_beats_a0_in_mean": bool(np.isfinite(a1_mean) and np.isfinite(a0_mean) and a1_mean < a0_mean), "a1_beats_a2_in_mean": bool(np.isfinite(a1_mean) and np.isfinite(a2_mean) and a1_mean < a2_mean), "a1_better_folds_vs_a0": int(sum(a1_rows.get(fold, math.inf) < r0.get(fold, -math.inf) for fold in FOLDS)), "a1_better_folds_vs_a2": int(sum(a1_rows.get(fold, math.inf) < a2_rows.get(fold, -math.inf) for fold in FOLDS)), "rule": "A1 must beat both A0 and A2 in mean and on at least 3/4 folds", "status": "SCREENING_POSITIVE" if (a1_mean < a0_mean and a1_mean < a2_mean and sum(a1_rows.get(fold, math.inf) < r0.get(fold, -math.inf) for fold in FOLDS) >= 3 and sum(a1_rows.get(fold, math.inf) < a2_rows.get(fold, -math.inf) for fold in FOLDS) >= 3) else "SCREENING_NOT_POSITIVE"}
    write_json(output_root / "T1_SCREENING_DECISION.json", screening)
    complete = {"status": "COMPLETE" if gate["status"] == "PASS" and all(len(by_cell.get(cell, [])) == len(FOLDS) for cell in CELLS) else "INCOMPLETE_OR_GATE_FAIL", "protocol": "T1_TARGET_COORDINATE_MATCHED_SCREENING", "seed": seed, "folds": list(FOLDS), "cells": list(CELLS), "outer_test_accessed": False, "training_performed": True, "a0_reproduction_gate": gate["status"], "screening_decision": screening["status"], "checkpoint_artifacts_retained": False}
    write_json(output_root / "T1_COMPLETION.json", complete)
    return {"gate": gate, "summary": summary, "screening": screening, "completion": complete}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--cells", nargs="*", default=list(CELLS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    if not args.folds or not set(args.folds).issubset(set(FOLDS)):
        raise SystemExit(f"folds must be a non-empty subset of {FOLDS}")
    if not args.cells or not set(args.cells).issubset(set(CELLS)):
        raise SystemExit(f"cells must be a non-empty subset of {CELLS}")
    output_root = SMOKE_OUT if args.smoke else FORMAL_OUT
    if args.aggregate_only:
        with (output_root / "summary_per_fold.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        result = aggregate([{key: (float(value) if key not in {"cell", "fold", "status", "run_root", "selected_model_state_hash", "initial_model_state_hash", "outer_test_accessed"} else value) for key, value in row.items()} for row in rows], output_root, args.seed)
        print(json.dumps(result["completion"], ensure_ascii=False, indent=2), flush=True)
        return 0
    if args.smoke:
        args.folds = [args.folds[0]]
        args.cells = [args.cells[0]]
    epochs = 2 if args.smoke else args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    for cell in args.cells:
        for fold in args.folds:
            rows.append(train_cell(fold, cell, args.seed, device, output_root, epochs))
    if not args.smoke and set(args.folds) == set(FOLDS) and set(args.cells) == set(CELLS):
        result = aggregate(rows, output_root, args.seed)
        print(json.dumps(result["completion"], ensure_ascii=False, indent=2), flush=True)
    else:
        write_csv(output_root / "smoke_summary.csv", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
