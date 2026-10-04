"""N8.1R: domain-uniform sampling repair.

R0 exactly replays the locked sample-ERM training path.  R1 keeps the
prediction loss unchanged and replaces only the source-train sampler with
WeightedRandomSampler weights w_i = 1/N_domain(i), so every source dataset has
equal expected probability mass.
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
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
from n5r_pipeline import FOLDS, load_fold


SEED = 2024
INPUT_VARIANT = "N1A-V4_SOH_RAW"
CELLS = ("R0_sample_ERM", "R1_domain_uniform_sampling")
FORMAL_OUT = ROOT / "results/n8_1r_domain_uniform_sampling"
SMOKE_OUT = ROOT / "results/n8_1r_domain_uniform_sampling_smoke"
EXPECTED_R0_FOLD_MPE = {
    "HUST": 1.6144737415332473,
    "ISU_ILCC": 1.7581679044785548,
    "RWTH": 2.078903504254512,
    "MATR": 1.8576988221786055,
}
EXPECTED_R0_MEAN = 1.82731099311123


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def tensor_state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def source_domain_manifest(data: dict[str, np.ndarray], train_idx: np.ndarray, val_idx: np.ndarray, fold: str) -> dict[str, Any]:
    train_domains = sorted(set(data["canonical_dataset_id"][train_idx].astype(str)))
    val_domains = sorted(set(data["canonical_dataset_id"][val_idx].astype(str)))
    split = data["split"].astype(str)
    test_idx = np.flatnonzero(split == "test")
    return {
        "train_domain_counts": {domain: int(np.sum(data["canonical_dataset_id"][train_idx].astype(str) == domain)) for domain in train_domains},
        "val_domain_counts": {domain: int(np.sum(data["canonical_dataset_id"][val_idx].astype(str) == domain)) for domain in val_domains},
        "outer_test_domain_counts": {domain: int(np.sum(data["canonical_dataset_id"][test_idx].astype(str) == domain)) for domain in sorted(set(data["canonical_dataset_id"][test_idx].astype(str)))},
        "held_out_target_domain": fold,
        "held_out_domain_absent_from_source_train": fold not in train_domains,
        "held_out_domain_absent_from_source_val": fold not in val_domains,
        "outer_test_accessed": False,
    }


def source_domain_profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_domain: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk_rows = [{"domain": domain, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for domain, values in sorted(by_domain.items())]
    risks = np.asarray([row["risk_mape_percent"] for row in risk_rows], dtype=float)
    order = np.argsort(risks)[::-1]
    quartile_count = max(1, int(math.ceil(len(risks) / 4.0)))
    return risk_rows, {
        "source_validation_domain_count": int(len(risks)),
        "dataset_macro_mape_percent": float(np.mean(risks)),
        "source_domain_risk_std_percent": float(np.std(risks)),
        "source_domain_risk_max_percent": float(np.max(risks)),
        "source_domain_risk_min_percent": float(np.min(risks)),
        "worst_quartile_count": int(quartile_count),
        "worst_quartile_mean_mape_percent": float(np.mean(risks[order[:quartile_count]])),
        "worst_domain": str(risk_rows[int(order[0])]["domain"]),
        "worst_quartile_domains": [risk_rows[int(index)]["domain"] for index in order[:quartile_count]],
    }


def train_cell(fold: str, cell: str, seed: int, device: torch.device, output_root: Path, epochs_override: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, split_path = load_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    train_ds = n1a.AttributionDataset(data, train_idx, stats, INPUT_VARIANT)
    val_ds = n1a.AttributionDataset(data, val_idx, stats, INPUT_VARIANT)
    batch_size = n6.BATCH_SIZE
    if cell == "R0_sample_ERM":
        sampler = None
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
        sampling_description = "original sample ERM shuffle=True"
    else:
        train_domains = data["canonical_dataset_id"][train_idx].astype(str)
        counts = {domain: int(np.sum(train_domains == domain)) for domain in sorted(set(train_domains))}
        weights = torch.as_tensor([1.0 / counts[domain] for domain in train_domains], dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True, generator=torch.Generator().manual_seed(seed))
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
        sampling_description = "WeightedRandomSampler(replacement=True, w_i=1/N_domain(i), num_samples=N_train)"
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model = n7.build_base(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(n6.QUERY_INDICES).long().to(device)
    run_epochs = int(epochs_override if epochs_override is not None else n6.EPOCHS)
    patience = min(int(n6.DIRECT_CONFIG["patience"]), run_epochs)
    run_root = output_root / cell / fold / f"seed{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "RUNNING",
        "protocol": "N8_1R_DOMAIN_UNIFORM_SAMPLING_REPAIR",
        "cell": cell,
        "fold": fold,
        "seed": seed,
        "input_variant": INPUT_VARIANT,
        "backbone": "N1-C0 GlobalConv + 4-layer Transformer",
        "decoder": "direct trajectory decoder",
        "loss": "original masked query MSE; no domain-mean loss term",
        "sampling": sampling_description,
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_count": int(np.sum(data["split"].astype(str) == "test")),
        "outer_test_accessed": False,
        "split_sha256": sha256_file(split_path),
        "n1_config_sha256": sha256_file(ROOT / "configs/N1_CANDIDATE_CONFIG.json"),
        "hyperparameters": {"batch_size": batch_size, "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": run_epochs, "patience": patience, "gradient_clip_norm": n6.GRAD_CLIP},
        "domain_audit": source_domain_manifest(data, train_idx, val_idx, fold),
        "checkpoint_artifact_retained": False,
        "started_at": time.time(),
        "device": str(device),
    }
    write_json(run_root / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history_rows: list[dict[str, Any]] = []
    sampling_rows: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train()
        train_loss = 0.0
        batches = 0
        drawn_counts: dict[str, int] = {}
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            for domain in batch["dataset"]:
                drawn_counts[str(domain)] = drawn_counts.get(str(domain), 0) + 1
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                loss = n6.masked_loss(output.trajectory_queries, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().cpu())
            batches += 1
        for domain in sorted(drawn_counts):
            sampling_rows.append({"cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "domain": domain, "draw_count": int(drawn_counts[domain]), "draw_fraction": float(drawn_counts[domain] / max(sum(drawn_counts.values()), 1))})
        _, val_metric, _, _ = n1a.evaluate(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        history_rows.append({"cell": cell, "fold": fold, "epoch": epoch, "train_loss": train_loss / max(batches, 1), "sampled_total": sum(drawn_counts.values()), "sampled_domain_count": len(drawn_counts), **val_metric})
        print(json.dumps({"stage": "N8.1R", "cell": cell, "fold": fold, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
        raise RuntimeError(f"N8.1R did not produce a best state: {cell}/{fold}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, _, _ = n1a.evaluate(model, val_loader, device, collect=False)
    risk_rows, risk_metrics = source_domain_profile(val_rows)
    write_csv(run_root / "training_history.csv", history_rows)
    write_csv(run_root / "sampling_counts.csv", sampling_rows)
    write_csv(run_root / "validation_per_battery.csv", val_rows)
    write_csv(run_root / "source_domain_risk.csv", risk_rows)
    write_json(run_root / "validation_metrics.json", val_metric)
    write_json(run_root / "risk_profile.json", risk_metrics)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history_rows), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "checkpoint_artifact_retained": False, "finished_at": time.time(), "wall_time_seconds": time.time() - started, "outer_test_accessed": False})
    write_json(run_root / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, "status": "COMPLETE", **val_metric, **risk_metrics, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}


def aggregate(rows: list[dict[str, Any]], output_root: Path, seed: int) -> dict[str, Any]:
    write_csv(output_root / "summary_per_fold.csv", rows)
    risk_all: list[dict[str, Any]] = []
    for path in sorted(output_root.glob("*/**/seed*/source_domain_risk.csv")):
        relative = path.relative_to(output_root).parts
        if len(relative) < 4:
            continue
        cell, fold, seed_dir = relative[:3]
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for item in csv.DictReader(handle):
                risk_all.append({"cell": cell, "fold": fold, "seed": int(str(seed_dir).replace("seed", "")), **item})
    write_csv(output_root / "source_domain_risk_all.csv", risk_all)
    sampling_all: list[dict[str, Any]] = []
    for path in sorted(output_root.glob("*/**/seed*/sampling_counts.csv")):
        relative = path.relative_to(output_root).parts
        if len(relative) < 4:
            continue
        cell, fold, seed_dir = relative[:3]
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for item in csv.DictReader(handle):
                sampling_all.append({"cell": cell, "fold": fold, "seed": int(str(seed_dir).replace("seed", "")), **item})
    write_csv(output_root / "sampling_counts_all.csv", sampling_all)
    balance_summary: list[dict[str, Any]] = []
    for cell in CELLS:
        for domain in sorted(set(str(item["domain"]) for item in sampling_all if str(item["cell"]) == cell)):
            values = np.asarray([float(item["draw_fraction"]) for item in sampling_all if str(item["cell"]) == cell and str(item["domain"]) == domain], dtype=float)
            balance_summary.append({"cell": cell, "domain": domain, "epoch_fold_observation_count": int(len(values)), "mean_draw_fraction": float(np.mean(values)) if len(values) else float("nan"), "std_draw_fraction": float(np.std(values)) if len(values) else float("nan"), "expected_domain_uniform_fraction": 1.0 / 9.0 if cell == "R1_domain_uniform_sampling" else float("nan")})
    write_csv(output_root / "sampling_balance_summary.csv", balance_summary)
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault(str(row["cell"]), []).append(row)
    summary: list[dict[str, Any]] = []
    for cell in CELLS:
        values = by_cell.get(cell, [])
        item: dict[str, Any] = {"cell": cell, "fold_count": len(values), "seed": seed}
        for metric in ("dataset_macro_mape_percent", "source_domain_risk_std_percent", "source_domain_risk_max_percent", "worst_quartile_mean_mape_percent", "source_domain_risk_min_percent"):
            item[f"mean_{metric}"] = float(np.mean([float(row[metric]) for row in values])) if values else float("nan")
        item["outer_test_accessed"] = bool(any(str(row["outer_test_accessed"]).lower() == "true" for row in values))
        summary.append(item)
    write_csv(output_root / "summary_by_cell.csv", summary)
    r0_values = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in by_cell.get("R0_sample_ERM", [])}
    differences = {fold: value - EXPECTED_R0_FOLD_MPE[fold] for fold, value in r0_values.items() if fold in EXPECTED_R0_FOLD_MPE}
    r0_gate = {"status": "PASS" if set(r0_values) == set(EXPECTED_R0_FOLD_MPE) and max(abs(value) for value in differences.values()) <= 1e-9 and abs(float(np.mean(list(r0_values.values()))) - EXPECTED_R0_MEAN) <= 1e-9 else "FAIL", "expected_mean_dataset_macro_mape_percent": EXPECTED_R0_MEAN, "observed_mean_dataset_macro_mape_percent": float(np.mean(list(r0_values.values()))) if r0_values else float("nan"), "expected_fold_values": EXPECTED_R0_FOLD_MPE, "observed_fold_values": r0_values, "fold_difference_pp": differences, "max_abs_fold_difference_pp": max(abs(value) for value in differences.values()) if differences else float("nan"), "tolerance_pp": 1e-9, "reference": "N8A D0_lambda_0 / N7 P0_RANDOM direct baseline"}
    write_json(output_root / "R0_REPRODUCTION_GATE.json", r0_gate)
    r0_summary = next((item for item in summary if item["cell"] == "R0_sample_ERM"), None)
    contrasts: list[dict[str, Any]] = []
    if r0_summary is not None:
        r1_summary = next(item for item in summary if item["cell"] == "R1_domain_uniform_sampling")
        contrasts.append({"cell": "R1_domain_uniform_sampling", "mean_mape_gain_pp_vs_R0": float(r0_summary["mean_dataset_macro_mape_percent"] - r1_summary["mean_dataset_macro_mape_percent"]), "mean_risk_std_change_pp_vs_R0": float(r1_summary["mean_source_domain_risk_std_percent"] - r0_summary["mean_source_domain_risk_std_percent"]), "mean_risk_max_change_pp_vs_R0": float(r1_summary["mean_source_domain_risk_max_percent"] - r0_summary["mean_source_domain_risk_max_percent"]), "mean_worst_quartile_change_pp_vs_R0": float(r1_summary["mean_worst_quartile_mean_mape_percent"] - r0_summary["mean_worst_quartile_mean_mape_percent"])})
    write_csv(output_root / "contrasts_vs_R0.csv", contrasts)
    completion = {"status": "COMPLETE" if r0_gate["status"] == "PASS" and all(int(item["fold_count"]) == len(FOLDS) for item in summary) else "INCOMPLETE_OR_GATE_FAIL", "protocol": "N8_1R_DOMAIN_UNIFORM_SAMPLING_REPAIR", "seed": seed, "folds": list(FOLDS), "cells": list(CELLS), "outer_test_accessed": False, "training_performed": True, "r0_reproduction_gate": r0_gate["status"], "sampler": "R1 WeightedRandomSampler(replacement=True, w_i=1/N_domain(i))", "risk_metrics": ["source_domain_risk_std_percent", "source_domain_risk_max_percent", "worst_quartile_mean_mape_percent"]}
    write_json(output_root / "N8_1R_COMPLETION.json", completion)
    return {"summary": summary, "contrasts": contrasts, "r0_gate": r0_gate, "completion": completion}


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
            existing = list(csv.DictReader(handle))
        result = aggregate(existing, output_root, args.seed)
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
