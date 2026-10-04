"""N8.1 source-domain optimization screening.

The graph, data split, optimizer and training budget are inherited from the
locked N1-C0/N1A-V4 direct baseline.  Only the source-train objective changes:

E0: sample ERM
E1: 0.5 * sample ERM + 0.5 * batch domain-mean ERM
E2: batch domain-mean ERM

The validation checkpoint is selected by source-validation dataset-macro MAPE.
The selected checkpoint is evaluated per source-validation domain so that the
risk standard deviation, maximum domain risk and worst-domain quartile risk
are available alongside the aggregate MAPE.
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


SEED = 2024
INPUT_VARIANT = "N1A-V4_SOH_RAW"
FORMAL_OUT = ROOT / "results/n8_1_source_domain_optimization"
SMOKE_OUT = ROOT / "results/n8_1_source_domain_optimization_smoke"
OBJECTIVES = ("E0_sample_ERM", "E1_shrinkage_domain_balanced", "E2_domain_mean_ERM")
OBJECTIVE_WEIGHTS = {
    "E0_sample_ERM": {"sample": 1.0, "domain": 0.0},
    "E1_shrinkage_domain_balanced": {"sample": 0.5, "domain": 0.5},
    "E2_domain_mean_ERM": {"sample": 0.0, "domain": 1.0},
}
EXPECTED_E0_FOLD_MPE = {
    "HUST": 1.6144737415332473,
    "ISU_ILCC": 1.7581679044785548,
    "RWTH": 2.078903504254512,
    "MATR": 1.8576988221786055,
}
EXPECTED_E0_MEAN = 1.82731099311123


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


def objective_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    domains: list[str] | tuple[str, ...],
    objective: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Return total, sample ERM, domain mean and number of usable domains.

    Domain losses are computed per domain within each source-train batch.  Each
    domain loss is the masked MSE over that domain's rows, and E2 averages the
    usable domain losses equally.  This keeps the batch-level optimization
    objective explicit while preserving the locked random DataLoader protocol.
    """
    sample_loss = n6.masked_loss(prediction, target, mask).float()
    if objective == "E0_sample_ERM":
        zero = sample_loss.detach() * 0.0
        return sample_loss, sample_loss, zero, 0
    domain_losses: list[torch.Tensor] = []
    for domain in sorted(set(str(value) for value in domains)):
        indices = [index for index, value in enumerate(domains) if str(value) == domain]
        if not indices:
            continue
        current_mask = mask[torch.as_tensor(indices, device=mask.device)]
        if int(current_mask.sum().item()) == 0:
            continue
        current_prediction = prediction[torch.as_tensor(indices, device=prediction.device)]
        current_target = target[torch.as_tensor(indices, device=target.device)]
        domain_losses.append(n6.masked_loss(current_prediction, current_target, current_mask).float())
    if not domain_losses:
        domain_loss = sample_loss.detach() * 0.0
        usable_domains = 0
    else:
        domain_loss = torch.stack(domain_losses).mean()
        usable_domains = len(domain_losses)
    weights = OBJECTIVE_WEIGHTS[objective]
    total = float(weights["sample"]) * sample_loss + float(weights["domain"]) * domain_loss
    return total, sample_loss, domain_loss, usable_domains


def source_domain_profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_domain: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk_rows = [{"domain": domain, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for domain, values in sorted(by_domain.items())]
    risks = np.asarray([row["risk_mape_percent"] for row in risk_rows], dtype=float)
    order = np.argsort(risks)[::-1]
    quartile_count = max(1, int(math.ceil(len(risks) / 4.0)))
    worst_domains = [risk_rows[int(index)]["domain"] for index in order[:quartile_count]]
    metrics = {
        "source_validation_domain_count": int(len(risks)),
        "dataset_macro_mape_percent": float(np.mean(risks)),
        "source_domain_risk_std_percent": float(np.std(risks)),
        "source_domain_risk_max_percent": float(np.max(risks)),
        "source_domain_risk_min_percent": float(np.min(risks)),
        "worst_quartile_count": int(quartile_count),
        "worst_quartile_mean_mape_percent": float(np.mean(risks[order[:quartile_count]])),
        "worst_domain": str(risk_rows[int(order[0])]["domain"]),
        "worst_quartile_domains": worst_domains,
    }
    return risk_rows, metrics


def source_domain_manifest(data: dict[str, np.ndarray], train_idx: np.ndarray, val_idx: np.ndarray, fold: str) -> dict[str, Any]:
    train_domains = sorted(set(str(value) for value in data["canonical_dataset_id"][train_idx]))
    val_domains = sorted(set(str(value) for value in data["canonical_dataset_id"][val_idx]))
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


def train_cell(fold: str, objective: str, seed: int, device: torch.device, output_root: Path, epochs_override: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, split_path = load_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    train_ds = n1a.AttributionDataset(data, train_idx, stats, INPUT_VARIANT)
    val_ds = n1a.AttributionDataset(data, val_idx, stats, INPUT_VARIANT)
    batch_size = n6.BATCH_SIZE
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model = n7.build_base(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(n6.QUERY_INDICES).long().to(device)
    run_epochs = int(epochs_override if epochs_override is not None else n6.EPOCHS)
    patience = min(int(n6.DIRECT_CONFIG["patience"]), run_epochs)
    run_root = output_root / objective / fold / f"seed{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "RUNNING",
        "protocol": "N8_1_SOURCE_DOMAIN_OPTIMIZATION_SCREENING",
        "objective": objective,
        "objective_weights": OBJECTIVE_WEIGHTS[objective],
        "objective_scope": "source-train batches only; source-validation used only for checkpoint selection",
        "fold": fold,
        "seed": seed,
        "input_variant": INPUT_VARIANT,
        "backbone": "N1-C0 GlobalConv + 4-layer Transformer",
        "decoder": "direct trajectory decoder",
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
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train()
        train_total = 0.0
        train_sample = 0.0
        train_domain = 0.0
        usable_domains = 0
        batches = 0
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                if objective == "E0_sample_ERM":
                    # Keep this branch identical to the locked sample-ERM baseline.
                    total_loss = n6.masked_loss(output.trajectory_queries, target_q, mask_q)
                    sample_loss = total_loss
                    domain_loss = total_loss.detach() * 0.0
                    batch_domains = 0
                else:
                    total_loss, sample_loss, domain_loss, batch_domains = objective_loss(output.trajectory_queries, target_q, mask_q, batch["dataset"], objective)
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_total += float(total_loss.detach().cpu())
            train_sample += float(sample_loss.detach().cpu())
            train_domain += float(domain_loss.detach().cpu())
            usable_domains += int(batch_domains)
            batches += 1
        _, val_metric, _, _ = n1a.evaluate(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        history_rows.append({"objective": objective, "fold": fold, "epoch": epoch, "train_loss": train_total / max(batches, 1), "sample_erm_loss": train_sample / max(batches, 1), "domain_mean_loss": train_domain / max(batches, 1), "mean_usable_domains_per_batch": usable_domains / max(batches, 1), **val_metric})
        print(json.dumps({"stage": "N8.1", "objective": objective, "fold": fold, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
        raise RuntimeError(f"N8.1 did not produce a best state: {objective}/{fold}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, diagnostics, _ = n1a.evaluate(model, val_loader, device, collect=False)
    risk_rows, risk_metrics = source_domain_profile(val_rows)
    write_csv(run_root / "training_history.csv", history_rows)
    write_csv(run_root / "validation_per_battery.csv", val_rows)
    write_csv(run_root / "source_domain_risk.csv", risk_rows)
    write_json(run_root / "validation_metrics.json", val_metric)
    write_json(run_root / "risk_profile.json", risk_metrics)
    manifest.update({
        "status": "COMPLETE",
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "best_validation_dataset_macro_mape_percent": best_metric,
        "selected_model_state_hash": tensor_state_hash(model),
        "checkpoint_artifact_retained": False,
        "finished_at": time.time(),
        "wall_time_seconds": time.time() - started,
        "outer_test_accessed": False,
    })
    write_json(run_root / "run_manifest.json", manifest)
    return {"objective": objective, "fold": fold, "seed": seed, "status": "COMPLETE", **val_metric, **risk_metrics, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}


def aggregate(rows: list[dict[str, Any]], output_root: Path, seed: int) -> dict[str, Any]:
    write_csv(output_root / "summary_per_fold.csv", rows)
    risk_all: list[dict[str, Any]] = []
    for path in sorted(output_root.glob("*/**/seed*/source_domain_risk.csv")):
        relative = path.relative_to(output_root).parts
        if len(relative) < 4:
            continue
        objective, fold, seed_dir = relative[0], relative[1], relative[2]
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for item in csv.DictReader(handle):
                risk_all.append({"objective": objective, "fold": fold, "seed": int(str(seed_dir).replace("seed", "")), **item})
    write_csv(output_root / "source_domain_risk_all.csv", risk_all)
    by_objective: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_objective.setdefault(str(row["objective"]), []).append(row)
    summary: list[dict[str, Any]] = []
    for objective in OBJECTIVES:
        values = by_objective.get(objective, [])
        item: dict[str, Any] = {"objective": objective, "fold_count": len(values), "seed": seed}
        for metric in ("dataset_macro_mape_percent", "source_domain_risk_std_percent", "source_domain_risk_max_percent", "worst_quartile_mean_mape_percent", "source_domain_risk_min_percent"):
            item[f"mean_{metric}"] = float(np.mean([float(row[metric]) for row in values])) if values else float("nan")
        item["outer_test_accessed"] = bool(any(str(row["outer_test_accessed"]).lower() == "true" for row in values))
        summary.append(item)
    write_csv(output_root / "summary_by_objective.csv", summary)
    e0_rows = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in by_objective.get("E0_sample_ERM", [])}
    e0_diff = {fold: value - EXPECTED_E0_FOLD_MPE[fold] for fold, value in e0_rows.items() if fold in EXPECTED_E0_FOLD_MPE}
    e0_gate = {
        "status": "PASS" if set(e0_rows) == set(EXPECTED_E0_FOLD_MPE) and max(abs(value) for value in e0_diff.values()) <= 1e-9 and abs(float(np.mean(list(e0_rows.values()))) - EXPECTED_E0_MEAN) <= 1e-9 else "FAIL",
        "expected_mean_dataset_macro_mape_percent": EXPECTED_E0_MEAN,
        "observed_mean_dataset_macro_mape_percent": float(np.mean(list(e0_rows.values()))) if e0_rows else float("nan"),
        "mean_difference_pp": float(np.mean(list(e0_rows.values())) - EXPECTED_E0_MEAN) if e0_rows else float("nan"),
        "expected_fold_values": EXPECTED_E0_FOLD_MPE,
        "observed_fold_values": e0_rows,
        "fold_difference_pp": e0_diff,
        "max_abs_fold_difference_pp": max(abs(value) for value in e0_diff.values()) if e0_diff else float("nan"),
        "tolerance_pp": 1e-9,
        "reference": "N8A D0_lambda_0 / N7 P0_RANDOM direct baseline",
    }
    write_json(output_root / "E0_REPRODUCTION_GATE.json", e0_gate)
    contrasts: list[dict[str, Any]] = []
    e0_summary = next((item for item in summary if item["objective"] == "E0_sample_ERM"), None)
    if e0_summary is not None:
        for item in summary:
            if item["objective"] == "E0_sample_ERM":
                continue
            contrasts.append({
                "objective": item["objective"],
                "mean_mape_gain_pp_vs_E0": float(e0_summary["mean_dataset_macro_mape_percent"] - item["mean_dataset_macro_mape_percent"]),
                "mean_risk_std_change_pp_vs_E0": float(item["mean_source_domain_risk_std_percent"] - e0_summary["mean_source_domain_risk_std_percent"]),
                "mean_risk_max_change_pp_vs_E0": float(item["mean_source_domain_risk_max_percent"] - e0_summary["mean_source_domain_risk_max_percent"]),
                "mean_worst_quartile_change_pp_vs_E0": float(item["mean_worst_quartile_mean_mape_percent"] - e0_summary["mean_worst_quartile_mean_mape_percent"]),
            })
    write_csv(output_root / "contrasts_vs_E0.csv", contrasts)
    completion = {
        "status": "COMPLETE" if e0_gate["status"] == "PASS" and all(int(item["fold_count"]) == len(FOLDS) for item in summary) else "INCOMPLETE_OR_GATE_FAIL",
        "protocol": "N8_1_SOURCE_DOMAIN_OPTIMIZATION_SCREENING",
        "seed": seed,
        "folds": list(FOLDS),
        "objectives": list(OBJECTIVES),
        "outer_test_accessed": False,
        "training_performed": True,
        "e0_reproduction_gate": e0_gate["status"],
        "risk_metrics": ["source_domain_risk_std_percent", "source_domain_risk_max_percent", "worst_quartile_mean_mape_percent"],
    }
    write_json(output_root / "N8_1_COMPLETION.json", completion)
    return {"summary": summary, "contrasts": contrasts, "e0_gate": e0_gate, "completion": completion}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--objectives", nargs="*", default=list(OBJECTIVES))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    if not args.folds or not set(args.folds).issubset(set(FOLDS)):
        raise SystemExit(f"folds must be a non-empty subset of {FOLDS}")
    if not args.objectives or not set(args.objectives).issubset(set(OBJECTIVES)):
        raise SystemExit(f"objectives must be a non-empty subset of {OBJECTIVES}")
    output_root = SMOKE_OUT if args.smoke else FORMAL_OUT
    if args.aggregate_only:
        summary_path = output_root / "summary_per_fold.csv"
        if not summary_path.is_file():
            raise SystemExit(f"missing summary file: {summary_path}")
        with summary_path.open(encoding="utf-8-sig", newline="") as handle:
            existing_rows = list(csv.DictReader(handle))
        result = aggregate(existing_rows, output_root, args.seed)
        print(json.dumps(result["completion"], ensure_ascii=False, indent=2), flush=True)
        return 0
    if args.smoke:
        args.folds = [args.folds[0]]
        args.objectives = [args.objectives[0]]
    epochs = 2 if args.smoke else args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    for objective in args.objectives:
        for fold in args.folds:
            rows.append(train_cell(fold, objective, args.seed, device, output_root, epochs))
    if not args.smoke and set(args.folds) == set(FOLDS) and set(args.objectives) == set(OBJECTIVES):
        result = aggregate(rows, output_root, args.seed)
        print(json.dumps(result["completion"], ensure_ascii=False, indent=2), flush=True)
    else:
        write_csv(output_root / "smoke_summary.csv", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
