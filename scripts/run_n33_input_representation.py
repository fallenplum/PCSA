"""N33 input representation attribution runner.

The runner reuses the locked N32/N14 data construction and evaluation path,
while changing only the local curve representation.  P1 is a six-cell,
four-task, one-seed screen.  P2 is opened only by the saved P1 decision and
adds seeds 42 and 3407 for all six cells and all matched controls.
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
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n14_source_holdout_coordinates as n14
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n32_local_cycle_attribution as n32
from src.models.n33_input_representation import N33InputRepresentationModel

LOCK_PATH = ROOT / "configs" / "N33_INPUT_REPRESENTATION_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "n33_input_representation"
TASKS = tuple(LOCK["tasks"])
CELLS = tuple(LOCK["cells"])
P1_SEED = int(LOCK["p1_seed"])
SEEDS = tuple(int(v) for v in LOCK["seeds"])
CONTEXT = int(LOCK["context_cycles"])
HORIZON = int(LOCK["horizon"])
QUERY_INDICES = np.asarray(n6.QUERY_INDICES, dtype=np.int64)
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
LOCK_SHA = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("status\nEMPTY\n", encoding="utf-8-sig")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class N33Dataset(n32.N32Dataset):
    pass


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def evaluate(model: N33InputRepresentationModel, loader: DataLoader, device: torch.device, label: str):
    return n32.evaluate(model, loader, device, label)


def split_audit(task: dict[str, str], data: dict[str, np.ndarray], train: np.ndarray, val: np.ndarray, inner: np.ndarray) -> dict[str, Any]:
    return n32.split_audit(task, data, train, val, inner)


def train_fit(task: dict[str, str], seed: int, cell: str, device: torch.device, stage: str, epochs: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, inner_idx, corpus_path = n14.load_task(task)
    audit = split_audit(task, data, train_idx, val_idx, inner_idx)
    # N32's canonical fold-local normalization is defined in the candidate
    # screen module; N1A wraps it but does not re-export ``fit_stats``.
    stats = n1.fit_stats(data, train_idx)
    train_ds = N33Dataset(data, train_idx, stats, "N1A-V4_SOH_RAW")
    val_ds = N33Dataset(data, val_idx, stats, "N1A-V4_SOH_RAW")
    batch_size = int(LOCK["optimizer"]["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    base = n7.build_base(device)
    model = N33InputRepresentationModel(cell, base).to(device)
    shared_hash = n32.core_hash(model.base)
    params = int(sum(p.numel() for p in model.parameters()))
    active = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    task_dir = OUT / stage / cell / task_name(task) / f"seed{seed}"
    task_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = task_dir / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("status") == "COMPLETE" and old.get("lock_sha256") == LOCK_SHA and old.get("runner_sha256") == SCRIPT_SHA:
            return old["summary_row"]
        if old.get("status") == "COMPLETE":
            raise RuntimeError(f"stale N33 artifact at {task_dir}")
    manifest = {
        "status": "RUNNING", "protocol": LOCK["protocol"], "stage": stage,
        "cell": cell, "task": task, "seed": seed, "lock_sha256": LOCK_SHA,
        "runner_sha256": SCRIPT_SHA, "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "split_audit": audit, "shared_core_initial_hash": shared_hash,
        "parameter_count_total": params, "active_parameter_count": active,
        "outer_target_accessed": False, "inner_holdout_used_for_training": False,
        "inner_holdout_used_for_selection": False, "checkpoint_artifact_retained": False,
        "started_at": time.time(),
    }
    write_json(manifest_path, manifest)
    opt = LOCK["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt["learning_rate"]), weight_decay=float(opt["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    qidx = torch.as_tensor(QUERY_INDICES, dtype=torch.long, device=device)
    max_epochs = int(epochs if epochs is not None else opt["epochs"])
    patience = min(int(opt["patience"]), max_epochs)
    best_value, best_epoch, stale = math.inf, -1, 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    order_hashes: list[dict[str, Any]] = []
    grad_rows: list[dict[str, Any]] = []
    started = time.time()
    peak_mem = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_indices: list[int] = []
        losses: list[float] = []
        for raw in train_loader:
            batch = batch_to_device(raw, device)
            epoch_indices.extend(int(v) for v in batch["source_index"].cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                queries, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
                loss = n6.masked_loss(queries, target_q, mask_q)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite training loss in {cell}/{task_name(task)}/{seed}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            branch_norm = 0.0
            if cell != "B0_SADT":
                for name, parameter in model.named_parameters():
                    if name.endswith("output_projection.weight") and parameter.grad is not None:
                        branch_norm += float(parameter.grad.detach().float().norm().cpu())
            grad_rows.append({"epoch": epoch, "local_output_projection_grad_norm": branch_norm})
            nn.utils.clip_grad_norm_(model.parameters(), float(opt["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(epoch_indices, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(epoch_indices)})
        _, val_metric, val_diag = evaluate(model, val_loader, device, "source_validation")
        current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **val_metric, **{f"diag_{k}": v for k, v in val_diag.items() if isinstance(v, (int, float))}})
        if device.type == "cuda":
            peak_mem = max(peak_mem, int(torch.cuda.max_memory_allocated(device)))
        print(json.dumps({"stage": "N33_" + stage, "cell": cell, "task": task_name(task), "seed": seed, "epoch": epoch, "source_val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("N33 has no selected state")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, val_diag = evaluate(model, val_loader, device, "source_validation_selected")
    risk_rows, risk = n32.source_risk(val_rows)
    inner_ds = N33Dataset(data, inner_idx, stats, "N1A-V4_SOH_RAW")
    inner_loader = DataLoader(inner_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    inner_rows, inner_metric, inner_diag = evaluate(model, inner_loader, device, "inner_holdout_one_shot")
    selected_hash = n32.tensor_hash(model)
    row = {
        "cell": cell, "task": task_name(task), "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": seed,
        "status": "COMPLETE", "source_val_mape_percent": val_metric["dataset_macro_mape_percent"],
        "inner_holdout_mape_percent": inner_metric["dataset_macro_mape_percent"], "best_epoch": best_epoch,
        "epochs_ran": len(history), "parameter_count_total": params, "active_parameter_count": active,
        "shared_core_initial_hash": shared_hash, "selected_model_state_sha256": selected_hash,
        "wall_time_seconds": time.time() - started, "peak_gpu_memory_bytes": peak_mem,
        "branch_grad_nonzero_steps": int(sum(r["local_output_projection_grad_norm"] > 1e-12 for r in grad_rows)),
        "branch_grad_max": float(max((r["local_output_projection_grad_norm"] for r in grad_rows), default=0.0)),
    }
    write_csv(task_dir / "training_history.csv", history)
    write_json(task_dir / "training_order_hashes.json", {"epochs": order_hashes, "same_loader_seed": seed})
    write_csv(task_dir / "source_validation_per_battery.csv", val_rows)
    write_csv(task_dir / "inner_holdout_per_battery.csv", inner_rows)
    write_csv(task_dir / "source_domain_risk.csv", risk_rows)
    write_csv(task_dir / "branch_gradient_audit.csv", grad_rows)
    write_json(task_dir / "source_validation_metrics.json", val_metric)
    write_json(task_dir / "inner_holdout_metrics.json", inner_metric)
    write_json(task_dir / "source_risk_profile.json", risk)
    write_json(task_dir / "branch_diagnostics.json", {"source_validation": val_diag, "inner_holdout": inner_diag, "selected_state": {"cell": cell}})
    manifest.update({"status": "COMPLETE", "summary_row": row, "best_epoch": best_epoch, "epochs_ran": len(history), "selected_model_state_sha256": selected_hash, "inner_holdout_evaluated_after_selection": True, "finished_at": time.time()})
    write_json(manifest_path, manifest)
    return row


def compare(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    a = {(r["task"], int(r["seed"])): float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == left}
    b = {(r["task"], int(r["seed"])): float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == right}
    pairs = [{"task": t, "seed": s, "gain_pp": a[(t, s)] - b[(t, s)]} for t, s in sorted(set(a) & set(b))]
    task_gains = {t: float(np.mean([p["gain_pp"] for p in pairs if p["task"] == t])) for t in sorted({p["task"] for p in pairs})}
    seed_gains = {str(s): float(np.mean([p["gain_pp"] for p in pairs if p["seed"] == s])) for s in sorted({p["seed"] for p in pairs})}
    return {"left": left, "right": right, "pair_count": len(pairs), "mean_gain_pp": float(np.mean([p["gain_pp"] for p in pairs])) if pairs else None, "positive_pairs": int(sum(p["gain_pp"] > 0 for p in pairs)), "task_mean_gain_pp": task_gains, "seed_mean_gain_pp": seed_gains, "positive_tasks": int(sum(v > 0 for v in task_gains.values())), "positive_seed_means": int(sum(v > 0 for v in seed_gains.values())), "worst_task_gain_pp": float(min(task_gains.values())) if task_gains else None, "pairs": pairs}


COMPARISONS = (
    ("B0_SADT", "M0_NULL_POS"),
    ("M0_NULL_POS", "C1_ABS_POS"),
    ("C1_ABS_POS", "C2_ABS_NOPOS"),
    ("C1_ABS_POS", "C3_DELTA_POS"),
    ("C3_DELTA_POS", "C4_DELTA_NOPOS"),
    ("C2_ABS_NOPOS", "C4_DELTA_NOPOS"),
    ("B0_SADT", "C1_ABS_POS"),
    ("B0_SADT", "C2_ABS_NOPOS"),
    ("B0_SADT", "C3_DELTA_POS"),
    ("B0_SADT", "C4_DELTA_NOPOS"),
)


def aggregate(stage: str, rows: list[dict[str, Any]], previous: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    all_rows = list(previous or []) + list(rows)
    stage_dir = OUT / stage
    write_csv(stage_dir / "per_task_seed.csv", all_rows)
    summary = []
    for cell in CELLS:
        vals = [float(r["inner_holdout_mape_percent"]) for r in all_rows if r["cell"] == cell]
        summary.append({"cell": cell, "fits": len(vals), "inner_holdout_macro_mape_percent": float(np.mean(vals)) if vals else None, "parameter_count_total": next((r["parameter_count_total"] for r in all_rows if r["cell"] == cell), None), "active_parameter_count": next((r["active_parameter_count"] for r in all_rows if r["cell"] == cell), None)})
    write_csv(OUT / "summary_by_cell.csv", summary)
    comparisons = [compare(all_rows, left, right) for left, right in COMPARISONS]
    write_csv(OUT / "paired_effects.csv", [pair for item in comparisons for pair in item["pairs"]])
    by_key = {(item["left"], item["right"]): item for item in comparisons}
    p = LOCK["p1_gates"] if stage == "P1" else LOCK["p2_gates"]
    decision: dict[str, Any] = {"stage": stage, "fits": len(all_rows), "expected_fits": 24 if stage == "P1" else 72, "comparisons": [{k: v for k, v in item.items() if k != "pairs"} for item in comparisons], "outer_target_accessed": False}
    if stage == "P1":
        pos_abs = by_key[("C1_ABS_POS", "C2_ABS_NOPOS")]
        pos_delta = by_key[("C3_DELTA_POS", "C4_DELTA_NOPOS")]
        relative = by_key[("C1_ABS_POS", "C3_DELTA_POS")]
        cap = by_key[("M0_NULL_POS", "C1_ABS_POS")]
        candidate_abs = cap["mean_gain_pp"] is not None and cap["mean_gain_pp"] >= p["capacity_corrected_gain_min_pp"] and cap["positive_tasks"] >= p["capacity_corrected_positive_tasks_min"]
        pos_pass = pos_abs["mean_gain_pp"] is not None and pos_abs["mean_gain_pp"] >= p["position_gain_min_pp"] and pos_abs["positive_tasks"] >= p["position_positive_tasks_min"]
        delta_pos_pass = pos_delta["mean_gain_pp"] is not None and pos_delta["mean_gain_pp"] >= p["position_gain_min_pp"] and pos_delta["positive_tasks"] >= p["position_positive_tasks_min"]
        rel_pass = relative["mean_gain_pp"] is not None and relative["mean_gain_pp"] >= p["relative_gain_min_pp"] and relative["positive_tasks"] >= p["relative_positive_tasks_min"]
        worst = min(item["worst_task_gain_pp"] for item in (cap, pos_abs, pos_delta, relative) if item["worst_task_gain_pp"] is not None)
        position_candidate = bool(candidate_abs and pos_pass and worst >= -p["worst_task_retreat_pp_max"])
        relative_candidate = bool(candidate_abs and rel_pass and delta_pos_pass and worst >= -p["worst_task_retreat_pp_max"])
        decision.update({"status": "POSITION_AND_RELATIVE_P1_PASS" if position_candidate and relative_candidate else "POSITION_P1_PASS" if position_candidate else "RELATIVE_P1_PASS" if relative_candidate else "N33_STOP_AFTER_P1", "capacity_control_pass": bool(candidate_abs), "position_gate_pass": bool(position_candidate), "relative_gate_pass": bool(relative_candidate), "p2_allowed": bool(position_candidate or relative_candidate)})
    else:
        candidates = [by_key[("B0_SADT", "C1_ABS_POS")], by_key[("B0_SADT", "C3_DELTA_POS")]]
        controls = [by_key[("M0_NULL_POS", "C1_ABS_POS")], by_key[("C1_ABS_POS", "C3_DELTA_POS")]]
        main_pass = all(item["mean_gain_pp"] is not None and item["mean_gain_pp"] >= p["candidate_gain_vs_b0_min_pp"] and item["positive_pairs"] >= p["candidate_positive_pairs_min"] and item["positive_tasks"] >= p["candidate_positive_task_means_min"] and item["positive_seed_means"] >= p["candidate_positive_seed_means_min"] for item in candidates)
        control_pass = all(item["mean_gain_pp"] is not None and item["mean_gain_pp"] >= p["matched_control_gain_min_pp"] and item["positive_pairs"] >= p["matched_control_positive_pairs_min"] and item["positive_tasks"] >= p["matched_control_positive_task_means_min"] for item in controls)
        decision.update({"status": "N33_CANDIDATE_READY_FOR_EXTERNAL_VALIDATION" if main_pass and control_pass else "N33_STOP_AFTER_P2", "main_gate_pass": bool(main_pass), "matched_control_gate_pass": bool(control_pass), "outer_test_run": False})
    write_json(OUT / f"N33_{stage}_DECISION.json", decision)
    write_csv(OUT / "per_horizon.csv", horizon_rows_from_runs(all_rows))
    write_csv(OUT / "per_source_domain.csv", source_domain_rows_from_runs(all_rows))
    write_csv(OUT / "per_battery.csv", battery_rows_from_runs(all_rows))
    return decision


def read_run_rows(stage: str) -> list[dict[str, Any]]:
    path = OUT / stage / "per_task_seed.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [{k: (int(v) if k == "seed" else float(v) if k in {"inner_holdout_mape_percent", "source_val_mape_percent"} else v) for k, v in row.items()} for row in csv.DictReader(handle)]


def horizon_rows_from_runs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        path = OUT / "P1" / str(row["cell"]) / str(row["task"]) / f"seed{row['seed']}" / "inner_holdout_per_battery.csv"
        if not path.is_file():
            path = OUT / "P2" / str(row["cell"]) / str(row["task"]) / f"seed{row['seed']}" / "inner_holdout_per_battery.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for item in csv.DictReader(handle):
                out.append({"cell": row["cell"], "task": row["task"], "seed": row["seed"], "dataset": item.get("dataset"), "battery_id": item.get("battery_id"), **{k: item[k] for k in item if k.startswith("tau") or k.startswith("window_")}})
    return out


def source_domain_rows_from_runs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        for stage in ("P1", "P2"):
            path = OUT / stage / str(row["cell"]) / str(row["task"]) / f"seed{row['seed']}" / "source_domain_risk.csv"
            if path.is_file():
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    out.extend({"cell": row["cell"], "task": row["task"], "seed": row["seed"], **item} for item in csv.DictReader(handle))
                break
    return out


def battery_rows_from_runs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        for stage in ("P1", "P2"):
            path = OUT / stage / str(row["cell"]) / str(row["task"]) / f"seed{row['seed']}" / "inner_holdout_per_battery.csv"
            if path.is_file():
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    out.extend({"cell": row["cell"], "task": row["task"], "seed": row["seed"], **item} for item in csv.DictReader(handle))
                break
    return out


def run_stage(stage: str, seeds: tuple[int, ...], device: torch.device, args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    for cell in CELLS:
        for task in TASKS:
            for seed in seeds:
                rows.append(train_fit(task, seed, cell, device, stage, args.epochs))
    if stage == "P1":
        decision = aggregate("P1", rows)
        write_json(OUT / "P1_COMPLETION.json", {"status": "COMPLETE", "fits": len(rows), "expected_fits": 24, "outer_target_accessed": False})
        return 0
    previous = read_run_rows("P1")
    aggregate("P2", rows, previous=previous)
    write_json(OUT / "P2_COMPLETION.json", {"status": "COMPLETE", "new_fits": len(rows), "expected_fits": 48, "outer_target_accessed": False})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["p1", "p2"], default="p1")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "ENVIRONMENT.json", {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device), "lock_sha256": LOCK_SHA, "runner_sha256": SCRIPT_SHA})
    if args.stage == "p2":
        p1_decision_path = OUT / "N33_P1_DECISION.json"
        if not p1_decision_path.is_file() or not json.loads(p1_decision_path.read_text(encoding="utf-8")).get("p2_allowed", False):
            write_json(OUT / "P2_NOT_RUN_UPSTREAM_GATE_FAILED.json", {"status": "NOT_RUN_UPSTREAM_GATE_FAILED", "reason": "N33 P1 did not open a preregistered candidate"})
            return 0
        return run_stage("P2", (42, 3407), device, args)
    return run_stage("P1", (P1_SEED,), device, args)


if __name__ == "__main__":
    raise SystemExit(main())
