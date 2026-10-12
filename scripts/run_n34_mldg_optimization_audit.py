"""N34: fixed SADT optimization audit using source-domain MLDG.

This runner changes only the source-domain risk estimator/optimization.  The
SADT model, target loss, source-validation selection and sealed outer protocol
are inherited from N33.  E1 is the no-inner-update control; E2 is the true
second-order MLDG objective.  No checkpoints or dense predictions are kept.
"""
from __future__ import annotations

import argparse
import csv
import contextlib
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from torch.utils.data import DataLoader, default_collate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n14_source_holdout_coordinates as n14
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n32_local_cycle_attribution as n32
from src.models.n33_input_representation import N33InputRepresentationModel

LOCK_PATH = Path(os.environ.get("N34_LOCK_PATH", str(ROOT / "configs" / "N34_MLDG_OPTIMIZATION_LOCK.json")))
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = Path(os.environ.get("N34_OUT", str(ROOT / "results" / "n34_mldg_optimization")))
TASKS = tuple(LOCK["tasks"])
CELLS = tuple(LOCK["cells"])
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
LOCK_SHA = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
QIDX_NP = np.asarray(n6.QUERY_INDICES, dtype=np.int64)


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
        out = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        out.writeheader(); out.writerows(rows)


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def set_seed(seed: int) -> None:
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


@contextlib.contextmanager
def math_sdp():
    """Use the differentiable SDPA math kernel for MLDG's double backward."""
    if torch.cuda.is_available():
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            yield
    else:
        yield


def loss_for(model: nn.Module, batch: dict[str, Any], device: torch.device, parameters: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
    qidx = torch.as_tensor(QIDX_NP, dtype=torch.long, device=device)
    with math_sdp():
        if parameters is None:
            queries, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
        else:
            buffers = dict(model.named_buffers())
            queries, _ = functional_call(model, (parameters, buffers), (batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"]))
    target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
    return n6.masked_loss(queries, target_q, mask_q)


def episode_batches(data: dict[str, np.ndarray], train_idx: np.ndarray, seed: int, epoch: int) -> list[np.ndarray]:
    domains = np.asarray(sorted(set(data["canonical_dataset_id"][train_idx].astype(str))))
    if len(domains) != int(LOCK["sampling"]["domain_count"]):
        raise RuntimeError(f"expected eight source domains, found {domains.tolist()}")
    rng = np.random.default_rng(int(seed) + 1000003 * int(epoch))
    per_domain = int(LOCK["sampling"]["samples_per_domain_per_batch"])
    steps = int(math.ceil(len(train_idx) / int(LOCK["optimizer"]["batch_size"])))
    pools = {d: train_idx[data["canonical_dataset_id"][train_idx].astype(str) == d] for d in domains}
    all_batches: list[np.ndarray] = []
    for _ in range(steps):
        parts = [rng.choice(pools[d], size=per_domain, replace=True) for d in domains]
        all_batches.append(np.concatenate(parts).astype(np.int64))
    return all_batches


def split_episode(batch_indices: np.ndarray, data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    domains = np.asarray(sorted(set(data["canonical_dataset_id"][batch_indices].astype(str))))
    if len(domains) != 8 or len(batch_indices) != 32:
        raise RuntimeError("invalid domain-uniform episode")
    return batch_indices[:16], batch_indices[16:]


def make_batch(ds: n32.N32Dataset, indices: np.ndarray, device: torch.device) -> dict[str, Any]:
    return batch_to_device(default_collate([ds[int(i)] for i in indices]), device)


def state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def train_fit(task: dict[str, str], seed: int, cell: str, device: torch.device, epochs: int | None) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, inner_idx, corpus = n14.load_task(task)
    stats = n1.fit_stats(data, train_idx)
    train_ds = n32.N32Dataset(data, train_idx, stats, "N1A-V4_SOH_RAW")
    val_ds = n32.N32Dataset(data, val_idx, stats, "N1A-V4_SOH_RAW")
    inner_ds = n32.N32Dataset(data, inner_idx, stats, "N1A-V4_SOH_RAW")
    batch_size = int(LOCK["optimizer"]["batch_size"])
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    inner_loader = DataLoader(inner_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    base = n7.build_base(device)
    model = N33InputRepresentationModel("B0_SADT", base).to(device)
    params = int(sum(p.numel() for p in model.parameters()))
    initial_hash = n32.core_hash(model.base)
    run_dir = OUT / cell / task_name(task) / f"seed{seed}"
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("status") == "COMPLETE" and old.get("lock_sha256") == LOCK_SHA and old.get("runner_sha256") == SCRIPT_SHA:
            return old["summary_row"]
        if old.get("status") == "COMPLETE": raise RuntimeError(f"stale result at {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, {"status": "RUNNING", "protocol": LOCK["protocol"], "cell": cell, "task": task, "seed": seed, "lock_sha256": LOCK_SHA, "runner_sha256": SCRIPT_SHA, "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(), "outer_target_accessed": False, "inner_holdout_used_for_training": False, "checkpoint_retained": False, "initial_core_hash": initial_hash, "parameter_count_total": params, "started_at": time.time()})
    opt_cfg = LOCK["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt_cfg["learning_rate"]), weight_decay=float(opt_cfg["weight_decay"]))
    max_epochs = int(epochs if epochs is not None else opt_cfg["epochs"]); patience = min(int(opt_cfg["patience"]), max_epochs)
    best_value, best_epoch, stale = math.inf, -1, 0; best_state = None
    history: list[dict[str, Any]] = []; order_hashes: list[dict[str, Any]] = []; step_rows: list[dict[str, Any]] = []
    started = time.time(); peak_mem = 0
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, max_epochs + 1):
        model.train(); losses = []; epoch_indices: list[int] = []; grad_norms = []; virtual_norms = []
        batches = episode_batches(data, train_idx, seed, epoch)
        for batch_indices in batches:
            support_i, query_i = split_episode(batch_indices, data)
            support = make_batch(train_ds, np.searchsorted(train_idx, support_i), device)
            query = make_batch(train_ds, np.searchsorted(train_idx, query_i), device)
            epoch_indices.extend(int(x) for x in batch_indices)
            optimizer.zero_grad(set_to_none=True)
            if cell == "E0_SAMPLE_ERM_FP32":
                # A precision control: same number of samples as an episode, ordinary sample ERM.
                full = make_batch(train_ds, np.searchsorted(train_idx, batch_indices), device)
                loss = loss_for(model, full, device)
                loss.backward()
                objective_type = "sample_erm"
            else:
                named = dict(model.named_parameters())
                ptuple = tuple(named.values())
                support_loss = loss_for(model, support, device)
                grads = torch.autograd.grad(support_loss, ptuple, create_graph=True, allow_unused=True)
                alpha = float(LOCK["mldg"]["alpha"]) if cell == "E2_DOMAIN_UNIFORM_MLDG" else 0.0
                updated = {name: p + alpha * (g if g is not None else torch.zeros_like(p)) for (name, p), g in zip(named.items(), grads)}
                query_loss = loss_for(model, query, device, updated)
                loss = 0.5 * support_loss + 0.5 * query_loss
                loss.backward()
                objective_type = "domain_uniform_mldg" if cell == "E2_DOMAIN_UNIFORM_MLDG" else "domain_uniform_erm_alpha0"
                virtual_norms.append(float(torch.sqrt(sum(((g if g is not None else torch.zeros_like(p)) ** 2).sum() for p, g in zip(ptuple, grads))).detach().cpu()))
            nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg["gradient_clip_norm"]))
            grad_norms.append(float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).cpu()))
            optimizer.step(); losses.append(float(loss.detach().cpu()))
            step_rows.append({"epoch": epoch, "objective": objective_type, "support_domains": sorted(set(data["canonical_dataset_id"][support_i].astype(str))), "query_domains": sorted(set(data["canonical_dataset_id"][query_i].astype(str))), "support_count": len(support_i), "query_count": len(query_i), "loss": float(loss.detach().cpu())})
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(epoch_indices, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(epoch_indices), "episode_schedule_sha256": hashlib.sha256(np.asarray(batches, dtype=np.int64).tobytes()).hexdigest()})
        _, val_metric, val_diag = n32.evaluate(model, val_loader, device, "source_validation")
        current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "virtual_grad_norm": float(np.mean(virtual_norms)) if virtual_norms else 0.0, "outer_grad_norm": float(np.mean(grad_norms)), **val_metric})
        if device.type == "cuda": peak_mem = max(peak_mem, int(torch.cuda.max_memory_allocated(device)))
        print(json.dumps({"stage": "N34", "cell": cell, "task": task_name(task), "seed": seed, "epoch": epoch, "source_val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience: break
    if best_state is None: raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, _ = n32.evaluate(model, val_loader, device, "source_validation_selected")
    risk_rows, risk = n32.source_risk(val_rows)
    inner_rows, inner_metric, _ = n32.evaluate(model, inner_loader, device, "inner_holdout_one_shot")
    selected_hash = state_hash(model)
    row = {"cell": cell, "task": task_name(task), "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": seed, "status": "COMPLETE", "source_val_mape_percent": val_metric["dataset_macro_mape_percent"], "inner_holdout_mape_percent": inner_metric["dataset_macro_mape_percent"], "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count_total": params, "shared_core_initial_hash": initial_hash, "selected_model_state_sha256": selected_hash, "wall_time_seconds": time.time() - started, "peak_gpu_memory_bytes": peak_mem}
    write_csv(run_dir / "training_history.csv", history); write_json(run_dir / "training_order_hashes.json", {"epochs": order_hashes, "same_episode_schedule_across_cells": True, "seed": seed}); write_csv(run_dir / "optimization_steps.csv", step_rows)
    write_csv(run_dir / "source_validation_per_battery.csv", val_rows); write_csv(run_dir / "inner_holdout_per_battery.csv", inner_rows); write_csv(run_dir / "source_domain_risk.csv", risk_rows)
    write_json(run_dir / "source_validation_metrics.json", val_metric); write_json(run_dir / "inner_holdout_metrics.json", inner_metric); write_json(run_dir / "source_risk_profile.json", risk)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")); manifest.update({"status": "COMPLETE", "summary_row": row, "best_epoch": best_epoch, "epochs_ran": len(history), "selected_model_state_sha256": selected_hash, "finished_at": time.time()}); write_json(manifest_path, manifest)
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by = {}
    for cell in CELLS:
        vals = [float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == cell]
        by[cell] = {"fits": len(vals), "mean_inner_holdout_mape_percent": float(np.mean(vals)) if vals else None, "std_inner_holdout_mape_percent": float(np.std(vals, ddof=1)) if len(vals) > 1 else None}
    pairs = []
    for task in sorted(set(r["task"] for r in rows)):
        a = next((r for r in rows if r["task"] == task and r["cell"] == "E1_DOMAIN_UNIFORM_ERM"), None); b = next((r for r in rows if r["task"] == task and r["cell"] == "E2_DOMAIN_UNIFORM_MLDG"), None)
        if a and b: pairs.append({"task": task, "seed": int(a["seed"]), "gain_pp_E1_minus_E2": float(a["inner_holdout_mape_percent"]) - float(b["inner_holdout_mape_percent"])})
    task_gain = {t: float(np.mean([p["gain_pp_E1_minus_E2"] for p in pairs if p["task"] == t])) for t in sorted(set(p["task"] for p in pairs))}
    return {"cells": by, "E2_vs_E1": {"pair_count": len(pairs), "mean_gain_pp": float(np.mean([p["gain_pp_E1_minus_E2"] for p in pairs])) if pairs else None, "positive_pairs": int(sum(p["gain_pp_E1_minus_E2"] > 0 for p in pairs)), "task_mean_gain_pp": task_gain, "positive_tasks": int(sum(v > 0 for v in task_gain.values())), "worst_task_gain_pp": float(min(task_gain.values())) if task_gain else None, "pairs": pairs}}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--seed", type=int, default=int(LOCK["seed_screen"])); parser.add_argument("--epochs", type=int, default=None); parser.add_argument("--task", type=int, default=None); parser.add_argument("--cell", action="append", choices=CELLS); args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cells = tuple(args.cell or CELLS); tasks = (TASKS[args.task],) if args.task is not None else TASKS
    rows = []
    for task in tasks:
        for cell in cells:
            rows.append(train_fit(task, args.seed, cell, device, args.epochs))
            write_csv(OUT / "per_task_seed.csv", rows)
    existing = []
    for path in OUT.glob("*/outer_*/*/run_manifest.json"):
        try:
            item = json.loads(path.read_text(encoding="utf-8"));
            if item.get("status") == "COMPLETE": existing.append(item["summary_row"])
        except Exception: pass
    write_csv(OUT / "per_task_seed.csv", existing); write_json(OUT / "summary.json", summarize(existing)); print(json.dumps({"status": "COMPLETE", "device": str(device), "summary": summarize(existing)}, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
