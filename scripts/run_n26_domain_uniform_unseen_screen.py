"""N26: domain-uniform sampling on source-internal unseen domains.

Only the source-train sampler differs from locked N14 H0.  The encoder,
direct anchored head, loss, optimizer, validation selection and data boundary
are retained.  Inner holdout batteries are evaluated once after selection.
"""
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
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n14_source_holdout_coordinates as n14

LOCK_PATH = ROOT / "configs" / "N26_DOMAIN_UNIFORM_UNSEEN_SCREEN_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
LOCK_HASH = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
SCRIPT_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
OUT = ROOT / "results" / "n26_domain_uniform_unseen_screen"
SMOKE_MARKER = ROOT / "results" / "n26_domain_uniform_unseen_screen_smoke"
TASKS = tuple(LOCK["development_tasks"])
SEEDS = tuple(int(x) for x in LOCK["seeds"])
BASE_CELL = "I0_H0_REUSED"
CANDIDATE_CELL = "I1_DOMAIN_UNIFORM"
CELLS = (BASE_CELL, CANDIDATE_CELL)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def model_hash(module: nn.Module) -> str:
    return n14.shared.tensor_state_hash(module)


def base_manifest(task: dict[str, str], seed: int) -> tuple[dict[str, Any], Path]:
    path = n14.OUT / "I0_ABSOLUTE_PREFIX" / task_name(task) / f"seed{seed}" / "run_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing locked H0 control: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "COMPLETE" or payload.get("lock_sha256") != n14.LOCK_HASH or payload.get("runner_sha256") != n14.SCRIPT_HASH:
        raise RuntimeError(f"stale or incomplete H0 control: {path}")
    return payload, path


def id_hash(data: dict[str, np.ndarray], indices: np.ndarray) -> str:
    return hashlib.sha256("\n".join(str(v) for v in data["file_name"][indices]).encode()).hexdigest()


class H0Model(nn.Module):
    """Exact N14 I0 model wrapper, kept for identical forward/evaluation path."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.cell = CANDIDATE_CELL
        self.base = n7.build_base(device)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, soh_prefix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.base(curves, physical, cycle_mask)
        return output.trajectory_queries, torch.zeros_like(output.trajectory_queries)


def domain_sampler(data: dict[str, np.ndarray], train_idx: np.ndarray, seed: int) -> tuple[WeightedRandomSampler, dict[str, Any]]:
    domains = data["canonical_dataset_id"][train_idx].astype(str)
    unique, counts = np.unique(domains, return_counts=True)
    count_by_domain = {str(d): int(c) for d, c in zip(unique, counts)}
    weights = np.asarray([1.0 / count_by_domain[str(d)] for d in domains], dtype=np.float64)
    # A separate generator makes the sampling protocol explicit and resumable.
    generator = torch.Generator().manual_seed(int(seed))
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(train_idx), replacement=True, generator=generator)
    return sampler, {"domain_counts_train": count_by_domain, "weight_rule": "1/N_domain(train)", "num_samples_per_epoch": int(len(train_idx)), "replacement": True, "sampler_seed": int(seed)}


def fit(task: dict[str, str], seed: int, device: torch.device, out_root: Path, epochs: int | None = None) -> dict[str, Any]:
    name = task_name(task)
    base, base_path = base_manifest(task, seed)
    run = out_root / CANDIDATE_CELL / name / f"seed{seed}"
    manifest_path = run / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("status") == "COMPLETE" and old.get("runner_sha256") == SCRIPT_HASH and old.get("lock_sha256") == LOCK_HASH:
            print(json.dumps({"reused": True, "cell": CANDIDATE_CELL, "task": name, "seed": seed}), flush=True)
            return old["summary_row"]
        raise RuntimeError(f"stale partial artifact requires cleanup: {run}")

    n14.shared.set_seed(seed)
    data, train_idx, val_idx, inner_idx, corpus = n14.load_task(task)
    key = (task["outer_fold"], task["inner_holdout"])
    stats = n14.STATS_CACHE[key] if key in n14.STATS_CACHE else n14.n1.fit_stats(data, train_idx)
    n14.STATS_CACHE[key] = stats
    train_ds = n14.CoordinateDataset(data, train_idx, stats, "I0_ABSOLUTE_PREFIX")
    val_ds = n14.CoordinateDataset(data, val_idx, stats, "I0_ABSOLUTE_PREFIX")
    sampler, sampler_info = domain_sampler(data, train_idx, seed)
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    model = H0Model(device)
    initial_core_hash = model_hash(model.base)
    if initial_core_hash != str(base["initial_core_hash"]):
        raise RuntimeError(f"initial H0 core hash mismatch at {name}/{seed}")
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != int(LOCK["parameter_count"]):
        raise RuntimeError(f"parameter mismatch: {parameters}")
    run.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING", "protocol": LOCK["protocol"], "cell": CANDIDATE_CELL, "task": task, "seed": seed,
        "runner_sha256": SCRIPT_HASH, "lock_sha256": LOCK_HASH, "parent_runner_sha256": n14.SCRIPT_HASH,
        "baseline_manifest": str(base_path.relative_to(ROOT)).replace("\\", "/"), "corpus_sha256": n14.CORPUS_HASH_CACHE.get(str(corpus), n14.shared.sha256_file(corpus)),
        "initial_core_hash": initial_core_hash, "parameter_count": parameters,
        "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)), "inner_holdout_count": int(len(inner_idx)),
        "train_id_sha256": id_hash(data, train_idx), "selection_id_sha256": id_hash(data, val_idx), "inner_holdout_id_sha256": id_hash(data, inner_idx),
        "outer_target_accessed": False, "inner_holdout_used_for_training": False, "inner_holdout_used_for_epoch_selection": False,
        "checkpoint_retained": False, "dense_predictions_retained": False, "sampler": sampler_info, "started_at": time.time(),
    }
    write_json(manifest_path, manifest)
    opt = LOCK["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt["learning_rate"]), weight_decay=float(opt["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    qidx = torch.as_tensor(n6.QUERY_INDICES, dtype=torch.long, device=device)
    best_value, best_epoch, stale, best_state = math.inf, -1, 0, None
    history: list[dict[str, Any]] = []
    sampling_history: list[dict[str, Any]] = []
    started = time.time()
    run_epochs = int(epochs if epochs is not None else LOCK["optimizer"]["epochs"])
    for epoch in range(1, run_epochs + 1):
        model.train(); losses = []; seen: dict[str, int] = {}
        for raw in train_loader:
            # DataLoader returns domain labels as strings; count actual draws for audit.
            for domain in raw["dataset"]:
                key_domain = str(domain)
                seen[key_domain] = seen.get(key_domain, 0) + 1
            batch = n1a.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                raw_q, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
                loss = n6.masked_loss(n14.shared.final_queries(raw_q, batch["anchor_soh"]), target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(opt["gradient_clip_norm"]))
            scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach().cpu()))
        sampled_total = max(sum(seen.values()), 1)
        sampling_history.append({"epoch": epoch, "draws": int(sampled_total), "domain_counts": seen, "domain_fractions": {d: c / sampled_total for d, c in seen.items()}})
        _, metrics, _ = n14.shared.evaluate(model, val_loader, device)
        current = float(metrics["dataset_macro_mape_percent"])
        if not np.isfinite(current):
            raise RuntimeError(f"nonfinite selection metric at {name}/{seed}")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **metrics})
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch % 5 == 0 or epoch == 1:
            print(json.dumps({"stage": "N26", "cell": CANDIDATE_CELL, "task": name, "seed": seed, "epoch": epoch, "best_epoch": best_epoch, "source_val_mape": current}), flush=True)
        if stale >= int(opt["patience"]):
            break
    if best_state is None:
        raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True)
    selected_hash = model_hash(model)
    val_rows, val_metric, _ = n14.shared.evaluate(model, val_loader, device)
    risk_rows, risk = n14.shared.source_profile(val_rows)
    inner_loader = DataLoader(n14.CoordinateDataset(data, inner_idx, stats, "I0_ABSOLUTE_PREFIX"), batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    inner_rows, inner_metric, _ = n14.shared.evaluate(model, inner_loader, device)
    row = {"cell": CANDIDATE_CELL, "task": name, "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": seed,
           "source_val_mape_percent": val_metric["dataset_macro_mape_percent"], "inner_holdout_mape_percent": inner_metric["dataset_macro_mape_percent"],
           "inner_holdout_battery_count": inner_metric["battery_count"], "best_epoch": best_epoch, "epochs_ran": len(history),
           "parameter_count": parameters, "initial_core_hash": initial_core_hash, "wall_time_seconds": time.time() - started}
    n14.shared.write_csv(run / "training_history.csv", history)
    n14.shared.write_csv(run / "source_validation_per_battery.csv", val_rows)
    n14.shared.write_csv(run / "inner_holdout_per_battery.csv", inner_rows)
    n14.shared.write_csv(run / "source_domain_risk.csv", risk_rows)
    n14.shared.write_json(run / "source_validation_metrics.json", val_metric)
    n14.shared.write_json(run / "inner_holdout_metrics.json", inner_metric)
    n14.shared.write_json(run / "source_risk_profile.json", risk)
    n14.shared.write_json(run / "sampling_history.json", sampling_history)
    manifest.update({"status": "COMPLETE", "selected_model_sha256": selected_hash, "best_epoch": best_epoch, "epochs_ran": len(history),
                     "inner_holdout_evaluated_after_selection": True, "summary_row": row, "finished_at": time.time()})
    write_json(manifest_path, manifest)
    print(json.dumps({"stage": "N26_FIT_COMPLETE", **row}), flush=True)
    return row


def aggregate(out: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        for seed in SEEDS:
            base, _ = base_manifest(task, seed)
            row = dict(base["summary_row"]); row["cell"] = BASE_CELL; row["reused_from"] = "N14/I0_ABSOLUTE_PREFIX"; rows.append(row)
            path = out / CANDIDATE_CELL / task_name(task) / f"seed{seed}" / "run_manifest.json"
            if path.is_file():
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload.get("status") == "COMPLETE": rows.append(payload["summary_row"])
    n14.shared.write_csv(out / "summary_per_task_seed.csv", rows)
    by_fit = {(r["cell"], r["task"], int(r["seed"])): r for r in rows}
    summaries = []; contrasts = []
    for cell in CELLS:
        current = [r for r in rows if r["cell"] == cell]
        summaries.append({"cell": cell, "inner_holdout_mape_percent": float(np.mean([r["inner_holdout_mape_percent"] for r in current])),
                          "source_validation_mape_percent": float(np.mean([r["source_val_mape_percent"] for r in current])), "parameter_count": current[0]["parameter_count"]})
    if len(rows) == len(TASKS) * len(SEEDS) * 2:
        gains = [by_fit[(BASE_CELL, task_name(task), seed)]["inner_holdout_mape_percent"] - by_fit[(CANDIDATE_CELL, task_name(task), seed)]["inner_holdout_mape_percent"] for task in TASKS for seed in SEEDS]
        task_gains = {task_name(task): float(np.mean([by_fit[(BASE_CELL, task_name(task), seed)]["inner_holdout_mape_percent"] - by_fit[(CANDIDATE_CELL, task_name(task), seed)]["inner_holdout_mape_percent"] for seed in SEEDS])) for task in TASKS}
        seed_gains = {str(seed): float(np.mean([by_fit[(BASE_CELL, task_name(task), seed)]["inner_holdout_mape_percent"] - by_fit[(CANDIDATE_CELL, task_name(task), seed)]["inner_holdout_mape_percent"] for task in TASKS])) for seed in SEEDS}
        contrasts.append({"cell": CANDIDATE_CELL, "mean_inner_gain_pp": float(np.mean(gains),), "positive_pairs": int(sum(g > 0 for g in gains)),
                          "positive_task_means": int(sum(g > 0 for g in task_gains.values())), "positive_seed_means": int(sum(g > 0 for g in seed_gains.values())),
                          "task_mean_gain_pp": task_gains, "seed_mean_gain_pp": seed_gains,
                          "screening_pass": bool(np.mean(gains) >= float(LOCK["promotion_gate"]["inner_mean_gain_pp_min"]) and sum(g > 0 for g in gains) >= int(LOCK["promotion_gate"]["positive_pairs_min"]) and sum(g > 0 for g in task_gains.values()) >= int(LOCK["promotion_gate"]["positive_inner_task_means_min"]) and sum(g > 0 for g in seed_gains.values()) >= int(LOCK["promotion_gate"]["positive_seed_means_min"] ))})
    n14.shared.write_csv(out / "summary_by_cell.csv", summaries)
    decision = {"status": "PROMOTE_DOMAIN_UNIFORM_UNSEEN_SCREEN" if contrasts and contrasts[0]["screening_pass"] else "STOP_DOMAIN_UNIFORM_NO_STABLE_UNSEEN_GAIN", "contrasts": contrasts, "novel_final_architecture_established": False}
    n14.shared.write_json(out / "DECISION.json", decision)
    completion = {"status": "COMPLETE" if len(rows) == len(TASKS) * len(SEEDS) * 2 else "PARTIAL", "expected_fits": len(TASKS) * len(SEEDS) * 2, "completed_fits": len(rows), "protocol": LOCK["protocol"], "outer_target_accessed": False, "checkpoints_retained": False, "decision": decision["status"]}
    n14.shared.write_json(out / "COMPLETION.json", completion)
    return completion


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--smoke", action="store_true"); args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_float32_matmul_precision("high")
    if args.smoke:
        cache_root = (ROOT / "cache").resolve()
        with tempfile.TemporaryDirectory(prefix="n26_smoke_", dir=cache_root) as temp:
            out = Path(temp).resolve()
            fit(TASKS[0], SEEDS[0], device, out, epochs=2)
            print(json.dumps({"smoke": "PASS", "outer_target_accessed": False, "temporary_outputs_deleted_on_exit": True}), flush=True)
    else:
        for task in TASKS:
            for seed in SEEDS:
                fit(task, seed, device, OUT)
                n14.shared.write_json(OUT / "PROGRESS.json", {"completed_fits": len(list(OUT.rglob("inner_holdout_metrics.json"))), "last_task": task_name(task), "last_seed": seed})
        print(json.dumps(aggregate(OUT)), flush=True)


if __name__ == "__main__":
    main()
