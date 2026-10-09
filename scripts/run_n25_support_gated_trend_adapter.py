"""N25 source-support-gated trend adapter screening.

The exact H0 path is retained.  I1 is the previously locked N13 trend
correction without a gate; I2 multiplies the same zero-start correction by a
source-train-only support score.  Inner holdout batteries are evaluated only
after source-validation checkpoint selection.
"""
from __future__ import annotations

import argparse
import csv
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n13_trend_conditioned_correction as n13
import run_n14_source_holdout_coordinates as n14

LOCK_PATH = ROOT / "configs" / "N25_SUPPORT_GATED_TREND_ADAPTER_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
LOCK_HASH = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
SCRIPT_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
OUT = ROOT / "results" / "n25_support_gated_trend_adapter"
SMOKE_MARKER = ROOT / "results" / "n25_support_gated_trend_adapter_smoke"
TASKS = tuple(LOCK["development_tasks"])
SEEDS = tuple(int(x) for x in LOCK["seeds"])
CELLS = ("I1_SATF_UNGATED", "I2_SUPPORT_GATED_TREND")
BASE_CELL = "I0_H0_REUSED"
HORIZON = int(LOCK["horizon"] if "horizon" in LOCK else 5000)
QUERY_COUNT = int(LOCK["query_count"] if "query_count" in LOCK else 128)
THRESHOLD = float(LOCK["correction"]["support_threshold"])


def write_json(path: Path, payload: Any) -> None:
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


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_hash(module: nn.Module) -> str:
    return n14.shared.tensor_state_hash(module)


def set_seed(seed: int) -> None:
    n14.shared.set_seed(seed)


def numpy_slope(values: np.ndarray, start: int, stop: int) -> np.ndarray:
    y = values[:, start:stop].astype(np.float64)
    x = np.arange(stop - start, dtype=np.float64)
    x -= x.mean()
    return ((y - y.mean(axis=1, keepdims=True)) * x[None, :]).sum(axis=1) / max(float(np.square(x).sum()), 1e-12)


def support_statistics(data: dict[str, np.ndarray], train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    soh = data["soh_input"][train_idx, :, 0] if data["soh_input"].ndim == 3 else data["soh_input"][train_idx]
    # The canonical corpus uses encoded SOH with shape [battery, cycle].
    soh = np.asarray(soh, dtype=np.float64)
    if soh.ndim != 2 or soh.shape[1] < 100:
        raise RuntimeError(f"unexpected SOH prefix shape: {soh.shape}")
    feature = np.column_stack(
        [
            soh[:, 99],
            numpy_slope(soh, 80, 100) * 1000.0,
            numpy_slope(soh, 50, 100) * 1000.0,
            (numpy_slope(soh, 80, 100) - numpy_slope(soh, 60, 80)) * 1000.0,
        ]
    )
    center = np.median(feature, axis=0)
    iqr = np.quantile(feature, 0.75, axis=0) - np.quantile(feature, 0.25, axis=0)
    scale = np.maximum(iqr, 1e-6)
    return center.astype(np.float32), scale.astype(np.float32)


class SupportGatedModel(nn.Module):
    """H0 plus the N13 field; I2 has a deterministic support gate."""

    def __init__(self, cell: str, center: np.ndarray, scale: np.ndarray, device: torch.device) -> None:
        super().__init__()
        if cell not in CELLS:
            raise ValueError(cell)
        self.cell = cell
        self.base = n7.build_base(device)
        self.correction = n13.TrendCorrection(hidden_dim=int(LOCK["correction"]["hidden_dim"]), dropout=float(LOCK["correction"]["dropout"])).to(device)
        self.register_buffer("query_tau", torch.linspace(0.0, 1.0, QUERY_COUNT), persistent=False)
        self.register_buffer("support_center", torch.as_tensor(center, dtype=torch.float32), persistent=False)
        self.register_buffer("support_scale", torch.as_tensor(scale, dtype=torch.float32), persistent=False)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def slope_features(self, soh_prefix: torch.Tensor) -> torch.Tensor:
        def fit(start: int, stop: int) -> torch.Tensor:
            y = soh_prefix[:, start:stop].float()
            x = torch.arange(stop - start, device=y.device, dtype=y.dtype)
            x = x - x.mean()
            return ((y - y.mean(dim=1, keepdim=True)) * x.unsqueeze(0)).sum(dim=1) / (x.square().sum() + 1e-8)

        recent = fit(80, 100)
        medium = fit(50, 100)
        previous = fit(60, 80)
        return torch.stack([recent * 1000.0, medium * 1000.0, (recent - previous) * 1000.0], dim=-1)

    def support_gate(self, soh_prefix: torch.Tensor) -> torch.Tensor:
        slope = self.slope_features(soh_prefix)
        features = torch.cat([soh_prefix[:, 99:100].float(), slope], dim=-1)
        robust_z = (features - self.support_center.to(features)) / self.support_scale.to(features)
        rms = torch.sqrt(torch.mean(robust_z.square(), dim=-1).clamp_min(0.0))
        excess = torch.relu(rms - THRESHOLD)
        return torch.exp(-excess.square())

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, soh_prefix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base_output = self.base(curves, physical, cycle_mask)
        tau = self.query_tau.to(device=curves.device, dtype=curves.dtype).view(1, QUERY_COUNT).expand(curves.shape[0], -1)
        slope = self.slope_features(soh_prefix).to(dtype=curves.dtype)
        slope_query = slope.unsqueeze(1).expand(-1, QUERY_COUNT, -1)
        tau_features = torch.stack([tau, tau.square()], dim=-1)
        features = torch.cat([slope_query, tau_features], dim=-1)
        correction = self.correction(features.reshape(curves.shape[0] * QUERY_COUNT, -1)).reshape(curves.shape[0], QUERY_COUNT)
        if self.cell == "I2_SUPPORT_GATED_TREND":
            correction = correction * self.support_gate(soh_prefix).to(correction.dtype).unsqueeze(-1)
        return base_output.trajectory_queries + correction, correction


def base_manifest(task: dict[str, str], seed: int) -> tuple[dict[str, Any], Path]:
    path = n14.OUT / "I0_ABSOLUTE_PREFIX" / task_name(task) / f"seed{seed}" / "run_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing locked H0 control: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "COMPLETE" or payload.get("lock_sha256") != n14.LOCK_HASH or payload.get("runner_sha256") != n14.SCRIPT_HASH:
        raise RuntimeError(f"stale or incomplete H0 control: {path}")
    return payload, path


def fit(task: dict[str, str], seed: int, cell: str, device: torch.device, out_root: Path, epochs: int | None = None) -> dict[str, Any]:
    name = task_name(task)
    base, base_path = base_manifest(task, seed)
    run = out_root / cell / name / f"seed{seed}"
    manifest_path = run / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("status") == "COMPLETE" and old.get("runner_sha256") == SCRIPT_HASH and old.get("lock_sha256") == LOCK_HASH:
            return old["summary_row"]
        raise RuntimeError(f"stale partial artifact requires cleanup: {run}")

    set_seed(seed)
    data, train_idx, val_idx, inner_idx, corpus = n14.load_task(task)
    stats = n14.STATS_CACHE[(task["outer_fold"], task["inner_holdout"])] if (task["outer_fold"], task["inner_holdout"]) in n14.STATS_CACHE else n14.n1.fit_stats(data, train_idx)
    n14.STATS_CACHE[(task["outer_fold"], task["inner_holdout"])] = stats
    train_ds = n14.CoordinateDataset(data, train_idx, stats, "I0_ABSOLUTE_PREFIX")
    val_ds = n14.CoordinateDataset(data, val_idx, stats, "I0_ABSOLUTE_PREFIX")
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    center, scale = support_statistics(data, train_idx)
    model = SupportGatedModel(cell, center, scale, device)
    initial_core_hash = model_hash(model.base)
    if initial_core_hash != str(base["initial_core_hash"]):
        raise RuntimeError(f"initial H0 core hash mismatch at {name}/{seed}")
    if sum(p.numel() for p in model.parameters()) != int(base["parameter_count"]) + 225:
        raise RuntimeError("unexpected candidate parameter count")

    run.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING", "protocol": LOCK["protocol"], "cell": cell, "task": task, "seed": seed,
        "runner_sha256": SCRIPT_HASH, "lock_sha256": LOCK_HASH, "parent_runner_sha256": n14.SCRIPT_HASH,
        "baseline_manifest": str(base_path.relative_to(ROOT)).replace("\\", "/"),
        "initial_core_hash": initial_core_hash, "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "support_center": center.tolist(), "support_scale_iqr": scale.tolist(), "support_statistics_source": "source_train_only",
        "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)), "inner_holdout_count": int(len(inner_idx)),
        "outer_target_accessed": False, "inner_holdout_used_for_training": False, "inner_holdout_used_for_epoch_selection": False,
        "checkpoint_retained": False, "dense_predictions_retained": False, "started_at": time.time(),
    }
    write_json(manifest_path, manifest)
    opt = LOCK["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt["learning_rate"]), weight_decay=float(opt["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    qidx = torch.as_tensor(n6.QUERY_INDICES, dtype=torch.long, device=device)
    best_value, best_epoch, stale = math.inf, -1, 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    started = time.time()
    run_epochs = int(epochs if epochs is not None else opt["epochs"])
    for epoch in range(1, run_epochs + 1):
        model.train(); losses: list[float] = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                raw_q, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
                predicted = n13.final_queries(raw_q, batch["anchor_soh"])
                loss = n6.masked_loss(predicted, target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), float(opt["gradient_clip_norm"])); scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach().cpu()))
        _, metrics, diagnostics = n14.shared.evaluate(model, val_loader, device)
        current = float(metrics["dataset_macro_mape_percent"])
        if not np.isfinite(current):
            raise RuntimeError("nonfinite source-validation metric")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **metrics, "gate_mean": float(diagnostics.get("support_gate_mean", np.nan)) if isinstance(diagnostics, dict) else np.nan})
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(json.dumps({"stage": "N25", "cell": cell, "task": name, "seed": seed, "epoch": epoch, "best_epoch": best_epoch, "source_val_mape": current}, ensure_ascii=False), flush=True)
        if stale >= int(opt["patience"]):
            break
    if best_state is None:
        raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, val_diag = n14.shared.evaluate(model, val_loader, device)
    risk_rows, risk = n14.shared.source_profile(val_rows)
    inner_loader = DataLoader(n14.CoordinateDataset(data, inner_idx, stats, "I0_ABSOLUTE_PREFIX"), batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    inner_rows, inner_metric, inner_diag = n14.shared.evaluate(model, inner_loader, device)
    row = {"cell": cell, "task": name, "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": seed,
           "source_val_mape_percent": float(val_metric["dataset_macro_mape_percent"]), "inner_holdout_mape_percent": float(inner_metric["dataset_macro_mape_percent"]),
           "baseline_inner_holdout_mape_percent": float(base["summary_row"]["inner_holdout_mape_percent"]),
           "gain_pp": float(base["summary_row"]["inner_holdout_mape_percent"]) - float(inner_metric["dataset_macro_mape_percent"]),
           "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count": int(sum(p.numel() for p in model.parameters())),
           "initial_core_hash": initial_core_hash, "support_gate_source_val_mean": float(val_diag.get("support_gate_mean", 1.0)),
           "support_gate_inner_mean": float(inner_diag.get("support_gate_mean", 1.0)), "wall_time_seconds": time.time() - started}
    write_csv(run / "training_history.csv", history); write_csv(run / "source_validation_per_battery.csv", val_rows); write_csv(run / "inner_holdout_per_battery.csv", inner_rows); write_csv(run / "source_domain_risk.csv", risk_rows)
    write_json(run / "source_validation_metrics.json", val_metric); write_json(run / "inner_holdout_metrics.json", inner_metric); write_json(run / "source_risk_profile.json", risk); write_json(run / "support_gate_diagnostics.json", {"source_validation": val_diag, "inner_holdout": inner_diag, "threshold": THRESHOLD})
    selected_hash = model_hash(model)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "selected_model_sha256": selected_hash, "inner_holdout_evaluated_after_selection": True, "summary_row": row, "finished_at": time.time()})
    write_json(manifest_path, manifest)
    print(json.dumps({"stage": "N25_FIT_COMPLETE", **row}, ensure_ascii=False), flush=True)
    return row


def add_gate_diag(model: SupportGatedModel, batch: dict[str, torch.Tensor]) -> float:
    return float(model.support_gate(batch["soh_prefix"]).detach().mean().cpu())


def _patch_eval_gate_diagnostics() -> None:
    # Keep the common evaluator unchanged while adding a small auditable gate statistic.
    original = n14.shared.evaluate
    if getattr(n14.shared.evaluate, "_n25_wrapped", False):
        return

    def wrapped(model, loader, device):
        rows, metric, diagnostics = original(model, loader, device)
        if isinstance(model, SupportGatedModel):
            vals = []
            model.eval()
            with torch.no_grad():
                for raw in loader:
                    batch = n1a.batch_to_device(raw, device)
                    vals.append(model.support_gate(batch["soh_prefix"]).detach().cpu().numpy())
            diagnostics = dict(diagnostics)
            diagnostics["support_gate_mean"] = float(np.mean(np.concatenate(vals))) if vals else 1.0
            diagnostics["support_gate_min"] = float(np.min(np.concatenate(vals))) if vals else 1.0
            diagnostics["support_gate_max"] = float(np.max(np.concatenate(vals))) if vals else 1.0
        return rows, metric, diagnostics

    wrapped._n25_wrapped = True
    n14.shared.evaluate = wrapped


def aggregate(out: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        for seed in SEEDS:
            base, _ = base_manifest(task, seed)
            base_row = dict(base["summary_row"])
            base_row["cell"] = BASE_CELL
            rows.append(base_row)
            for cell in CELLS:
                path = out / cell / task_name(task) / f"seed{seed}" / "run_manifest.json"
                if path.is_file() and json.loads(path.read_text()).get("status") == "COMPLETE":
                    rows.append(json.loads(path.read_text())["summary_row"])
    write_csv(out / "summary_per_task_seed.csv", rows)
    expected = 12 * (1 + len(CELLS))
    if len(rows) != expected:
        payload = {"status": "PARTIAL", "expected_rows": expected, "completed_rows": len(rows), "protocol": LOCK["protocol"], "outer_target_accessed": False, "checkpoint_retained": False}
        write_json(out / "COMPLETION.json", payload)
        return payload
    by = {(r["cell"], r["task"], int(r["seed"])): r for r in rows}
    summaries = []
    for cell in (BASE_CELL,) + CELLS:
        current = [r for r in rows if r["cell"] == cell]
        summaries.append({"cell": cell, "fit_count": len(current), "mean_inner_holdout_mape_percent": float(np.mean([float(r["inner_holdout_mape_percent"]) for r in current])), "mean_source_val_mape_percent": float(np.mean([float(r.get("source_val_mape_percent", np.nan)) for r in current])), "parameter_count": int(current[0].get("parameter_count", 807652))})
    write_csv(out / "summary_by_cell.csv", summaries)
    contrasts = []
    for cell in CELLS:
        gains = []
        for task in TASKS:
            for seed in SEEDS:
                a = by[(BASE_CELL, task_name(task), seed)]; b = by[(cell, task_name(task), seed)]
                gains.append({"cell": cell, "task": task_name(task), "seed": seed, "baseline_mape": float(a["inner_holdout_mape_percent"]), "candidate_mape": float(b["inner_holdout_mape_percent"]), "gain_pp": float(a["inner_holdout_mape_percent"]) - float(b["inner_holdout_mape_percent"])})
        task_mean = {task_name(task): float(np.mean([x["gain_pp"] for x in gains if x["task"] == task_name(task)])) for task in TASKS}
        seed_mean = {str(seed): float(np.mean([x["gain_pp"] for x in gains if int(x["seed"]) == seed])) for seed in SEEDS}
        contrasts.append({"cell": cell, "mean_gain_pp": float(np.mean([x["gain_pp"] for x in gains])), "positive_pairs": int(sum(x["gain_pp"] > 0 for x in gains)), "positive_task_means": int(sum(x > 0 for x in task_mean.values())), "positive_seed_means": int(sum(x > 0 for x in seed_mean.values())), "task_mean_gain_pp": task_mean, "seed_mean_gain_pp": seed_mean})
        write_csv(out / f"contrasts_{cell}.csv", gains)
    write_json(out / "DECISION.json", {"protocol": LOCK["protocol"], "status": "PROMOTE_SUPPORT_GATED_TREND_SCREEN" if any(c["mean_gain_pp"] >= LOCK["promotion_gate"]["inner_mean_gain_pp_min"] and c["positive_pairs"] >= LOCK["promotion_gate"]["positive_pairs_min"] and c["positive_task_means"] >= LOCK["promotion_gate"]["positive_inner_task_means_min"] and c["positive_seed_means"] >= LOCK["promotion_gate"]["positive_seed_means_min"] for c in contrasts) else "STOP_SUPPORT_GATED_TREND_NO_INNER_GATE", "contrasts": contrasts, "novel_final_architecture_established": False, "outer_target_accessed": False})
    completion = {"status": "COMPLETE", "protocol": LOCK["protocol"], "expected_new_fits": 24, "completed_new_fits": 24, "baseline_fits_reused": 12, "outer_target_accessed": False, "checkpoint_retained": False}
    write_json(out / "COMPLETION.json", completion)
    return completion


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    _patch_eval_gate_diagnostics()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if args.aggregate_only:
        print(json.dumps(aggregate(OUT), ensure_ascii=False, indent=2)); return 0
    if args.smoke:
        cache_root = (ROOT / "cache").resolve()
        with tempfile.TemporaryDirectory(prefix="n25_smoke_", dir=cache_root) as temp:
            temp_out = Path(temp).resolve()
            rows = [fit(TASKS[0], SEEDS[0], cell, device, temp_out, epochs=2) for cell in CELLS]
            if len(rows) != len(CELLS):
                raise RuntimeError("N25 smoke did not complete both candidate cells")
            print(json.dumps({"smoke": "PASS", "temporary_outputs_deleted_on_exit": True, "outer_target_accessed": False}, ensure_ascii=False)); return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        for seed in SEEDS:
            for cell in CELLS:
                fit(task, seed, cell, device, OUT)
    print(json.dumps(aggregate(OUT), ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
