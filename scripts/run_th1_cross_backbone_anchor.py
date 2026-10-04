"""TH1 cross-backbone ABS versus state-anchored coordinate panel.

The runner keeps ABS/ANCHOR matched and supports the initial panel plus the
incremental GRU, ConvTimeNet, DLinear, and (when the real dependency exists)
Mamba2 candidates.  Mamba2 is never replaced with a homemade fallback.
ABS and ANCHOR share data, optimizer, order, initialization, and selection; the
only training distinction is the encoded target coordinate and deterministic
anchor reconstruction. Smoke mode does not write artifacts.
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
from types import SimpleNamespace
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
import run_t1_target_coordinate_matched as t1
from src.models.n1_history_query.model import CycleEncoder, N1HistoryQueryModel, interpolate_queries
from src.models.n3_history.model import N3HistoryModel

# Native Panel-B implementations are retained as native classes. Their import
# path is explicit so this script cannot accidentally import a different model.
VENDOR = ROOT / "baselines" / "BatteryMFormer"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
from models.BatteryMFormer import Model as BatteryMFormerModel  # noqa: E402
from models.CPTransformerFM import Model as CPTransformerFMModel  # noqa: E402
from models.ConvTimeNet import Model as ConvTimeNetModel  # noqa: E402
from models.DLinear import Model as DLinearModel  # noqa: E402
from src.models.n3_history.mamba2_backbone import audit_mamba_environment

LOCK = ROOT / "configs/TH1_CROSS_BACKBONE_ANCHOR_LOCK.json"
CONFIG = json.loads(LOCK.read_text(encoding="utf-8"))
FOLDS = tuple(CONFIG["development_folds"])
SEEDS = tuple(int(x) for x in CONFIG["seeds"])
BACKBONES = tuple(CONFIG["requested_backbones"])
CELLS = ("ABS", "ANCHOR")
CONTEXT = int(CONFIG["context_cycles"])
HORIZON = int(CONFIG["horizon"])
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, int(CONFIG["query_count"]))).astype(np.int64)
OUT = ROOT / "results/th1_cross_backbone_anchor"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
        writer.writeheader(); writer.writerows(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8")); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


class PoolMLP(nn.Module):
    """Shared cycle encoder plus masked-mean MLP readout."""
    def __init__(self) -> None:
        super().__init__()
        self.cycle_encoder = CycleEncoder(in_channels=4, physical_dim=3, d_model=128)
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, int(CONFIG["query_count"])))
        self.query_positions = nn.Parameter(torch.linspace(float(CONTEXT), float(HORIZON - 1), int(CONFIG["query_count"])), requires_grad=False)

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        tokens = self.cycle_encoder(curves, physical)
        weights = cycle_mask.to(tokens.dtype).unsqueeze(-1)
        pooled = (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.head(pooled)


class GRUHistoryModel(nn.Module):
    """Panel-A recurrent backbone over the shared cycle-token contract."""
    def __init__(self) -> None:
        super().__init__()
        self.cycle_encoder = CycleEncoder(in_channels=4, physical_dim=3, d_model=128)
        self.gru = nn.GRU(128, 128, num_layers=2, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(128)
        self.head = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, int(CONFIG["query_count"])))

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        history = self.cycle_encoder(curves, physical)
        history, _ = self.gru(history)
        weights = cycle_mask.to(history.dtype).unsqueeze(-1)
        pooled = (self.norm(history) * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.head(pooled)


def native_config(name: str) -> SimpleNamespace:
    if name == "CPTransformer":
        # The released class computes num_visible_cycles as early_cycle_threshold
        # - seq_len + 1 while it consumes the full K=100 tensor.  seq_len=1 is
        # the native compatibility setting that makes that projection cover all
        # 100 observed cycles; the actual visible context remains K=100.
        return SimpleNamespace(task_name="long_term_forecast", input_mode="current_voltage", seq_len=1, pred_len=HORIZON,
            d_model=128, d_ff=256, n_heads=4, e_layers=6, d_layers=1, dropout=0.2, activation="gelu", factor=1,
            charge_discharge_length=300, early_cycle_threshold=100)
    if name == "BatteryMFormer":
        return SimpleNamespace(task_name="long_term_forecast", seq_len=100, top_k=2, early_cycle_threshold=100,
            pred_len=HORIZON, d_model=128, d_ff=128, d_ffs=128, d_llm=1024, n_heads=8, e_layers=2,
            e_layers2=3, d_layers=4, dropout=0.2, kernel_size=10, activation="gelu", factor=1,
            charge_discharge_length=300, k_dim=512, enc_in=3, num_query=8, cnn_channels=16, stride=5,
            num_slots=64, temperature=1.0, num_segments=50, phase4_trajectory_only=True)
    if name in {"ConvTimeNet", "DLinear"}:
        common = dict(task_name="long_term_forecast", input_mode="current_voltage", seq_len=1,
                      pred_len=int(CONFIG["query_count"]), enc_in=3, d_model=128, d_ff=256, e_layers=4,
                      d_layers=1, dropout=0.2, moving_avg=25, charge_discharge_length=300,
                      early_cycle_threshold=100)
        if name == "ConvTimeNet":
            common.update(patch_ks=300, patch_sd=300, dw_ks="11,15,21,29", head_dropout=0.0,
                          padding_patch="end", revin=0, affine=0, subtract_last=0,
                          deformable=1, re_param=1, re_param_kernel=3, enable_res_param=1)
        return SimpleNamespace(**common)
    raise ValueError(name)


def build_model(name: str, device: torch.device) -> nn.Module:
    if name == "MLP": model = PoolMLP()
    elif name == "GRU": model = GRUHistoryModel()
    elif name == "Transformer": model = n7.build_base(device).cpu()
    elif name == "Mamba2": model = N3HistoryModel("N3-H1_MAMBA2", d_model=128, dropout=0.1, context_cycles=CONTEXT, horizon=HORIZON, query_count=int(CONFIG["query_count"]))
    elif name == "CPTransformer": model = CPTransformerFMModel(native_config(name))
    elif name == "BatteryMFormer": model = BatteryMFormerModel(native_config(name))
    elif name == "ConvTimeNet": model = ConvTimeNetModel(native_config(name))
    elif name == "DLinear": model = DLinearModel(native_config(name))
    else: raise ValueError(name)
    return model.to(device)


def make_loaders(fold: str, seed: int, name: str):
    data, train_idx, val_idx, split_path = t1.load_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    train_ds = t1.CoordinateDataset(data, train_idx, stats, train_idx.copy())
    val_ds = t1.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    bs = int(CONFIG["optimizer_policy"][name]["batch_size"])
    return data, train_idx, val_idx, split_path, train_ds, val_ds


def raw_output(name: str, model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
    curves, physical, mask = batch["curves"], batch["physical"], batch["cycle_mask"]
    if name in {"MLP", "GRU", "Transformer", "Mamba2"}:
        out = model(curves, physical, mask)
        return out.trajectory_queries if hasattr(out, "trajectory_queries") else out
    if name == "CPTransformer":
        # TH1 uses the repository's feature-matched CPTransformer-FM so ABS
        # and ANCHOR receive the same observed SOH/CE/EE inputs.
        out = model(cycle_curve_data=curves[:, :, :3, :], curve_attn_mask=mask,
                    soh_input=physical[:, :, 0:1],
                    cycle_level_features=physical[:, :, 1:])
        if isinstance(out, tuple): out = out[0]
        return out[:, torch.as_tensor(QUERY_INDICES, device=out.device)]
    if name == "BatteryMFormer":
        out = model(cycle_curve_data=curves[:, :, :3, :], curve_attn_mask=mask,
                    aging_condition_embedding=torch.zeros(curves.shape[0], 1, 1024, device=curves.device),
                    soc_input=curves[:, :, 3, :], soh_input=physical[:, :, 0:1],
                    cycle_level_features=physical[:, :, 1:])
        if isinstance(out, tuple): out = out[0]
        return out[:, torch.as_tensor(QUERY_INDICES, device=out.device)]
    if name in {"ConvTimeNet", "DLinear"}:
        out = model(cycle_curve_data=curves[:, :, :3, :], curve_attn_mask=mask,
                    soh_input=physical[:, :, 0:1], cycle_level_features=physical[:, :, 1:])
        if isinstance(out, tuple): out = out[0]
        if out.shape[1] != int(CONFIG["query_count"]):
            return out[:, torch.as_tensor(QUERY_INDICES, device=out.device)]
        return out
    raise ValueError(name)


def anchor_queries(raw: torch.Tensor, batch: dict[str, Any], cell: str) -> torch.Tensor:
    if cell == "ABS": return raw
    return raw + batch["anchor_soh"].to(raw.dtype).unsqueeze(-1)


def metric_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    domains = sorted({str(r["dataset"]) for r in rows})
    means = [float(np.mean([r["mape_percent"] for r in rows if str(r["dataset"]) == d])) for d in domains]
    metric = {"battery_count": len(rows), "dataset_count": len(domains), "dataset_macro_mape_percent": float(np.mean(means)),
              "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])), "mae": float(np.mean([r["mae"] for r in rows])),
              "rmse": float(np.mean([r["rmse"] for r in rows])), "tau50_mape_percent": float(np.nanmean([r["tau50_mape_percent"] for r in rows])),
              "tau100_mape_percent": float(np.nanmean([r["tau100_mape_percent"] for r in rows])), "tau200_mape_percent": float(np.nanmean([r["tau200_mape_percent"] for r in rows]))}
    return rows, metric


def risk_profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by: dict[str, list[float]] = {}
    for r in rows: by.setdefault(str(r["dataset"]), []).append(float(r["mape_percent"]))
    rr = [{"domain": d, "battery_count": len(v), "risk_mape_percent": float(np.mean(v))} for d, v in sorted(by.items())]
    vals = np.asarray([x["risk_mape_percent"] for x in rr], dtype=float); order = np.argsort(vals)[::-1]; q = max(1, int(math.ceil(len(vals) / 4)))
    return rr, {"source_validation_domain_count": len(vals), "source_domain_risk_std_percent": float(np.std(vals)), "source_domain_risk_max_percent": float(np.max(vals)), "source_domain_risk_min_percent": float(np.min(vals)), "source_domain_worst_risk_percent": float(np.mean(vals[order[:q]])), "worst_domain": rr[int(order[0])]["domain"]}


def evaluate(name: str, model: nn.Module, loader: DataLoader, device: torch.device, cell: str, collect: bool = False):
    model.eval(); rows: list[dict[str, Any]] = []; pred_pack = []
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device); q = anchor_queries(raw_output(name, model, batch), batch, cell)
            full = interpolate_queries(q.float(), torch.as_tensor(QUERY_INDICES, dtype=torch.float32, device=device), HORIZON)
            batch_rows = n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"])
            rows.extend(batch_rows)
            if collect:
                pred_pack.append({"prediction": full.cpu().numpy(), "target": batch["target"].cpu().numpy(), "mask": batch["target_mask"].cpu().numpy(), "anchor": batch["anchor_soh"].cpu().numpy(), "battery_id": np.asarray(batch["battery_id"]), "dataset": np.asarray(batch["dataset"])})
    _, metric = metric_rows(rows); return rows, metric, pred_pack


def fit_cell(name: str, cell: str, fold: str, seed: int, device: torch.device, epochs_override: int | None = None, save: bool = True) -> dict[str, Any]:
    policy = CONFIG["optimizer_policy"][name]
    set_seed(seed); data, train_idx, val_idx, split_path, train_ds, val_ds = make_loaders(fold, seed, name)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=int(policy["batch_size"]), shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=int(policy["batch_size"]), shuffle=False, num_workers=0)
    model = build_model(name, device); initial_hash = tensor_hash(model); set_seed(seed); probe = build_model(name, device); probe_hash = tensor_hash(probe); del probe
    if initial_hash != probe_hash: raise RuntimeError(f"paired init probe mismatch: {name}/{fold}/{seed}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(policy["learning_rate"]), weight_decay=float(policy["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda"); query_idx = torch.as_tensor(QUERY_INDICES, dtype=torch.long, device=device)
    run_epochs = int(epochs_override if epochs_override is not None else policy["epochs"]); patience_limit = min(int(policy["patience"]), run_epochs)
    run_root = OUT / name / cell / fold / f"seed{seed}"
    if save: run_root.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "RUNNING", "protocol": "TH1_CROSS_BACKBONE_STATE_ANCHOR_GENERALITY", "backbone": name, "cell": cell, "fold": fold, "seed": seed, "coordinate": "ABS=y_future; ANCHOR=y_future-encoded_SOH_K", "native_input_contract": CONFIG["native_input_contract"][name], "split_sha256": sha256_file(split_path), "runner_lock_sha256": sha256_file(LOCK), "hyperparameters": policy | {"epochs": run_epochs, "patience": patience_limit}, "initial_model_state_hash": initial_hash, "pair_probe_initial_model_state_hash": probe_hash, "parameter_count": int(sum(p.numel() for p in model.parameters())), "outer_test_accessed": False, "target_labels_used": False, "checkpoint_artifact_retained": False, "started_at": time.time()}
    if save: write_json(run_root / "run_manifest.json", manifest)
    best = math.inf; best_epoch = -1; stale = 0; best_state = None; history = []; order_hashes = []; started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train(); loss_sum = 0.0; order: list[int] = []; batches = 0
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device); order.extend(int(x) for x in batch["source_index"].detach().cpu().tolist()); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                q = anchor_queries(raw_output(name, model, batch), batch, cell); target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_idx); loss = n6.masked_loss(q, target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), float(policy["gradient_clip_norm"])); scaler.step(optimizer); scaler.update(); loss_sum += float(loss.detach().cpu()); batches += 1
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(order)})
        _, val_metric, _ = evaluate(name, model, val_loader, device, cell); current = float(val_metric["dataset_macro_mape_percent"]); history.append({"backbone": name, "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "train_loss": loss_sum / max(batches, 1), **val_metric}); print(json.dumps({"stage": "TH1", "backbone": name, "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best: best = current; best_epoch = epoch; stale = 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience_limit: break
    if best_state is None: raise RuntimeError(f"no best state: {name}/{cell}/{fold}/{seed}")
    model.load_state_dict(best_state, strict=True); val_rows, val_metric, pack = evaluate(name, model, val_loader, device, cell, collect=True); risks, risk = risk_profile(val_rows)
    result = {"backbone": name, "cell": cell, "fold": fold, "seed": seed, "status": "COMPLETE", **val_metric, **risk, "best_epoch": best_epoch, "epochs_ran": len(history), "initial_model_state_hash": initial_hash, "selected_model_state_hash": tensor_hash(model), "parameter_count": int(sum(p.numel() for p in model.parameters())), "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/") if save else ""}
    if save:
        manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best, "selected_model_state_hash": result["selected_model_state_hash"], "finished_at": time.time(), "wall_time_seconds": time.time() - started})
        write_json(run_root / "run_manifest.json", manifest); write_csv(run_root / "training_history.csv", history); write_csv(run_root / "validation_per_battery.csv", val_rows); write_json(run_root / "validation_metrics.json", val_metric); write_csv(run_root / "source_domain_risk.csv", risks); write_json(run_root / "risk_profile.json", risk); write_json(run_root / "training_order_hashes.json", {"epochs": order_hashes, "same_loader_seed": seed})
        if pack:
            arrays = {k: np.concatenate([p[k] for p in pack], axis=0) for k in ("prediction", "target", "mask", "anchor", "battery_id", "dataset")}; np.savez_compressed(run_root / "validation_predictions.npz", **arrays)
    return result


def smoke(device: torch.device, names: tuple[str, ...] = BACKBONES) -> None:
    for name in names:
        if name == "Mamba2":
            audit = audit_mamba_environment()
            if not audit["available"]:
                print(json.dumps({"smoke": "NOT_RUN_DEPENDENCY_FAILURE", "backbone": name, "audit": audit}, ensure_ascii=False), flush=True)
                continue
        for cell in CELLS:
            set_seed(SEEDS[0]); result = fit_cell(name, cell, FOLDS[0], SEEDS[0], device, epochs_override=2, save=False)
            if result["parameter_count"] <= 0: raise RuntimeError("invalid parameter count")
            print(json.dumps({"smoke": "PASS", "backbone": name, "cell": cell, "parameter_count": result["parameter_count"]}, ensure_ascii=False), flush=True)


def load_existing_result(name: str, cell: str, fold: str, seed: int) -> dict[str, Any] | None:
    run_root = OUT / name / cell / fold / f"seed{seed}"
    required = ("run_manifest.json", "validation_metrics.json", "risk_profile.json", "validation_per_battery.csv", "training_history.csv", "training_order_hashes.json")
    if not all((run_root / item).is_file() for item in required):
        return None
    manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE":
        return None
    metrics = json.loads((run_root / "validation_metrics.json").read_text(encoding="utf-8")); risk = json.loads((run_root / "risk_profile.json").read_text(encoding="utf-8"))
    return {"backbone": name, "cell": cell, "fold": fold, "seed": seed, "status": "REUSED_COMPLETE", **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "initial_model_state_hash": manifest["initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "parameter_count": manifest["parameter_count"], "outer_test_accessed": manifest["outer_test_accessed"], "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--smoke", action="store_true"); parser.add_argument("--epochs", type=int, default=None); parser.add_argument("--backbones", nargs="*", choices=BACKBONES, default=list(BACKBONES)); args = parser.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke: smoke(device, tuple(args.backbones)); return 0
    rows = []
    incompatible: list[dict[str, Any]] = []
    for name in args.backbones:
        if name == "Mamba2":
            audit = audit_mamba_environment()
            if not audit["available"]:
                incompatible.append({"backbone": name, "status": "INCOMPATIBLE_NO_RUN", "reason": audit})
                continue
        for fold in FOLDS:
            for seed in SEEDS:
                for cell in CELLS:
                    existing = load_existing_result(name, cell, fold, seed)
                    rows.append(existing if existing is not None else fit_cell(name, cell, fold, seed, device, args.epochs, save=True))
    write_csv(OUT / "summary_per_backbone_fold_seed.csv", rows)
    write_json(OUT / "execution_manifest.json", {"status": "COMPLETE", "requested_backbones": list(args.backbones), "completed_backbones": sorted({str(r["backbone"]) for r in rows}), "incompatible_backbones": incompatible, "folds": list(FOLDS), "seeds": list(SEEDS), "cells": list(CELLS), "row_count": len(rows), "outer_test_accessed": False, "checkpoint_artifacts_retained": False, "device": str(device), "resume_supported": True})
    print(json.dumps({"status": "COMPLETE", "rows": len(rows)}, ensure_ascii=False, indent=2), flush=True); return 0


if __name__ == "__main__": raise SystemExit(main())
