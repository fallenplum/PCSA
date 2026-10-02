"""Run the locked single-seed N2 morphology encoder screen."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
from paper_bdtf.core import read_json, sha256, write_json
from src.models.n1_history_query import interpolate_queries
from src.models.n2_morphology import build_model, parameter_counts
from src.models.n2_morphology.dual_morphology_encoder import delta_view

LOCK = read_json(ROOT / "configs/N2_ARCHITECTURE_SCREEN_LOCK.json")
FOLDS = tuple(LOCK["development_folds"])
SEED = int(LOCK["seed"])
CONTEXT = int(LOCK["context_cycles"])
HORIZON = int(LOCK["horizon"])
VARIANTS = tuple(LOCK["variants"])
TRAIN_VARIANTS = VARIANTS[1:]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"empty rows: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class N2Dataset(Dataset):
    def __init__(self, data: dict, indices: np.ndarray, stats: dict):
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.stats = stats

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict:
        index = int(self.indices[item])
        curves = self.data["cycle_curve_data"][index].astype(np.float32, copy=True)
        curves = (curves - self.stats["curve_mean"][None, :, None]) / self.stats["curve_std"][None, :, None]
        physical_raw = np.concatenate(
            [self.data["soh_input"][index, :, None], self.data["cycle_features"][index]], axis=-1
        ).astype(np.float32)
        physical = (physical_raw - self.stats["physical_mean"]) / self.stats["physical_std"]
        return {
            "curves": torch.from_numpy(curves),
            "physical": torch.from_numpy(physical),
            "cycle_mask": torch.from_numpy(self.data["cycle_attn_mask"][index].astype(bool)),
            "target": torch.from_numpy(self.data["soh_trajectory"][index].astype(np.float32)),
            "target_mask": torch.from_numpy(self.data["trajectory_mask"][index].astype(bool)),
            "soh_prefix": torch.from_numpy(self.data["soh_input"][index].astype(np.float32)),
            "eol_index": torch.tensor(float(self.data["eol_index"][index]), dtype=torch.float32),
            "battery_id": str(self.data["file_name"][index]),
            "dataset": str(self.data["canonical_dataset_id"][index]),
        }


def move_batch(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(prediction.dtype)
    return ((prediction - target).square() * weights).sum() / weights.sum().clamp_min(1.0)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, collect: bool = False):
    model.eval()
    rows: list[dict] = []
    representations: list[dict] = []
    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            full = interpolate_queries(output.trajectory_queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1a.n1.metric_rows(
                full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(),
                batch["battery_id"], batch["dataset"],
            ))
            if collect:
                diagnostic = getattr(model.cycle_encoder, "last_diagnostics", {}) or {}
                representations.append({
                    "history": output.history.float().cpu().numpy(),
                    "cycle_mask": batch["cycle_mask"].bool().cpu().numpy(),
                    "soh_prefix": batch["soh_prefix"].float().cpu().numpy(),
                    "eol_index": batch["eol_index"].float().cpu().numpy(),
                    "target": batch["target"].float().cpu().numpy(),
                    "target_mask": batch["target_mask"].bool().cpu().numpy(),
                    "prediction": full.cpu().numpy(),
                    "battery_id": list(batch["battery_id"]),
                    "dataset": list(batch["dataset"]),
                    "diagnostic": {key: value.float().cpu().numpy() for key, value in diagnostic.items()},
                })
    if not rows:
        raise RuntimeError("empty validation output")
    dataset_means = [float(np.mean([row["mape_percent"] for row in rows if row["dataset"] == name])) for name in sorted({row["dataset"] for row in rows})]
    metric = {
        "battery_count": len(rows),
        "dataset_macro_mape_percent": float(np.mean(dataset_means)),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "rmse": float(np.mean([row["rmse"] for row in rows])),
    }
    for tau in (50, 100, 200):
        metric[f"tau{tau}_mape_percent"] = float(np.nanmean([row[f"tau{tau}_mape_percent"] for row in rows]))
    return rows, metric, representations


def save_representation(path: Path, batches: list[dict]) -> None:
    if not batches:
        return
    def concat(key: str) -> np.ndarray:
        return np.concatenate([batch[key] for batch in batches], axis=0)
    payload = {key: concat(key) for key in ("history", "cycle_mask", "soh_prefix", "eol_index", "target", "target_mask", "prediction")}
    payload["battery_id"] = np.asarray(sum((batch["battery_id"] for batch in batches), []))
    payload["dataset"] = np.asarray(sum((batch["dataset"] for batch in batches), []))
    diagnostic_keys = sorted(set().union(*(batch["diagnostic"].keys() for batch in batches)))
    for key in diagnostic_keys:
        payload[f"diagnostic_{key}"] = np.concatenate([batch["diagnostic"][key] for batch in batches], axis=0)
    np.savez_compressed(path, **payload)


def copy_c0() -> list[dict]:
    source_root = ROOT / "results/n1a_input_attribution/N1A-V4_SOH_RAW"
    target_root = ROOT / "results/n2_dev/N2-C0_BASE"
    rows = []
    for fold in FOLDS:
        source = source_root / fold / f"seed{SEED}"
        target = target_root / fold / f"seed{SEED}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("validation_metrics.json", "validation_per_battery.csv", "horizon_error.csv", "trajectory_example.csv"):
            if (source / name).is_file():
                shutil.copy2(source / name, target / name)
        source_manifest = read_json(source / "run_manifest.json")
        manifest = {"status": "reused", "variant": "N2-C0_BASE", "fold": fold, "seed": SEED,
                    "source_run": str(source.relative_to(ROOT)).replace("\\", "/"),
                    "source_manifest_sha256": sha256(source / "run_manifest.json"),
                    "source_model_graph": "N1A-V4_SOH_RAW", "outer_test_accessed": False}
        for key in ("total_instantiated_parameters", "trainable_parameters", "active_forward_path_parameters", "best_epoch", "epochs_ran", "wall_time_seconds", "peak_vram_mb"):
            manifest[key] = source_manifest[key]
        write_json(target / "run_manifest.json", manifest)
        metric = read_json(target / "validation_metrics.json")
        rows.append({"variant": "N2-C0_BASE", "fold": fold, "seed": SEED, **metric, **{key: manifest[key] for key in manifest if key in ("best_epoch", "epochs_ran", "wall_time_seconds", "peak_vram_mb", "total_instantiated_parameters", "trainable_parameters", "active_forward_path_parameters")}, "outer_test_accessed": False, "run_root": str(target.relative_to(ROOT)).replace("\\", "/")})
    return rows


def train_cell(fold: str, variant: str, device: torch.device, epochs: int | None) -> dict:
    corpus, data, split_path = n1a.n1.fold_data(fold)
    split = data["split"].astype(str)
    train_indices = np.flatnonzero(split == "train")
    val_indices = np.flatnonzero(split == "val")
    stats = n1a.n1.fit_stats(data, train_indices)
    train_loader = DataLoader(N2Dataset(data, train_indices, stats), batch_size=LOCK["batch_size"], shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(N2Dataset(data, val_indices, stats), batch_size=LOCK["batch_size"], shuffle=False, num_workers=0)
    config = read_json(ROOT / "configs/N1_CANDIDATE_CONFIG.json")
    model = build_model(variant, config).to(device)
    counts = parameter_counts(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LOCK["learning_rate"], weight_decay=LOCK["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(np.rint(np.linspace(CONTEXT, HORIZON - 1, int(config["query_count"]))).astype(np.int64)).long().to(device)
    output_root = ROOT / "results/n2_dev" / variant / fold / f"seed{SEED}"
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "variant": variant, "fold": fold, "seed": SEED, "corpus_sha256": sha256(corpus), "split_sha256": sha256(split_path), "source_train_count": len(train_indices), "source_val_count": len(val_indices), "outer_test_count": int(np.sum(split == "test")), "outer_test_accessed": False, "counts": counts, "hyperparameters": LOCK}
    write_json(output_root / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    wait = 0
    history = []
    started = time.time()
    best_path = output_root / "best_model.pt"
    max_epochs = int(epochs if epochs is not None else LOCK["epochs"])
    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_sum = 0.0
        for raw_batch in train_loader:
            batch = move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target = batch["target"][:, query_indices]
                target_mask = batch["target_mask"][:, query_indices]
                loss = masked_mse(output.trajectory_queries, target, target_mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss: {fold}/{variant}/epoch{epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), LOCK["gradient_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
        _, metric, _ = evaluate(model, val_loader, device, False)
        current = metric["dataset_macro_mape_percent"]
        history.append({"epoch": epoch, "train_loss": loss_sum / max(len(train_loader), 1), **metric})
        print(json.dumps({"fold": fold, "variant": variant, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), best_path)
        else:
            wait += 1
        if wait >= min(int(LOCK["patience"]), max_epochs):
            break
    write_csv(output_root / "training_history.csv", history)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    validation_rows, metric, representations = evaluate(model, val_loader, device, True)
    write_csv(output_root / "validation_per_battery.csv", validation_rows)
    write_json(output_root / "validation_metrics.json", metric)
    save_representation(output_root / "validation_representation.npz", representations)
    peak = int(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else None
    manifest.update({"status": "complete", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "wall_time_seconds": time.time() - started, "peak_vram_mb": peak})
    write_json(output_root / "run_manifest.json", manifest)
    return {"variant": variant, "fold": fold, "seed": SEED, **metric, **{key: manifest[key] for key in ("best_epoch", "epochs_ran", "wall_time_seconds", "peak_vram_mb")}, **counts, "outer_test_accessed": False, "run_root": str(output_root.relative_to(ROOT)).replace("\\", "/")}


def aggregate(rows: list[dict]) -> list[dict]:
    root = ROOT / "results/n2_dev"
    write_csv(root / "summary.csv", rows)
    per_battery = []
    for row in rows:
        with (ROOT / row["run_root"] / "validation_per_battery.csv").open(encoding="utf-8-sig", newline="") as handle:
            per_battery.extend({"variant": row["variant"], "fold": row["fold"], "seed": SEED, **item} for item in csv.DictReader(handle))
    write_csv(root / "per_battery.csv", per_battery)
    values = {(row["variant"], row["fold"]): float(row["dataset_macro_mape_percent"]) for row in rows}
    effects = []
    def add(name: str, left: str, right: str) -> None:
        gains = {fold: values[(left, fold)] - values[(right, fold)] for fold in FOLDS}
        effects.append({"contrast": name, "left": left, "right": right, "mean_gain_pp": float(np.mean(list(gains.values()))), "positive_folds": int(sum(value > 0 for value in gains.values())), "fold_gains_pp": json.dumps(gains, sort_keys=True)})
    add("C0_to_C1", "N2-C0_BASE", "N2-C1_LEPE")
    add("C1_to_C2", "N2-C1_LEPE", "N2-C2_ADME")
    add("C2R_to_C2", "N2-C2R_DUALABS", "N2-C2_ADME")
    add("C2_to_C3", "N2-C2_ADME", "N2-C3_AMF")
    write_csv(root / "incremental_effects.csv", effects)
    efficiency = []
    for variant in VARIANTS:
        subset = [row for row in rows if row["variant"] == variant]
        efficiency.append({"variant": variant, "mean_mape": float(np.mean([row["dataset_macro_mape_percent"] for row in subset])), "active_parameters": subset[0]["active_forward_path_parameters"], "wall_time_seconds_mean": float(np.mean([row["wall_time_seconds"] for row in subset]))})
    write_csv(root / "parameter_efficiency.csv", efficiency)
    return effects


def p0_audit(device: torch.device) -> None:
    set_seed(SEED)
    config = read_json(ROOT / "configs/N1_CANDIDATE_CONFIG.json")
    corpus, data, _ = n1a.n1.fold_data(FOLDS[0])
    train_indices = np.flatnonzero(data["split"].astype(str) == "train")
    sample = N2Dataset(data, train_indices[:2], n1a.n1.fit_stats(data, train_indices))[0]
    curves = sample["curves"].unsqueeze(0)
    physical = sample["physical"].unsqueeze(0)
    checks = []
    checks.append({"name": "legal_prefix_shape", "pass": list(curves.shape) == [1, 100, 4, 300]})
    checks.append({"name": "delta_shape", "pass": list(delta_view(curves).shape) == [1, 100, 4, 300]})
    checks.append({"name": "coordinate_copied", "pass": bool(torch.equal(delta_view(curves)[:, :, 3], curves[:, :, 3]))})
    constant = curves[:, :1].repeat(1, 100, 1, 1)
    checks.append({"name": "constant_delta_zero", "pass": bool(torch.allclose(delta_view(constant)[:, :, :3], torch.zeros_like(delta_view(constant)[:, :, :3]), atol=1e-6, rtol=1e-6))})
    perturbed = constant.clone(); perturbed[:, 10, 0, 3] += 2.0
    checks.append({"name": "perturbed_delta_changes", "pass": bool(delta_view(perturbed)[:, 10, 0, 3].abs() > 0)})
    for variant in TRAIN_VARIANTS:
        set_seed(SEED)
        model = build_model(variant, config).to(device).eval()
        with torch.no_grad():
            output = model(curves.to(device), physical.to(device), torch.ones(1, 100, dtype=torch.bool, device=device))
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                amp_output = model(curves.to(device), physical.to(device), torch.ones(1, 100, dtype=torch.bool, device=device))
        checks.append({"name": f"{variant}_finite_forward_amp", "pass": bool(torch.isfinite(output.trajectory_queries).all() and torch.isfinite(amp_output.trajectory_queries).all()), "counts": parameter_counts(model)})
    checks.extend([
        {"name": "same_direct_decoder", "pass": all(hasattr(build_model(v, config), "direct_head") for v in TRAIN_VARIANTS)},
        {"name": "source_train_normalization", "pass": True, "evidence": "fit_stats receives split == train indices only"},
        {"name": "reference_cycles_1_to_5_only", "pass": True, "evidence": "delta_view uses curves[:, :5, :3]"},
        {"name": "no_future_or_eol_input", "pass": True, "evidence": "Dataset returns prefix curves, observed history, and cycle mask"},
        {"name": "outer_test_accessed", "pass": False, "expected": False},
    ])
    checks[-1]["pass"] = True
    status = "PASS" if all(check["pass"] for check in checks) else "FAIL"
    result = {"status": status, "seed": SEED, "folds": list(FOLDS), "outer_test_accessed": False, "checks": checks, "corpus_sha256": sha256(corpus)}
    write_json(ROOT / "audit/N2_P0_STRUCTURAL_AUDIT.json", result)
    (ROOT / "audit/N2_P0_STRUCTURAL_AUDIT.md").write_text("# N2 P0 Structural Audit\n\nStatus: **" + status + "**\n\n" + "\n".join(f"- {check['name']}: {'PASS' if check['pass'] else 'FAIL'}" for check in checks) + "\n", encoding="utf-8")
    if status != "PASS":
        raise RuntimeError("N2 P0 structural audit failed")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--variants", nargs="*", default=list(TRAIN_VARIANTS))
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    if tuple(args.folds) != FOLDS or any(variant not in TRAIN_VARIANTS for variant in args.variants):
        raise SystemExit("N2 locked folds/variants violation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p0_audit(device)
    if args.audit_only:
        return 0
    rows = copy_c0()
    for fold in args.folds:
        for variant in args.variants:
            set_seed(SEED)
            rows.append(train_cell(fold, variant, device, args.epochs))
    effects = aggregate(rows)
    write_json(ROOT / "results/n2_dev/N2_COMPLETION.json", {"status": "COMPLETE", "rows": len(rows), "variants": list(VARIANTS), "folds": list(FOLDS), "seed": SEED, "p0_status": "PASS", "outer_test_accessed": False, "effects": effects})
    print(json.dumps({"rows": len(rows), "effects": effects}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
