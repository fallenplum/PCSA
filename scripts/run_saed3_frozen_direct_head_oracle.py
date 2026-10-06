"""Recover SAED3's selected encoder and train a frozen direct-head oracle.

SAED3 did not retain checkpoints.  This runner replays the original four
source-validation fits, verifies initial/selected state hashes against the
committed manifests, freezes the selected encoder, and then trains only a
small ``[z_deg, horizon] -> delta-SOH`` MLP.  The original selected model is
never used with outer-test rows and the temporary replay artifacts are deleted
after the receipt is written.
"""
from __future__ import annotations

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
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_saed0 as saed0
import run_saed3_electrochemical_dynamics as original

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
CONTEXT = 100
HORIZON = 5000
QUERY_COUNT = 128
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)
OUT = ROOT / "results/saed3_frozen_direct_head_oracle"
REFERENCE = ROOT / "results/saed3_electrochemical_dynamics/R1_ELECTROCHEMICAL_DYNAMICS"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def hash_state(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8")); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def hash_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(array).tobytes(order="C")).hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


class FrozenDirectHead(nn.Module):
    """Horizon-conditioned residual readout in the encoded SOH coordinate."""

    def __init__(self, d_model: int = 128, hidden: int = 256, query_count: int = QUERY_COUNT) -> None:
        super().__init__()
        self.query_count = int(query_count)
        self.head = nn.Sequential(nn.Linear(d_model + 2, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1))
        positions = torch.from_numpy(QUERY_INDICES.astype(np.float32)) / float(HORIZON - 1)
        self.register_buffer("horizon", torch.stack([positions, positions.square()], dim=-1), persistent=True)
        self.register_buffer("query_positions", torch.from_numpy(QUERY_INDICES.astype(np.float32)), persistent=True)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        horizon = self.horizon.to(device=latent.device, dtype=latent.dtype).unsqueeze(0).expand(latent.shape[0], -1, -1)
        z = latent.unsqueeze(1).expand(-1, self.query_count, -1)
        return self.head(torch.cat([z, horizon], dim=-1)).squeeze(-1)


def collect_features(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    latents: list[np.ndarray] = []; anchors: list[np.ndarray] = []; targets: list[np.ndarray] = []; masks: list[np.ndarray] = []
    ids: list[str] = []; datasets: list[str] = []; indices: list[int] = []
    with torch.no_grad():
        for raw in loader:
            batch = saed0.batch_to_device(raw, device)
            z, _router, _thermo, _kin = model.encode_history(batch["curves"], batch["physical"], batch["cycle_mask"])
            latents.append(z.float().cpu().numpy())
            anchors.append(batch["anchor_soh"].float().cpu().numpy())
            targets.append(batch["target"].float().cpu().numpy()[:, QUERY_INDICES])
            masks.append(batch["target_mask"].bool().cpu().numpy()[:, QUERY_INDICES])
            ids.extend(str(v) for v in batch["battery_id"]); datasets.extend(str(v) for v in batch["dataset"])
            indices.extend(int(v) for v in batch["source_index"].cpu().tolist())
    return {
        "latent": np.concatenate(latents), "anchor": np.concatenate(anchors), "target": np.concatenate(targets),
        "mask": np.concatenate(masks), "battery_id": np.asarray(ids), "dataset": np.asarray(datasets), "source_index": np.asarray(indices, dtype=np.int64),
    }


def metric_eval(head: FrozenDirectHead, features: dict[str, Any], device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    head.eval()
    with torch.no_grad():
        z = torch.from_numpy(features["latent"]).to(device)
        anchor = torch.from_numpy(features["anchor"]).to(device)
        delta = head(z)
        pred_q = delta + anchor.unsqueeze(-1)
        full = n1.interpolate_queries(pred_q.float(), head.query_positions.float(), HORIZON).cpu().numpy()
    rows = n1.metric_rows(full, features["target_full"], features["mask_full"], features["battery_id"].tolist(), features["dataset"].tolist())
    by_domain: dict[str, list[float]] = {}
    for row in rows: by_domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    domain_values = np.asarray([np.mean(v) for _, v in sorted(by_domain.items())], dtype=np.float64)
    metric = {
        "battery_count": len(rows), "dataset_count": len(domain_values),
        "dataset_macro_mape_percent": float(domain_values.mean()), "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])),
        "mae": float(np.mean([r["mae"] for r in rows])), "rmse": float(np.mean([r["rmse"] for r in rows])),
        "tau50_mape_percent": float(np.nanmean([r["tau50_mape_percent"] for r in rows])),
        "tau100_mape_percent": float(np.nanmean([r["tau100_mape_percent"] for r in rows])),
        "tau200_mape_percent": float(np.nanmean([r["tau200_mape_percent"] for r in rows])),
        "source_domain_risk_std_percent": float(domain_values.std()), "source_domain_risk_max_percent": float(domain_values.max()), "source_domain_risk_min_percent": float(domain_values.min()),
    }
    return rows, metric


def full_features(features: dict[str, Any], data: dict[str, np.ndarray]) -> dict[str, Any]:
    # Keep q-grid training arrays compact, but metric_eval needs the complete
    # target/mask trajectories for canonical interpolation metrics.
    out = dict(features)
    full_indices = out["source_index"]
    out["target_full"] = data["soh_trajectory"][full_indices].astype(np.float32)
    out["mask_full"] = data["trajectory_mask"][full_indices].astype(bool)
    return out


def train_frozen_head(fold: str, seed: int, model: nn.Module, train_features: dict[str, Any], val_features: dict[str, Any], device: torch.device, original_hashes: dict[str, Any], best_epoch_original: int) -> dict[str, Any]:
    output = OUT / fold / f"seed{seed}"; output.mkdir(parents=True, exist_ok=True)
    set_seed(seed + 91000)
    head = FrozenDirectHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed + 91000)
    train_tensor = TensorDataset(torch.from_numpy(train_features["latent"]), torch.from_numpy(train_features["anchor"]), torch.from_numpy(train_features["target"]), torch.from_numpy(train_features["mask"]))
    train_loader = DataLoader(train_tensor, batch_size=32, shuffle=True, num_workers=0, generator=generator)
    best_metric = math.inf; best_epoch = -1; stale = 0; best_state: dict[str, torch.Tensor] | None = None; history: list[dict[str, Any]] = []
    for epoch in range(1, 41):
        head.train(); loss_total = 0.0
        for z, anchor, target, mask in train_loader:
            z, anchor, target, mask = z.to(device), anchor.to(device), target.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = head(z) + anchor.unsqueeze(-1)
            weights = mask.to(pred.dtype)
            loss = ((pred - target).square() * weights).sum() / weights.sum().clamp_min(1.0)
            loss.backward(); nn.utils.clip_grad_norm_(head.parameters(), 1.0); optimizer.step(); loss_total += float(loss.detach().cpu())
        _, metric = metric_eval(head, val_features, device)
        history.append({"epoch": epoch, "train_loss": loss_total / max(len(train_loader), 1), **metric})
        if metric["dataset_macro_mape_percent"] < best_metric:
            best_metric = float(metric["dataset_macro_mape_percent"]); best_epoch = epoch; stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}
        else:
            stale += 1
            if stale >= 10: break
    if best_state is None: raise RuntimeError(f"frozen head did not select a state for {fold}")
    head.load_state_dict(best_state, strict=True)
    rows, metric = metric_eval(head, val_features, device)
    domain: dict[str, list[float]] = {}
    for row in rows: domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    write_csv(output / "training_history.csv", history); write_csv(output / "validation_per_battery.csv", rows)
    write_csv(output / "source_domain_risk.csv", [{"domain": k, "battery_count": len(v), "risk_mape_percent": float(np.mean(v))} for k, v in sorted(domain.items())])
    write_json(output / "validation_metrics.json", metric)
    receipt = {
        "status": "COMPLETE", "protocol": "SAED3_FROZEN_DIRECT_HEAD_ORACLE", "fold": fold, "seed": seed,
        "original_saed3_selected_best_epoch": int(best_epoch_original), "frozen_head_best_epoch": int(best_epoch), "frozen_head_epochs_ran": len(history),
        "original_hashes": original_hashes, "frozen_encoder_requires_grad": False, "frozen_encoder_grad_none": True,
        "train_feature_sha256": hash_array(train_features["latent"]), "val_feature_sha256": hash_array(val_features["latent"]),
        "head_selected_model_state_hash": hash_state(head), "parameter_count": int(sum(p.numel() for p in head.parameters())),
        "outer_test_accessed": False, "target_domain_labels_used": False, "source_validation_labels_used": True,
        "input": "selected SAED3 degradation_state + encoded cycle horizon; no future SOH/EOL input",
    }
    write_json(output / "run_manifest.json", receipt)
    return {"cell": "FROZEN_SAED3_ENCODER_DIRECT_HEAD", "fold": fold, "seed": seed, **metric, "best_epoch": best_epoch, "original_best_epoch": best_epoch_original, "parameter_count": receipt["parameter_count"], "outer_test_accessed": False}


def callback_factory(fold: str, seed: int, device: torch.device, temp_root: Path, captured: list[dict[str, Any]]) -> Any:
    def callback(**kwargs: Any) -> None:
        model = kwargs["model"]; data = kwargs["data"]; train_ds = kwargs["train_ds"]; val_ds = kwargs["val_ds"]
        model.eval()
        for parameter in model.parameters(): parameter.requires_grad_(False); parameter.grad = None
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=False, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
        train_features = full_features(collect_features(model, train_loader, device), data)
        val_features = full_features(collect_features(model, val_loader, device), data)
        ref = REFERENCE / fold / f"seed{seed}" / "run_manifest.json"
        ref_meta = json.loads(ref.read_text(encoding="utf-8")) if ref.is_file() else {}
        original_hashes = {
            "replay_initial_model_state_hash": kwargs.get("initial_model_state_hash"),
            "replay_selected_model_state_hash": hash_state(model),
            "reference_initial_model_state_hash": ref_meta.get("initial_model_state_hash"),
            "reference_selected_model_state_hash": ref_meta.get("selected_model_state_hash"),
            "initial_hash_match": kwargs.get("initial_model_state_hash") == ref_meta.get("initial_model_state_hash"),
            "selected_hash_match": hash_state(model) == ref_meta.get("selected_model_state_hash"),
            "reference_manifest": str(ref.relative_to(ROOT)).replace("\\", "/") if ref.is_file() else None,
        }
        captured.append(train_frozen_head(fold, seed, model, train_features, val_features, device, original_hashes, int(kwargs["best_epoch"])))
    return callback


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []; captured: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="_saed3_replay_", dir=str(ROOT / "results")) as temp_name:
        original.OUT = Path(temp_name)
        for fold in FOLDS:
            print(json.dumps({"stage": "SAED3-replay-frozen-head", "fold": fold}, ensure_ascii=False), flush=True)
            before = len(captured)
            row = original.train_cell(fold, SEED, device, selected_model_callback=callback_factory(fold, SEED, device, Path(temp_name), captured))
            if len(captured) != before + 1: raise RuntimeError(f"frozen callback missing for {fold}")
            rows.append(captured[-1])
    write_csv(OUT / "summary_per_fold.csv", rows)
    mean = float(np.mean([r["dataset_macro_mape_percent"] for r in rows]))
    payload = {
        "status": "COMPLETE" if len(rows) == len(FOLDS) and all(bool(r["outer_test_accessed"]) is False for r in rows) else "INCOMPLETE",
        "protocol": "SAED3_FROZEN_DIRECT_HEAD_ORACLE", "folds": list(FOLDS), "seed": SEED,
        "mean_dataset_macro_mape_percent": mean, "original_saed3_mean": 2.1314759017205893,
        "outer_test_accessed": False, "target_domain_labels_used": False,
        "interpretation": "This is a decoder diagnostic: the selected SAED3 encoder is replayed and frozen; only the direct horizon-conditioned residual head is optimized.",
        "rows": rows,
    }
    write_json(OUT / "SAED3_FROZEN_DIRECT_HEAD_ORACLE.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
