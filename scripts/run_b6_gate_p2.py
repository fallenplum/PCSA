"""Strict B6 P2 gate training from source-train OOF predictions."""
from __future__ import annotations

import hashlib
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.b6_complementarity.gate_features import build_gate_features
from src.analysis.b6_complementarity.metric_harmonization import battery_equal_mape, per_battery_mape
from src.models.b6_dsad.gate import DSADGate, trainable_parameter_count

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
HASH_SEED = 20261001


def seed_all(seed: int = SEED) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gate_split(fold: str, names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort([hashlib.sha256(f"{HASH_SEED}|{fold}|{name}".encode("utf8")).hexdigest() for name in names])
    n_meta = max(1, int(round(0.2 * len(names))))
    return order[n_meta:], order[:n_meta]


def train_gate(x: np.ndarray, y: np.ndarray, train_idx: np.ndarray, meta_idx: np.ndarray, device: torch.device) -> tuple[DSADGate, dict[str, object]]:
    model = DSADGate().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y.astype(np.float32)).to(device)
    best_state = None
    best_meta = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.mean((model(xt[train_idx]) - yt[train_idx]) ** 2)
        loss = loss + 1e-4 * sum(torch.sum(p ** 2) for p in model.parameters())
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            train_mse = float(torch.mean((model(xt[train_idx]) - yt[train_idx]) ** 2).item())
            meta_mse = float(torch.mean((model(xt[meta_idx]) - yt[meta_idx]) ** 2).item())
        history.append({"epoch": epoch, "train_mse": train_mse, "meta_mse": meta_mse})
        if meta_mse < best_meta - 1e-10:
            best_meta = meta_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 30:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "best_meta_mse": best_meta, "history": history}


def eval_fold(fold: str, gate_root: Path, device: torch.device) -> dict[str, object]:
    seed_all()
    started = time.perf_counter()
    oof = np.load(gate_root / fold / "source_train_oof.npz", allow_pickle=False)
    raw_path = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42" / fold / "features" / "moirai_features.npz"
    raw = np.load(raw_path, allow_pickle=False)
    assert np.array_equal(oof["source_rows"], np.flatnonzero(raw["split"] == "train"))
    names = raw["file_name"][oof["source_rows"]].astype(str)
    anchor = raw["soh_input"][oof["source_rows"], 99].astype(np.float32)[:, None]
    x_oof = build_gate_features(oof["b0_prefix"], oof["b5_coefficients"], oof["b0_prediction"] - anchor, oof["b5_prediction"] - anchor)
    train_idx, meta_idx = gate_split(fold, names)
    model, train_info = train_gate(x_oof, oof["alpha_mse"], train_idx, meta_idx, device)
    out_fold = ROOT / "results/b6_gate_dev" / fold
    out_fold.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_fold / "gate_best.pt")
    (out_fold / "gate_training.json").write_text(json.dumps({"train_count": int(len(train_idx)), "meta_count": int(len(meta_idx)), "train_ids": names[train_idx].tolist(), "meta_ids": names[meta_idx].tolist(), "parameter_count": trainable_parameter_count(model), "wall_seconds": time.perf_counter() - started, "gpu_seconds": 0.0 if device.type == "cpu" else None, "source_validation_used_for_fit_or_selection": False, **train_info}, indent=2), encoding="utf8")

    p1 = np.load(ROOT / "results" / "b6_complementarity" / fold / "p1_predictions.npz", allow_pickle=False)
    val_anchor = raw["soh_input"][p1["global_index"], 99].astype(np.float32)[:, None]
    x_val = build_gate_features(p1["b0_prefix"], p1["b5_coefficients"], p1["b0_prediction"] - val_anchor, p1["b5_prediction"] - val_anchor)
    with torch.no_grad():
        alpha_hat = model(torch.from_numpy(x_val).to(device)).detach().cpu().numpy().astype(np.float64)
    # Seal predicted weights before accessing validation labels for evaluation.
    np.savez_compressed(out_fold / "gate_inference.npz", file_name=p1["file_name"], alpha_hat=alpha_hat)
    b0, b5, target, mask = p1["b0_prediction"], p1["b5_prediction"], p1["target"], p1["target_mask"]
    b6 = (1.0 - alpha_hat[:, None]) * b0 + alpha_hat[:, None] * b5
    alpha_mse = p1["alpha_mse"].astype(np.float64)
    b0_mape = battery_equal_mape(b0, target, mask)
    b5_mape = battery_equal_mape(b5, target, mask)
    b6_mape = battery_equal_mape(b6, target, mask)
    simple_mape = battery_equal_mape(0.5 * b0 + 0.5 * b5, target, mask)
    p1_summary = json.loads((ROOT / "results" / "b6_complementarity" / "P1_SUMMARY.json").read_text(encoding="utf8"))
    p1_fold = next(item for item in p1_summary["folds"] if item["fold"] == fold)
    global_alpha = float(json.loads((gate_root / fold / "summary.json").read_text(encoding="utf8"))["global_alpha"])
    global_mape = battery_equal_mape((1.0 - global_alpha) * b0 + global_alpha * b5, target, mask)
    hard_mape = float(p1_fold["Oracle_Hard_battery_equal_mape_percent"])
    oracle_mape = float(p1_fold["Oracle_Convex_MAPE_battery_equal_mape_percent"])
    rho = float(spearmanr(alpha_hat, alpha_mse).statistic) if len(alpha_hat) > 2 else float("nan")
    b0_err = per_battery_mape(b0, target, mask)
    b5_err = per_battery_mape(b5, target, mask)
    better = (b5_err < b0_err).astype(int)
    ranks = rankdata(alpha_hat, method="average") - 1.0
    pos, neg = better == 1, better == 0
    auc = float((ranks[pos].sum() - pos.sum() * (pos.sum() - 1) / 2) / (pos.sum() * neg.sum())) if pos.sum() and neg.sum() else float("nan")
    branch_pred = alpha_hat >= 0.5
    balanced_acc = float(0.5 * ((branch_pred[pos]).mean() if pos.any() else 0.0) + 0.5 * ((~branch_pred[neg]).mean() if neg.any() else 0.0))
    recovery_denom = b0_mape - oracle_mape
    recovery = (b0_mape - b6_mape) / recovery_denom if recovery_denom > 0 else float("nan")
    np.savez_compressed(out_fold / "p2_validation.npz", alpha_hat=alpha_hat, alpha_mse=alpha_mse, branch_b5_better=better, file_name=p1["file_name"], b6_prediction=b6, target=target, target_mask=mask)
    b6_err = per_battery_mape(b6, target, mask)
    with (out_fold / "per_battery_p2.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["battery_id", "alpha_hat", "alpha_mse", "B5_better", "B0_MAPE", "B5_MAPE", "B6_MAPE"])
        writer.writerows(zip(p1["file_name"], alpha_hat, alpha_mse, better, b0_err, b5_err, b6_err))
    summary = {
        "fold": fold, "battery_count": int(len(target)),
        "B0_battery_equal_mape_percent": float(b0_mape), "B5_battery_equal_mape_percent": float(b5_mape),
        "SIMPLE_AVG_battery_equal_mape_percent": float(simple_mape), "GLOBAL_MIX_battery_equal_mape_percent": float(global_mape),
        "B6_GATED_battery_equal_mape_percent": float(b6_mape), "Oracle_Hard_battery_equal_mape_percent": hard_mape,
        "Oracle_Convex_MAPE_battery_equal_mape_percent": oracle_mape, "B6_gain_vs_B0_pp": float(b0_mape - b6_mape),
        "B6_gain_vs_GLOBAL_MIX_pp": float(global_mape - b6_mape), "oracle_recovery_fraction": float(recovery),
        "alpha_mae": float(np.mean(np.abs(alpha_hat - alpha_mse))), "alpha_spearman": rho,
        "branch_choice_roc_auc": auc, "branch_choice_balanced_accuracy": balanced_acc,
        "global_alpha": global_alpha, "outer_test": "sealed_not_evaluated",
    }
    (out_fold / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


def main() -> int:
    seed_all()
    p1 = json.loads((ROOT / "results" / "b6_complementarity" / "P1_SUMMARY.json").read_text(encoding="utf8"))
    if p1.get("status") != "PASS":
        payload = {"protocol": "B6_DSAD_V1_P2", "status": "NOT_RUN_P1_STOP", "reason": f"P1 status={p1.get('status')}; strict Gate C must pass", "outer_test": "sealed_not_evaluated"}
        out = ROOT / "results" / "b6_gate_dev"; out.mkdir(parents=True, exist_ok=True)
        (out / "P2_STATUS.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")
        print(json.dumps(payload, indent=2, ensure_ascii=False)); return 0
    device = torch.device("cpu")
    protocol = {"seed": SEED, "hash_seed": HASH_SEED, "architecture": "LayerNorm144-Linear32-GELU-Dropout0.10-Linear1-Sigmoid", "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "explicit_l2": 1e-4, "max_epochs": 200, "early_stopping_patience": 30, "checkpoint_selection": "source-train OOF meta MSE only", "batch": "full battery batch", "gate_meta_fraction": 0.2, "disagreement_coordinates": "predicted residuals on all Hmax=5000 positions; no future mask", "recovery_aggregation": "equal-fold mean of defined per-fold ratios; exclude denominator<=0", "validation_inference": "reuse frozen full-source branch predictions from P1", "device": str(device)}
    out = ROOT / "results/b6_gate_dev"; out.mkdir(parents=True, exist_ok=True)
    protocol["source_hashes"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), ROOT / "src/models/b6_dsad/gate.py", ROOT / "src/analysis/b6_complementarity/gate_features.py")}
    (out / "P2_PROTOCOL_LOCK.json").write_text(json.dumps(protocol, indent=2), encoding="utf8")
    gate_root = ROOT / "results" / "b6_gate_c_dev"
    summaries = [eval_fold(fold, gate_root, device) for fold in FOLDS]
    keys = ("B0_battery_equal_mape_percent", "B5_battery_equal_mape_percent", "SIMPLE_AVG_battery_equal_mape_percent", "GLOBAL_MIX_battery_equal_mape_percent", "B6_GATED_battery_equal_mape_percent", "Oracle_Hard_battery_equal_mape_percent", "Oracle_Convex_MAPE_battery_equal_mape_percent", "B6_gain_vs_B0_pp", "B6_gain_vs_GLOBAL_MIX_pp", "oracle_recovery_fraction", "alpha_mae", "alpha_spearman", "branch_choice_roc_auc", "branch_choice_balanced_accuracy")
    macro = {key: float(np.nanmean([s[key] for s in summaries])) for key in keys}
    gains = [s["B6_gain_vs_B0_pp"] for s in summaries]
    hard_gain = float(np.mean([summaries[i]["B0_battery_equal_mape_percent"] - summaries[i]["B6_GATED_battery_equal_mape_percent"] for i in (0, 1)]))
    primary = {"macro_gain_vs_B0_ge_0.08pp": macro["B6_gain_vs_B0_pp"] >= 0.08, "improves_vs_B0_on_at_least_3_of_4": sum(g > 0 for g in gains) >= 3, "hard_mean_HUST_ISU_nonregression": hard_gain >= 0.0, "no_fold_regression_over_0.15pp": min(gains) >= -0.15, "beats_global_mix_by_0.04pp": macro["B6_gain_vs_GLOBAL_MIX_pp"] >= 0.04, "recovers_30pct_oracle_gain": macro["oracle_recovery_fraction"] >= 0.30}
    mechanism = {"alpha_spearman_ge_0.25": macro["alpha_spearman"] >= 0.25, "branch_auc_ge_0.65": macro["branch_choice_roc_auc"] >= 0.65}
    status = "PASS" if all(primary.values()) and any(mechanism.values()) else "UNSUPPORTED"
    payload = {"protocol": "B6_DSAD_V1_P2", "status": status, "device": str(device), "folds": summaries, "macro": macro, "hard_mean_gain_HUST_ISU_pp": hard_gain, "primary_gate": primary, "mechanism_gate": mechanism, "outer_test": "sealed_not_evaluated", "stop_rule": "P2 pass authorizes P2B" if status == "PASS" else "P2 stop; P2B and outer test remain sealed"}
    out = ROOT / "results" / "b6_gate_dev"; out.mkdir(parents=True, exist_ok=True)
    (out / "P2_STATUS.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(payload, indent=2, ensure_ascii=False)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
