"""B6 P1 complementarity and oracle headroom audit.

This script only materializes source-validation predictions for the four
locked development folds.  It never reads or evaluates the outer test split.
The optional global scalar is accepted only from a separate source-train OOF
cross-fit artifact; without that artifact P1 remains pending and cannot pass.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.b6_complementarity.metric_harmonization import battery_equal_mape, per_battery_mape, paper_style_metrics
from src.analysis.b6_complementarity.oracle_mixture import convex_alpha_mape, convex_alpha_mse, hard_oracle
from src.models.b5_pafsd import PredictabilityAlignedFunctionalDecoder
from src.models.pcsa_minimality_r4 import MinimalAnchoredTrajectoryModel
from src.analysis.predictive_subspace.spline_basis import build_cubic_spline_matrix

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
K = 100
HMAX = 5000
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"
B0_ROOT = ROOT / "results" / "rde_b1_dev" / "B0"
B5_ROOT = ROOT / "results" / "b5_pafsd_dev" / "B5"


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", default=str(ROOT / "results" / "b6_complementarity"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def strict() -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def b0_hidden(model: MinimalAnchoredTrajectoryModel, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    tokens = model.moirai_projection(x.float())
    tokens = tokens + model.cycle_position[:, : x.shape[1]]
    tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
    tokens = model.temporal_encoder(tokens, src_key_padding_mask=~mask)
    tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
    return tokens.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1).to(tokens)


@torch.no_grad()
def infer(model, features: np.ndarray, cycle_mask: np.ndarray, anchor: np.ndarray, device: torch.device, kind: str) -> tuple[np.ndarray, np.ndarray | None]:
    x = torch.from_numpy(features).to(device)
    m = torch.from_numpy(cycle_mask.astype(bool)).to(device)
    a = torch.from_numpy(anchor.astype(np.float32)).to(device)
    if kind == "b0":
        model.eval()
        y = model(x, m, trajectory_baseline=a).float().cpu().numpy()
        h = b0_hidden(model, x, m).float().cpu().numpy()
        return y, h
    model.eval()
    y = model(x, m, trajectory_baseline=a).float().cpu().numpy()
    c = model.predict_coefficients(x, m).float().cpu().numpy()
    return y, c


def load_b5(path: Path, feature_dim: int, device: torch.device) -> PredictabilityAlignedFunctionalDecoder:
    spline = torch.from_numpy(build_cubic_spline_matrix(HMAX, 64))
    model = PredictabilityAlignedFunctionalDecoder(
        moirai_dim=feature_dim,
        spline_matrix=spline,
        hidden_dim=128,
        horizon=HMAX,
        rank=8,
        temporal_layers=2,
        n_heads=4,
        dropout=0.2,
        mean_residual=torch.zeros(HMAX),
    ).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.use_trajectory_baseline = True
    return model


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    a = args()
    strict()
    device = torch.device(a.device)
    out_root = Path(a.output_root)
    fold_rows = []
    for fold in FOLDS:
        data = np.load(FEATURE_ROOT / fold / "features" / "moirai_features.npz", allow_pickle=False)
        val = np.flatnonzero(data["split"] == "val")
        features = data["moirai_cycle_features"][val]
        cmask = data["cycle_attn_mask"][val].astype(bool)
        target = data["soh_trajectory"][val].astype(np.float32)
        target_mask = data["trajectory_mask"][val].astype(bool)
        target_mask[:, :K] = False
        anchor = data["soh_input"][val, K - 1].astype(np.float32)
        b0 = MinimalAnchoredTrajectoryModel(moirai_dim=features.shape[-1], hidden_dim=128, horizon=HMAX, anchor_count=128, temporal_layers=2, n_heads=4, dropout=0.2).to(device)
        b0.load_state_dict(torch.load(B0_ROOT / fold / "seed2024" / "best_model.pt", map_location=device, weights_only=True))
        b0_pred, b0_h = infer(b0, features, cmask, anchor, device, "b0")
        b5_preds, b5_coeffs = [], []
        for init in ("init1_b4_projection", "init2_deterministic_random"):
            model = load_b5(B5_ROOT / fold / "seed2024" / init / "best_model.pt", features.shape[-1], device)
            pred, coeff = infer(model, features, cmask, anchor, device, "b5")
            b5_preds.append(pred)
            b5_coeffs.append(coeff)
            del model
        b5_pred = np.mean(np.stack(b5_preds), axis=0)
        b5_coeff = np.mean(np.stack(b5_coeffs), axis=0)
        hard_pred, hard_choice = hard_oracle(b0_pred, b5_pred, target, target_mask)
        alpha_mse = convex_alpha_mse(b0_pred, b5_pred, target, target_mask)
        alpha_mape, mape_opt = convex_alpha_mape(b0_pred, b5_pred, target, target_mask)
        convex_mse_pred = (1.0 - alpha_mse[:, None]) * b0_pred + alpha_mse[:, None] * b5_pred
        convex_mape_pred = (1.0 - alpha_mape[:, None]) * b0_pred + alpha_mape[:, None] * b5_pred
        fold_out = out_root / fold
        fold_out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fold_out / "p1_predictions.npz", b0_prediction=b0_pred, b5_prediction=b5_pred, b5_init1_prediction=b5_preds[0], b5_init2_prediction=b5_preds[1], target=target, target_mask=target_mask, b0_prefix=b0_h, b5_coefficients=b5_coeff, alpha_mse=alpha_mse, alpha_mape=alpha_mape, oracle_hard_prediction=hard_pred, oracle_convex_mse_prediction=convex_mse_pred, oracle_convex_mape_prediction=convex_mape_pred, file_name=data["file_name"][val], global_index=val)
        b0_err = per_battery_mape(b0_pred, target, target_mask)
        b5_err = per_battery_mape(b5_pred, target, target_mask)
        hard_err = per_battery_mape(hard_pred, target, target_mask)
        mse_err = per_battery_mape(convex_mse_pred, target, target_mask)
        rows = []
        for i in range(len(val)):
            rows.append({"battery_id": str(data["file_name"][val[i]]), "global_index": int(val[i]), "B0_MAPE": float(b0_err[i]), "B5_MAPE": float(b5_err[i]), "oracle_hard_MAPE": float(hard_err[i]), "oracle_convex_mse_MAPE": float(mse_err[i]), "oracle_convex_mape_MAPE": float(mape_opt[i]), "alpha_star_mse": float(alpha_mse[i]), "alpha_star_mape": float(alpha_mape[i]), "B5_better": int(hard_choice[i])})
        with (fold_out / "per_battery_complementarity.csv").open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        b0m, b5m, hm, mm = [float(np.mean(x)) for x in (b0_err, b5_err, hard_err, mape_opt)]
        fold_summary = {"fold": fold, "battery_count": len(val), "B0_battery_equal_mape_percent": b0m, "B5_battery_equal_mape_percent": b5m, "Oracle_Hard_battery_equal_mape_percent": hm, "Oracle_Convex_MSE_battery_equal_mape_percent": float(np.mean(mse_err)), "Oracle_Convex_MAPE_battery_equal_mape_percent": mm, "B5_wins": int(hard_choice.sum()), "B5_win_fraction": float(hard_choice.mean()), "alpha_mse_mean": float(alpha_mse.mean()), "alpha_mape_mean": float(alpha_mape.mean()), "source_validation_only": True, "outer_test": "sealed_not_evaluated"}
        write_json(fold_out / "summary.json", fold_summary)
        fold_rows.append(fold_summary)
        del b0
        if device.type == "cuda": torch.cuda.empty_cache()
    macro = {key: float(np.mean([r[key] for r in fold_rows])) for key in ("B0_battery_equal_mape_percent", "B5_battery_equal_mape_percent", "Oracle_Hard_battery_equal_mape_percent", "Oracle_Convex_MSE_battery_equal_mape_percent", "Oracle_Convex_MAPE_battery_equal_mape_percent")}
    macro.update({"oracle_hard_gain_vs_B0_pp": macro["B0_battery_equal_mape_percent"] - macro["Oracle_Hard_battery_equal_mape_percent"], "oracle_convex_mape_gain_vs_B0_pp": macro["B0_battery_equal_mape_percent"] - macro["Oracle_Convex_MAPE_battery_equal_mape_percent"], "B5_wins_total": int(sum(r["B5_wins"] for r in fold_rows)), "folds_with_B5_fraction_between_0_25_0_75": int(sum(0.25 <= r["B5_win_fraction"] <= 0.75 for r in fold_rows))})
    payload = {"protocol": "B6_DSAD_V1_P1", "seed": SEED, "folds": fold_rows, "macro": macro, "global_mix": {"status": "PENDING_SOURCE_TRAIN_OOF"}, "gates": {"A_oracle_headroom": bool(macro["oracle_hard_gain_vs_B0_pp"] >= 0.15 or macro["oracle_convex_mape_gain_vs_B0_pp"] >= 0.20), "B_branch_complementarity": bool(macro["folds_with_B5_fraction_between_0_25_0_75"] >= 3), "C_adaptive_oracle_vs_global": False, "status": "PENDING_GLOBAL_OOF"}, "outer_test": "sealed_not_evaluated"}
    write_json(out_root / "P1_SUMMARY.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
