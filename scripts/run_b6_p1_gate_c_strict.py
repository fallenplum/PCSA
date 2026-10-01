"""Strict source-train OOF audit for B6 P1 Gate C.

Each inner model sees only inner-fit batteries for training and an inner-meta
subset for checkpoint selection. The inner-heldout batteries are assigned to
the feature cache's test split and are only inferred after training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.b6_complementarity.oracle_mixture import convex_alpha_mape, convex_alpha_mse, global_scalar_from_oof
from src.analysis.b6_complementarity.metric_harmonization import battery_equal_mape, per_battery_mape
from src.analysis.predictive_subspace.predictive_factorization import fit_predictive_subspace, extract_b0_prefix_embeddings
from src.analysis.target_geometry.geometry_metrics import fit_masked_basis
from src.models.b5_pafsd import PredictabilityAlignedFunctionalDecoder
from src.models.pcsa_minimality_r4 import MinimalAnchoredTrajectoryModel
from src.analysis.predictive_subspace.spline_basis import build_cubic_spline_matrix

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
HASH_SEED = 20261001
K = 100
HMAX = 5000
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"
P1_ROOT = ROOT / "results" / "b5_predictive_subspace"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", default=str(ROOT / "results" / "b6_gate_c_dev"))
    p.add_argument("--folds", nargs="*", default=list(FOLDS))
    p.add_argument("--inner-folds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--reuse-existing", action="store_true")
    p.add_argument("--aggregate-only", action="store_true", help="Aggregate four completed strict OOF folds without retraining")
    return p.parse_args()


def strict_deterministic() -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def group_for(name: str) -> int:
    return int(hashlib.sha256(f"{HASH_SEED}|{name}".encode()).hexdigest(), 16) % 3


def meta_split(indices: np.ndarray, file_names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = sorted(indices.tolist(), key=lambda i: int(hashlib.sha256(f"{HASH_SEED}|meta|{file_names[i]}".encode()).hexdigest(), 16))
    n_meta = max(1, int(round(0.2 * len(order))))
    return np.asarray(order[n_meta:], dtype=np.int64), np.asarray(order[:n_meta], dtype=np.int64)


def write_split_cache(src: Path, split: np.ndarray, out: Path) -> None:
    data = np.load(src, allow_pickle=False)
    payload = {key: data[key] for key in data.files}
    payload["split"] = split
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)


def local_target_arrays(data: dict[str, np.ndarray], rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    trajectory = data["soh_trajectory"][rows].astype(np.float32)
    mask = data["trajectory_mask"][rows].astype(bool)
    anchor = data["soh_input"][rows, K - 1].astype(np.float32)
    residual = trajectory - anchor[:, None]
    residual[~mask] = 0.0
    return residual, mask, trajectory, anchor


def local_basis(data: dict[str, np.ndarray], fit_rows: np.ndarray, out: Path) -> tuple[Path, Path, Path]:
    residual, mask, _trajectory, _anchor = local_target_arrays(data, fit_rows)
    fit = fit_masked_basis(residual, mask, max_rank=32, seed=SEED)
    out.mkdir(parents=True, exist_ok=True)
    mean_path = out / "mean_residual.npy"
    basis_path = out / "basis.npy"
    np.save(mean_path, fit["mean_residual"].astype(np.float32))
    np.save(basis_path, fit["basis"][:8].astype(np.float32))
    return mean_path, basis_path, out / "basis_rank32.npy"


def local_p1_arrays(data: dict[str, np.ndarray], fit_rows: np.ndarray, b0_checkpoint: Path, mean_path: Path, basis_path: Path, out: Path, device: str) -> Path:
    embeddings = extract_b0_prefix_embeddings(FEATURE_ROOT / data["_fold"] / "features" / "moirai_features.npz", b0_checkpoint, fit_rows, batch_size=64, device=device)
    residual, mask, _trajectory, _anchor = local_target_arrays(data, fit_rows)
    mean = np.load(mean_path).astype(np.float32)
    basis = np.load(basis_path).astype(np.float32)
    fit1 = fit_predictive_subspace(embeddings, residual, mask, mean, basis, init_name="init1_b4_projection", seed=SEED + 97, device=device)
    fit2 = fit_predictive_subspace(embeddings, residual, mask, mean, basis, init_name="init2_deterministic_random", seed=SEED + 97, device=device)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "p1_arrays.npz"
    np.savez_compressed(path, init1_controls=fit1["controls"], init1_basis=fit1["basis"], init2_controls=fit2["controls"], init2_basis=fit2["basis"])
    return path


def run_fit(kind: str, feature: Path, out: Path, fold: str, p1_root: Path | None, mean_path: Path | None, basis_path: Path | None, epochs: int, init_name: str | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if kind == "b0":
        command = [sys.executable, str(ROOT / "scripts/run_pcsa_minimal_model_r4.py"), "--feature-path", str(feature), "--output-root", str(out), "--seed", str(SEED), "--trajectory-baseline", "last_soh", "--epochs", str(epochs), "--patience", "15", "--batch-size", "512", "--learning-rate", "5e-4", "--selection-metric", "context_100_mape_percent", "--skip-test", "--deterministic-strict", "--amp", "on"]
    else:
        command = [sys.executable, str(ROOT / "scripts/run_b5_dev_p2.py"), "--feature-path", str(feature), "--p1-fold-root", str(p1_root), "--mean-residual-path", str(mean_path), "--b4-basis-path", str(basis_path), "--output-root", str(out), "--fold", fold, "--init", str(init_name), "--seed", str(SEED), "--trajectory-baseline", "last_soh", "--epochs", str(epochs), "--patience", "15", "--batch-size", "512", "--learning-rate", "5e-4", "--dropout", "0.2", "--selection-metric", "context_100_mape_percent", "--amp", "on", "--skip-test", "--deterministic-strict"]
    log = out / "cell.log"
    with log.open("w", encoding="utf8") as handle:
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0 or not (out / "best_model.pt").is_file() or not (out / "summary.json").is_file():
        raise RuntimeError(f"inner {kind} fit failed: {out}, returncode={result.returncode}")
    for transient in ("diagnostics_arrays.npz",):
        path = out / transient
        if path.exists():
            path.unlink()


def completed_fit(out: Path) -> bool:
    required = ("best_model.pt", "summary.json", "run_manifest.json", "training_history.csv")
    if not all((out / name).is_file() for name in required):
        return False
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf8"))
    summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
    return manifest.get("status") == "complete" and summary.get("test_status") == "sealed_not_evaluated"


@torch.no_grad()
def infer_held(data: dict[str, np.ndarray], rows: np.ndarray, b0_path: Path, b5_paths: list[Path], device: torch.device) -> dict[str, np.ndarray]:
    x = torch.from_numpy(data["moirai_cycle_features"][rows]).to(device)
    cmask = torch.from_numpy(data["cycle_attn_mask"][rows].astype(bool)).to(device)
    anchor = torch.from_numpy(data["soh_input"][rows, K - 1].astype(np.float32)).to(device)
    b0 = MinimalAnchoredTrajectoryModel(moirai_dim=x.shape[-1], hidden_dim=128, horizon=HMAX, anchor_count=128, temporal_layers=2, n_heads=4, dropout=0.2).to(device)
    b0.load_state_dict(torch.load(b0_path, map_location=device, weights_only=True)); b0.eval()
    b0_pred = b0(x, cmask, trajectory_baseline=anchor).float().cpu().numpy()
    tokens = b0.moirai_projection(x.float()) + b0.cycle_position[:, : x.shape[1]]
    tokens = tokens.masked_fill(~cmask.unsqueeze(-1), 0.0)
    tokens = b0.temporal_encoder(tokens, src_key_padding_mask=~cmask)
    tokens = tokens.masked_fill(~cmask.unsqueeze(-1), 0.0)
    b0_prefix = (tokens.sum(dim=1) / cmask.sum(dim=1, keepdim=True).clamp_min(1).to(tokens)).float().cpu().numpy()
    predictions, coefficients = [], []
    for path in b5_paths:
        spline = torch.from_numpy(build_cubic_spline_matrix(HMAX, 64))
        b5 = PredictabilityAlignedFunctionalDecoder(moirai_dim=x.shape[-1], spline_matrix=spline, hidden_dim=128, horizon=HMAX, rank=8, temporal_layers=2, n_heads=4, dropout=0.2, mean_residual=torch.zeros(HMAX)).to(device)
        b5.load_state_dict(torch.load(path, map_location=device, weights_only=True)); b5.eval()
        predictions.append(b5(x, cmask, trajectory_baseline=anchor).float().cpu().numpy())
        coefficients.append(b5.predict_coefficients(x, cmask).float().cpu().numpy())
        del b5
    return {"b0_prediction": b0_pred, "b0_prefix": b0_prefix, "b5_prediction": np.mean(predictions, axis=0), "b5_coefficients": np.mean(coefficients, axis=0)}


def run_fold(args: argparse.Namespace, fold: str) -> dict[str, object]:
    feature_path = FEATURE_ROOT / fold / "features" / "moirai_features.npz"
    raw = np.load(feature_path, allow_pickle=False)
    data = {key: raw[key] for key in raw.files}; data["_fold"] = fold
    source = np.flatnonzero(data["split"] == "train")
    groups = np.asarray([group_for(str(data["file_name"][i])) for i in source])
    out_root = Path(args.output_root) / fold
    out_root.mkdir(parents=True, exist_ok=True)
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    oof = {"b0_prediction": np.zeros((len(source), HMAX), np.float32), "b5_prediction": np.zeros((len(source), HMAX), np.float32), "b0_prefix": np.zeros((len(source), 128), np.float32), "b5_coefficients": np.zeros((len(source), 8), np.float32)}
    evidence = []
    for inner in args.inner_folds:
        held = source[groups == inner]
        remaining = source[groups != inner]
        fit_rows, meta_rows = meta_split(remaining, data["file_name"])
        split = data["split"].copy()
        split[:] = "test"
        split[fit_rows] = "train"
        split[meta_rows] = "val"
        temp = out_root / f"inner{inner}" / "inner_feature.npz"
        write_split_cache(feature_path, split, temp)
        inner_root = out_root / f"inner{inner}"
        basis_root = inner_root / "basis_fit_only"
        mean_path, basis_path, _ = local_basis(data, fit_rows, basis_root)
        b0_root = inner_root / "B0"
        if not args.reuse_existing or not completed_fit(b0_root):
            run_fit("b0", temp, b0_root, fold, None, None, None, args.epochs)
        p1_root = inner_root / "P1_local"
        local_p1_arrays(data, fit_rows, b0_root / "best_model.pt", mean_path, basis_path, p1_root, device_name)
        b51 = inner_root / "B5_init1_b4_projection"
        b52 = inner_root / "B5_init2_deterministic_random"
        for name, root in (("init1_b4_projection", b51), ("init2_deterministic_random", b52)):
            if not args.reuse_existing or not completed_fit(root):
                run_fit("b5", temp, root, fold, p1_root, mean_path, basis_path, args.epochs, name)
        inferred = infer_held(data, held, b0_root / "best_model.pt", [b51 / "best_model.pt", b52 / "best_model.pt"], device)
        positions = np.flatnonzero(groups == inner)
        for key in oof:
            oof[key][positions] = inferred[key]
        evidence.append({"inner_fold": int(inner), "heldout_count": int(len(held)), "fit_count": int(len(fit_rows)), "meta_count": int(len(meta_rows)), "basis_fit_rows": int(len(fit_rows)), "checkpoint_selection_rows": int(len(meta_rows)), "heldout_used_for_fit": False, "heldout_used_for_selection": False, "heldout_used_for_inference_only": True})
        if device.type == "cuda":
            torch.cuda.empty_cache()
    target = data["soh_trajectory"][source].astype(np.float32)
    mask = data["trajectory_mask"][source].astype(bool)
    mask[:, :K] = False
    alpha_mse = convex_alpha_mse(oof["b0_prediction"], oof["b5_prediction"], target, mask)
    global_alpha, global_info = global_scalar_from_oof(oof["b0_prediction"], oof["b5_prediction"], target, mask)
    validation = np.load(ROOT / f"results/b6_complementarity/{fold}/p1_predictions.npz", allow_pickle=False)
    validation_mask = validation["target_mask"].astype(bool)
    mix = (1.0 - global_alpha) * validation["b0_prediction"] + global_alpha * validation["b5_prediction"]
    global_error = battery_equal_mape(mix, validation["target"], validation_mask)
    oracle_alpha, _ = convex_alpha_mape(validation["b0_prediction"], validation["b5_prediction"], validation["target"], validation_mask)
    oracle = (1.0 - oracle_alpha[:, None]) * validation["b0_prediction"] + oracle_alpha[:, None] * validation["b5_prediction"]
    oracle_error = battery_equal_mape(oracle, validation["target"], validation_mask)
    np.savez_compressed(out_root / "source_train_oof.npz", source_rows=source, b0_prediction=oof["b0_prediction"], b5_prediction=oof["b5_prediction"], b0_prefix=oof["b0_prefix"], b5_coefficients=oof["b5_coefficients"], alpha_mse=alpha_mse, target=target, mask=mask)
    summary = {"fold": fold, "source_train_count": int(len(source)), "inner_evidence": evidence, "global_alpha": global_alpha, "global_info": global_info, "validation_global_mix_battery_equal_mape_percent": global_error, "validation_oracle_convex_mape_battery_equal_mape_percent": oracle_error, "adaptive_oracle_gain_over_global_mix_pp": global_error - oracle_error, "strict_oof": True, "outer_test": "sealed_not_evaluated"}
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    return summary


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.epochs = 1
    strict_deterministic()
    if args.aggregate_only:
        if args.smoke or set(args.folds) != set(FOLDS):
            raise ValueError("Aggregation requires all four formal folds")
        summaries = []
        for fold in FOLDS:
            out = Path(args.output_root) / fold
            summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
            if not summary.get("strict_oof") or len(summary.get("inner_evidence", [])) != 3:
                raise ValueError(f"Incomplete strict OOF: {fold}")
            for inner in range(3):
                for name in ("B0", "B5_init1_b4_projection", "B5_init2_deterministic_random"):
                    if not completed_fit(out / f"inner{inner}" / name):
                        raise ValueError(f"Incomplete fit: {fold}/{inner}/{name}")
            if not (out / "source_train_oof.npz").is_file():
                raise ValueError(f"Missing OOF arrays: {fold}")
            summaries.append(summary)
    else:
        summaries = [run_fold(args, fold) for fold in args.folds]
    if len(summaries) == len(FOLDS) and set(args.folds) == set(FOLDS) and set(args.inner_folds) == {0, 1, 2} and not args.smoke:
        macro_global = float(np.mean([s["validation_global_mix_battery_equal_mape_percent"] for s in summaries]))
        macro_oracle = float(np.mean([s["validation_oracle_convex_mape_battery_equal_mape_percent"] for s in summaries]))
        gain = macro_global - macro_oracle
        p1_path = ROOT / "results/b6_complementarity/P1_SUMMARY.json"
        p1 = json.loads(p1_path.read_text(encoding="utf8"))
        p1["global_mix"] = {"status": "PASS_STRICT_SOURCE_TRAIN_OOF", "folds": summaries, "macro_global_mix_battery_equal_mape_percent": macro_global, "macro_oracle_convex_mape_battery_equal_mape_percent": macro_oracle, "adaptive_oracle_gain_over_global_mix_pp": gain}
        p1["gates"]["C_adaptive_oracle_vs_global"] = bool(gain >= 0.08)
        p1["gates"]["status"] = "PASS" if all(bool(v) for k, v in p1["gates"].items() if k != "status") else "UNSUPPORTED"
        p1["status"] = p1["gates"]["status"]
        p1["stop_rule"] = "P1 Gate C evaluated from strict source-train OOF" if p1["status"] == "PASS" else "P1 stop: adaptive oracle does not exceed global scalar by 0.08 pp"
        p1_path.write_text(json.dumps(p1, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"protocol": "B6_DSAD_V1_P1_GATE_C", "summaries": summaries, "smoke": args.smoke}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
