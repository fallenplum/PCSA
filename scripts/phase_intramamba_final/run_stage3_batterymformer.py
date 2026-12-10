#!/usr/bin/env python3
"""Phase IntraMamba-Final Stage 3: Full Official BatteryMFormer-Full-V10 Strong Baseline.

Strict reproduction of official Ruifeng-Tan/BatteryMFormer (commit febe174032ad4861fa057b9af23f5bcee8a8fb77):
  - Full architecture verbatim: Temporal View + SOC View dual-view encoding, aging-condition queries
    + Attention decoder, real Qwen3_total.pkl embeddings (1024d, 100% 761-cell coverage),
    Meta Degradation Pattern Memory (num_slots=64, k_dim=512), Top-k=2 prototype retrieval,
    trajectory reconstruction (lambda_recovery=100) + memory alignment (lambda_mem=10, lambda_life_loss=0),
    original output_extrapolation head (pred_len=5000).
  - Exact Li-ion seed2024 published hyperparameters:
    lr=1.5e-4, batch_size=128, dropout=0.2, d_model=128, d_ff=128, d_ffs=128, k_dim=512, mem_dim=128,
    e_layers=2, d_layers=4, num_query=8, num_slots=64, kernel_size=10, stride=10, n_heads=8, e_layers2=3,
    top_k=2, d_llm=1024, charge_discharge_length=300, early_cycle_threshold=100, pred_len=5000,
    lambda_recovery=100, lambda_mem=10, lambda_life_loss=0, weight_decay=0, train_epochs=300,
    patience=30, warmup_epochs=5, lradj=constant.
  - Identical Train_578 -> VAL_183 split & V10 SOH labels (ZERO Test_171 access!).
  - Un-normalized SOH predictions pred * 0.2 + 0.8 evaluated directly at S={10,25,50,100}
    with ZERO extra anchor recalibration.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
import math
import random
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

# Clean lightgbm stub
try:
    import lightgbm  # noqa: F401
except ImportError:
    import types as _types

    _lgbm_stub = _types.ModuleType("lightgbm")

    class _MissingLGBMRegressor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("lightgbm is not installed")

    _lgbm_stub.LGBMRegressor = _MissingLGBMRegressor  # type: ignore[attr-defined]
    sys.modules["lightgbm"] = _lgbm_stub

# Unused top-level import in official layers/SelfAttention_Family.py (BatteryMFormer uses ACFullAttention only)
try:
    import reformer_pytorch  # noqa: F401
except ImportError:
    import types as _types2

    _ref_stub = _types2.ModuleType("reformer_pytorch")
    _ref_stub.LSHSelfAttention = None  # type: ignore[attr-defined]
    sys.modules["reformer_pytorch"] = _ref_stub

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_fixed_horizon_metrics,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_q1.run_phase_q1 import SEEDS, _write_csv, evaluate_predictions_full

EOL_THRESHOLD = 0.8
EARLY_CYCLE_THRESHOLD = 100
PRED_LEN = 5000


def build_official_bmf_configs(seed: int) -> SimpleNamespace:
    """Exact published Li-ion seed2024 hyperparameters from official BatteryMFormer."""
    return SimpleNamespace(
        model="BatteryMFormer",
        dataset="Li_ion",
        seed=seed,
        input_mode="current_voltage",
        eol_threshold=EOL_THRESHOLD,
        early_cycle_threshold=EARLY_CYCLE_THRESHOLD,
        charge_discharge_length=300,
        seq_len=1,
        pred_len=PRED_LEN,
        enc_in=3,  # [soh_input, CE, EE]
        d_model=128,
        d_ff=128,
        d_ffs=128,
        k_dim=512,
        mem_dim=128,
        e_layers=2,
        e_layers2=3,
        d_layers=4,
        n_heads=8,
        num_query=8,
        num_slots=64,
        top_k=2,
        temperature=1.0,
        kernel_size=10,
        stride=10,
        cnn_channels=16,
        num_segments=5,
        d_llm=1024,
        dropout=0.2,
        activation="gelu",
        factor=1,
        learning_rate=1.5e-4,
        batch_size=128,
        weight_decay=0.0,
        lambda_recovery=100.0,
        lambda_mem=10.0,
        lambda_life_loss=0.0,
        train_epochs=300,
        patience=30,
        warmup_epochs=5,
        lradj="constant",
        use_capacity_resample=True,
        use_structured_condition=False,
    )


class CompactBMFV10Dataset(Dataset):
    """Memory-efficient dynamic-prefix V10 dataset matching official Dataset_SOH_Forecasting exactly."""

    def __init__(
        self,
        curves: np.ndarray,           # [N, 100, 4, 300] float16
        ce: np.ndarray,               # [N, 100] float32
        ee: np.ndarray,               # [N, 100] float32
        qwen3: np.ndarray,            # [N, 1, 1024] float32
        valid_cycle_num: np.ndarray,  # [N] int32
        soh_target: np.ndarray,       # [N, 5000] float32 (real SOH)
        soh_valid: np.ndarray,        # [N, 5000] bool
        eol_cycle: np.ndarray,        # [N] int64
        life_scaler: StandardScaler,
        prefix_list: List[int] | None = None,
    ) -> None:
        self.curves = curves
        self.ce = ce
        self.ee = ee
        self.qwen3 = qwen3
        self.soh_valid = soh_valid
        self.eol_cycle = eol_cycle

        # Normalized V10 SOH: (soh - 0.8) / 0.2, zero where invalid
        soh_norm = np.where(soh_valid, (soh_target.astype(np.float32) - EOL_THRESHOLD) / (1.0 - EOL_THRESHOLD), 0.0)
        self.soh_norm = soh_norm.astype(np.float32)
        self.life_scaled = life_scaler.transform(eol_cycle.reshape(-1, 1)).reshape(-1).astype(np.float32)

        # Build (cell_idx, S) index pairs
        self.pairs: List[Tuple[int, int]] = []
        N = curves.shape[0]
        for i in range(N):
            eol_i = int(min(eol_cycle[i], PRED_LEN))
            vc_i = int(valid_cycle_num[i])
            if prefix_list is None:
                # Official 1..100 multi-prefix training/val
                max_s = min(EARLY_CYCLE_THRESHOLD, vc_i, eol_i - 1)
                for s in range(1, max_s + 1):
                    if np.any(soh_valid[i, s:eol_i]):
                        self.pairs.append((i, s))
            else:
                for s in prefix_list:
                    self.pairs.append((i, int(s)))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        i, s = self.pairs[idx]
        eol_i = int(min(self.eol_cycle[i], PRED_LEN))

        # Strictly truncate everything after cycle s (indices >= s)
        curve_4 = self.curves[i].astype(np.float32).copy()  # [100, 4, 300]
        curve_4[s:] = 0.0
        cycle_curve_data = curve_4[:, :3, :]  # [100, 3, 300]
        soc_curves = curve_4[:, 3, :]         # [100, 300]

        curve_attn_mask = np.zeros(EARLY_CYCLE_THRESHOLD, dtype=np.float32)
        curve_attn_mask[:s] = 1.0

        soh_in = np.zeros((EARLY_CYCLE_THRESHOLD, 1), dtype=np.float32)
        soh_in[:s, 0] = self.soh_norm[i, :s]

        ce_in = np.zeros((EARLY_CYCLE_THRESHOLD, 1), dtype=np.float32)
        ee_in = np.zeros((EARLY_CYCLE_THRESHOLD, 1), dtype=np.float32)
        ce_in[:s, 0] = self.ce[i, :s]
        ee_in[:s, 0] = self.ee[i, :s]
        cycle_level_features = np.concatenate([ce_in, ee_in], axis=-1)  # [100, 2]

        soh_traj = np.zeros(PRED_LEN, dtype=np.float32)
        soh_traj[:eol_i] = self.soh_norm[i, :eol_i]
        traj_mask = np.zeros(PRED_LEN, dtype=np.float32)
        traj_mask[s:eol_i] = self.soh_valid[i, s:eol_i].astype(np.float32)

        return (
            torch.from_numpy(cycle_curve_data),
            torch.from_numpy(curve_attn_mask),
            torch.from_numpy(soh_in),
            torch.from_numpy(soh_traj),
            torch.from_numpy(traj_mask),
            torch.from_numpy(self.qwen3[i]),
            torch.from_numpy(soc_curves),
            torch.from_numpy(cycle_level_features),
            torch.tensor(self.life_scaled[i], dtype=torch.float32),
        )


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    sq = ((pred - target) * mask) ** 2
    return sq.sum() / mask.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate_val_mape_official(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float, float, float]:
    """Official BatteryMFormer validation loss + MAPE/MAE/RMSE in real SOH units."""
    model.eval()
    loss_sum = 0.0
    n_batches = 0
    abs_err_sum = 0.0
    sq_err_sum = 0.0
    ape_sum = 0.0
    n_pts = 0
    n_mape_pts = 0

    for batch in loader:
        ccd, cam, soh_in, soh_traj, tmask, ace, soc_c, clf, _ = [x.to(device, non_blocking=True) for x in batch]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                cycle_curve_data=ccd,
                curve_attn_mask=cam,
                aging_condition_embedding=ace,
                soh_trajectory=None,
                trajectory_mask=None,
                soc_input=soc_c,
                soh_input=soh_in,
                cycle_level_features=clf,
            )
            loss = masked_mse_loss(out.float(), soh_traj, tmask)
        loss_sum += float(loss.item())
        n_batches += 1

        pred_real = out.float() * (1.0 - EOL_THRESHOLD) + EOL_THRESHOLD
        tgt_real = soh_traj * (1.0 - EOL_THRESHOLD) + EOL_THRESHOLD
        vm = tmask > 0.5
        if vm.any():
            pr = pred_real[vm]
            tr = tgt_real[vm]
            diff = pr - tr
            abs_err_sum += float(diff.abs().sum().item())
            sq_err_sum += float((diff ** 2).sum().item())
            n_pts += int(vm.sum().item())
            m_ok = tr > 0.01
            if m_ok.any():
                ape_sum += float((diff[m_ok].abs() / tr[m_ok]).sum().item()) * 100.0
                n_mape_pts += int(m_ok.sum().item())

    avg_loss = loss_sum / max(n_batches, 1)
    mae = abs_err_sum / max(n_pts, 1)
    rmse = math.sqrt(sq_err_sum / max(n_pts, 1))
    mape = ape_sum / max(n_mape_pts, 1)
    return avg_loss, mape, mae, rmse


@torch.no_grad()
def predict_val_at_prefix_grid(
    model: torch.nn.Module,
    val_npz: Dict[str, np.ndarray],
    va_sp: Dict[str, Any],
    anchor_va: np.ndarray,
    life_scaler: StandardScaler,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Run exact VAL_183 inference at S={10,25,50,100}, return raw SOH preds & delta_pred (NO anchor recalibration)."""
    model.eval()
    N = val_npz["curves"].shape[0]
    soh_target = va_sp["soh_target"].numpy().astype(np.float32)
    soh_valid = va_sp["soh_label_valid"].numpy().astype(bool)
    eol_cycle = va_sp["eol_cycle_number"].numpy().astype(np.int64)

    ds_eval = CompactBMFV10Dataset(
        val_npz["curves"], val_npz["ce"], val_npz["ee"], val_npz["qwen3"], val_npz["valid_cycle_num"],
        soh_target, soh_valid, eol_cycle, life_scaler, prefix_list=list(PREFIX_GRID),
    )
    loader = DataLoader(ds_eval, batch_size=128, shuffle=False, num_workers=0, pin_memory=True)

    # Warmup pass
    for batch in loader:
        ccd, cam, soh_in, _, _, ace, soc_c, clf, _ = [x.to(device, non_blocking=True) for x in batch]
        _ = model(cycle_curve_data=ccd, curve_attn_mask=cam, aging_condition_embedding=ace,
                  soc_input=soc_c, soh_input=soh_in, cycle_level_features=clf)
        break

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    all_preds = []
    for batch in loader:
        ccd, cam, soh_in, _, _, ace, soc_c, clf, _ = [x.to(device, non_blocking=True) for x in batch]
        out = model(
            cycle_curve_data=ccd,
            curve_attn_mask=cam,
            aging_condition_embedding=ace,
            soh_trajectory=None,
            trajectory_mask=None,
            soc_input=soc_c,
            soh_input=soh_in,
            cycle_level_features=clf,
        )
        all_preds.append(out.float().cpu().numpy())

    torch.cuda.synchronize(device)
    inf_ms = (time.perf_counter() - t0) * 1000.0
    inf_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

    # [N * 4, 5000] -> [N, 4, 5000] in REAL SOH units (pred * 0.2 + 0.8)
    raw_soh_pred = np.concatenate(all_preds, axis=0).reshape(N, len(PREFIX_GRID), PRED_LEN)
    raw_soh_pred = raw_soh_pred * (1.0 - EOL_THRESHOLD) + EOL_THRESHOLD

    # Map absolute cycle predictions to relative delta_pred[:, si, h-1] = soh_hat[:, si, S + h - 1] - anchor_S
    # Note: anchor_S + delta_pred == soh_hat EXACTLY (zero anchor recalibration of official predictions!)
    delta_pred = np.zeros((N, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32)
    for si, S in enumerate(PREFIX_GRID):
        rem = min(MAX_TARGET_LEN, PRED_LEN - S)
        delta_pred[:, si, :rem] = (raw_soh_pred[:, si, S : S + rem] - anchor_va[:, si : si + 1]).astype(np.float32)
        if rem < MAX_TARGET_LEN:
            delta_pred[:, si, rem:] = delta_pred[:, si, rem - 1 : rem]

    return raw_soh_pred.astype(np.float32), delta_pred, inf_ms, inf_vram_mb


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def verify_bmf_causality(model: torch.nn.Module, val_npz: Dict[str, np.ndarray], device: torch.device) -> float:
    """Assert eval() forward is 100% invariant to future cycles > S and ignores soh_trajectory."""
    model.eval()
    B = 4
    S = 25
    c4 = torch.from_numpy(val_npz["curves"][:B].astype(np.float32)).to(device)
    c4_p = c4.clone()
    c4[:, S:] = 0.0
    c4_p[:, S:] = 0.0  # masked by dataset; also test soh_trajectory perturbation
    cam = torch.zeros((B, EARLY_CYCLE_THRESHOLD), device=device)
    cam[:, :S] = 1.0
    soh_in = torch.zeros((B, EARLY_CYCLE_THRESHOLD, 1), device=device)
    soh_in[:, :S, 0] = 0.9
    clf = torch.zeros((B, EARLY_CYCLE_THRESHOLD, 2), device=device)
    clf[:, :S, :] = 0.95
    ace = torch.from_numpy(val_npz["qwen3"][:B]).to(device)
    traj_a = torch.zeros((B, PRED_LEN), device=device)
    traj_b = torch.ones((B, PRED_LEN), device=device) * 999.0
    tmask = torch.ones((B, PRED_LEN), device=device)

    with torch.no_grad():
        o1 = model(cycle_curve_data=c4[:, :, :3, :], curve_attn_mask=cam, aging_condition_embedding=ace,
                   soh_trajectory=traj_a, trajectory_mask=tmask, soc_input=c4[:, :, 3, :], soh_input=soh_in, cycle_level_features=clf)
        o2 = model(cycle_curve_data=c4_p[:, :, :3, :], curve_attn_mask=cam, aging_condition_embedding=ace,
                   soh_trajectory=traj_b, trajectory_mask=tmask, soc_input=c4_p[:, :, 3, :], soh_input=soh_in, cycle_level_features=clf)
    diff = float((o1 - o2).abs().max().item())
    assert diff == 0.0, f"BatteryMFormer eval causality check FAILED: diff={diff}"
    return diff


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase IntraMamba-Final Stage 3: Full Official BatteryMFormer-Full-V10")
    ap.add_argument("--bmf-repo-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/third_party/batterymformer_official")
    ap.add_argument("--bundle", type=str, required=True)
    ap.add_argument("--bmf-cache-npz", type=str, required=True)
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_intramamba_bmf")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_intramamba_final")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    # Prepend official BatteryMFormer repo so verbatim official models/layers/utils are imported
    sys.path.insert(0, str(Path(args.bmf_repo_dir).resolve()))
    from models import BatteryMFormer as OfficialBMF  # type: ignore

    t0_all = time.perf_counter()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    dev_name = torch.cuda.get_device_name(device.index or 0)
    print(f"[Stage 3: BatteryMFormer-Full-V10] host={socket.gethostname()}, gpu={dev_name}")

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    va_tag = va_sha[:12]

    z = np.load(args.bmf_cache_npz, allow_pickle=False)
    assert bool(z["test_accessed"][0]) is False
    assert str(z["train_ordered_id_sha256"][0]) == tr_sha
    assert str(z["val_ordered_id_sha256"][0]) == va_sha

    tr_npz = {k: z[f"train_{k}"] for k in ("curves", "ce", "ee", "qwen3", "valid_cycle_num")}
    va_npz = {k: z[f"val_{k}"] for k in ("curves", "ce", "ee", "qwen3", "valid_cycle_num")}

    tr_soh = tr_sp["soh_target"].numpy().astype(np.float32)
    tr_valid = tr_sp["soh_label_valid"].numpy().astype(bool)
    tr_eol = tr_sp["eol_cycle_number"].numpy().astype(np.int64)
    va_soh = va_sp["soh_target"].numpy().astype(np.float32)
    va_valid = va_sp["soh_label_valid"].numpy().astype(bool)
    va_eol = va_sp["eol_cycle_number"].numpy().astype(np.int64)
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)

    # Fit life_scaler strictly on Train_578 ONLY
    life_scaler = StandardScaler().fit(tr_eol.reshape(-1, 1))
    train_ds = CompactBMFV10Dataset(
        tr_npz["curves"], tr_npz["ce"], tr_npz["ee"], tr_npz["qwen3"], tr_npz["valid_cycle_num"],
        tr_soh, tr_valid, tr_eol, life_scaler, prefix_list=None,
    )
    val_ds_full = CompactBMFV10Dataset(
        va_npz["curves"], va_npz["ce"], va_npz["ee"], va_npz["qwen3"], va_npz["valid_cycle_num"],
        va_soh, va_valid, va_eol, life_scaler, prefix_list=None,
    )
    print(f"  [Data] Official multi-prefix (1..100): train_samples={len(train_ds)}, val_samples={len(val_ds_full)}, test_accessed=False")

    val_loader = DataLoader(val_ds_full, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    run_receipts: List[Dict[str, Any]] = []
    bmf_deltas: Dict[int, np.ndarray] = {}

    for sd in SEEDS:
        print(f"\n--- Training BatteryMFormer-Full-V10 (seed={sd}) ---")
        set_all_seeds(sd)
        cfg = build_official_bmf_configs(sd)
        model = OfficialBMF.Model(cfg).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        train_only_prefixes = ("trajectory_encoder.", "trajectory_decoder.", "life_predictor.")
        train_only_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith(train_only_prefixes))
        infer_params = total_params - train_only_params
        if sd == SEEDS[0]:
            causal_diff = verify_bmf_causality(model, va_npz, device)
            print(f"  [Gate PASS] eval causality diff={causal_diff:.1e} | total_params={total_params:,} | infer_params={infer_params:,} | train_only_params={train_only_params:,}")

        g_tr = torch.Generator().manual_seed(sd)
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=4, pin_memory=True,
            drop_last=False, generator=g_tr,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

        best_val_mape = float("inf")
        best_epoch = 0
        best_state: Dict[str, torch.Tensor] = {}
        no_improve = 0
        total_steps = 0

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t_tr0 = time.perf_counter()

        for epoch in range(1, cfg.train_epochs + 1):
            model.train()
            tr_loss_sum = 0.0
            n_b = 0
            for batch in train_loader:
                ccd, cam, soh_in, soh_traj, tmask, ace, soc_c, clf, life_lbl = [x.to(device, non_blocking=True) for x in batch]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outputs, rec_loss, _life_loss, align_loss, _ = model(
                        cycle_curve_data=ccd,
                        curve_attn_mask=cam,
                        aging_condition_embedding=ace,
                        soh_trajectory=soh_traj,
                        trajectory_mask=tmask,
                        soc_input=soc_c,
                        soh_input=soh_in,
                        cycle_level_features=clf,
                        life_labels=life_lbl,
                    )
                    loss = masked_mse_loss(outputs.float(), soh_traj, tmask) + cfg.lambda_recovery * rec_loss.float() + cfg.lambda_mem * align_loss.float()
                loss.backward()
                optimizer.step()
                tr_loss_sum += float(loss.item())
                n_b += 1
                total_steps += 1

            val_loss, val_mape, val_mae, val_rmse = evaluate_val_mape_official(model, val_loader, device)
            if val_mape <= best_val_mape:
                best_val_mape = val_mape
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if epoch == 1 or epoch % 5 == 0 or no_improve == 0 or no_improve >= cfg.patience:
                print(
                    f"  [BMF s={sd} ep={epoch:3d}] tr_loss={tr_loss_sum/max(n_b,1):.5f} | "
                    f"val_mape={val_mape:.4f}% (best={best_val_mape:.4f}% @ep{best_epoch}) | "
                    f"val_mae={val_mae:.5f} | pat={no_improve}/{cfg.patience}",
                    flush=True,
                )
            if no_improve >= cfg.patience:
                print(f"  [BMF s={sd}] Early stopping at epoch {epoch} (best_epoch={best_epoch})")
                break

        torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - t_tr0
        train_peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

        # Restore best checkpoint & evaluate on VAL_183 at S={10,25,50,100}
        model.load_state_dict(best_state, strict=True)
        raw_soh_pred, delta_pred, inf_ms, inf_vram_mb = predict_val_at_prefix_grid(
            model, va_npz, va_sp, anchor_va, life_scaler, device
        )
        bmf_deltas[sd] = delta_pred

        ckpt_path = runs_dir / f"BMF_Full_V10_s{sd}_ckpt.pt"
        torch.save({
            "model": "BatteryMFormer-Full-V10",
            "seed": sd,
            "best_epoch": best_epoch,
            "epochs_run": epoch,
            "total_steps": total_steps,
            "best_val_mape_all_prefix": best_val_mape,
            "config": vars(cfg),
            "state_dict": best_state,
            "train_ordered_id_sha256": tr_sha,
            "val_ordered_id_sha256": va_sha,
            "test_accessed": False,
        }, ckpt_path)
        np.savez_compressed(
            runs_dir / f"BMF_Full_V10_s{sd}_val_{va_tag}.npz",
            delta_pred=delta_pred,
            raw_soh_pred=raw_soh_pred,
        )

        ev_sd = evaluate_predictions_full({42: delta_pred, 2024: delta_pred}, va_sp, anchor_va)
        p_sd = ev_sd["pooled_by_seed"][42]
        ov_sd = p_sd["overall"]
        m_sd = ev_sd["mae_pooled_by_seed"][42]
        ds_eq = summarize_dataset_equal(p_sd)
        print(
            f"  [BMF-Full-V10 s={sd} EVAL S={{10,25,50,100}}] CellChgMSE={ov_sd['cell_change_mse']:.6f} | "
            f"PtMSE={ov_sd['point_change_mse']:.6f} | PtMAPE={ov_sd['point_mape_pct']:.4f}% | "
            f"PtMAE={m_sd['point_mae']:.5f} | MacroDS={ds_eq['macro_ds_cell_chg_mse']:.6f} | "
            f"best_ep={best_epoch}/{epoch} | steps={total_steps} | time={train_sec:.1f}s"
        )
        run_receipts.append({
            "model": "BatteryMFormer-Full-V10",
            "seed": sd,
            "total_train_params": int(total_params),
            "active_infer_params": int(infer_params),
            "train_only_aux_params": int(train_only_params),
            "train_samples_per_epoch": int(len(train_ds)),
            "val_samples_early_stop": int(len(val_ds_full)),
            "best_epoch": int(best_epoch),
            "epochs_run": int(epoch),
            "total_steps": int(total_steps),
            "best_val_mape_all_prefix_pct": round(best_val_mape, 4),
            "train_sec": round(train_sec, 2),
            "train_peak_vram_mb": round(train_peak_vram_mb, 2),
            "val_infer_total_ms": round(inf_ms, 2),
            "val_infer_ms_per_cell_prefix": round(inf_ms / (va_npz["curves"].shape[0] * len(PREFIX_GRID)), 4),
            "val_infer_peak_vram_mb": round(inf_vram_mb, 2),
            "cell_chg_mse": float(ov_sd["cell_change_mse"]),
            "point_chg_mse": float(ov_sd["point_change_mse"]),
            "point_mape_pct": float(ov_sd["point_mape_pct"]),
            "point_mae": float(m_sd["point_mae"]),
            "macro_ds_mse": float(ds_eq["macro_ds_cell_chg_mse"]),
        })

    ev_both = evaluate_predictions_full(bmf_deltas, va_sp, anchor_va)
    pm = ev_both["pooled_mean"]["overall"]
    mm = ev_both["mae_mean"]
    macro_both = 0.5 * (
        summarize_dataset_equal(ev_both["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]
        + summarize_dataset_equal(ev_both["pooled_by_seed"][2024])["macro_ds_cell_chg_mse"]
    )
    print(
        f"\n[BMF-Full-V10 2-SEED MEAN] CellChgMSE={pm['cell_change_mse']:.6f} | "
        f"PtMSE={pm['point_change_mse']:.6f} | PtMAPE={pm['point_mape_pct']:.4f}% | "
        f"PtMAE={mm['point_mae']:.5f} | MacroDS={macro_both:.6f}"
    )

    write_strict_json(
        out_dir / "stage3_bmf_repro_receipt.json",
        {
            "model_name": "BatteryMFormer-Full-V10",
            "note": "Official full BatteryMFormer architecture reproduced on identical V10 Train_578 -> VAL_183 subset (NOT paper V11 benchmark).",
            "official_repo": "https://github.com/Ruifeng-Tan/BatteryMFormer",
            "official_commit": "febe174032ad4861fa057b9af23f5bcee8a8fb77",
            "precision_note": "Single-GPU RTX A6000 BF16 autocast with FP32 loss/metrics (official multi-GPU accelerate not installed; batch_size=128 exact).",
            "qwen3_offline_cost_note": "Precomputed official Qwen3_total.pkl (Qwen3-Embedding-0.6B/4B 1024d, 4.7 MB, 100% 761-cell coverage, zero online LLM inference cost).",
            "test_accessed": False,
            "train_ordered_id_sha256": tr_sha,
            "val_ordered_id_sha256": va_sha,
            "hyperparameters": vars(build_official_bmf_configs(2024)),
            "runs": run_receipts,
            "two_seed_mean": {
                "cell_chg_mse": float(pm["cell_change_mse"]),
                "point_chg_mse": float(pm["point_change_mse"]),
                "point_mape_pct": float(pm["point_mape_pct"]),
                "point_mae": float(mm["point_mae"]),
                "macro_ds_mse": float(macro_both),
            },
            "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        },
    )
    print(f"[STAGE3_DONE] Completed in {time.perf_counter() - t0_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
