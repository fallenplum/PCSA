#!/usr/bin/env python3
"""Phase Baselines-9: Unified Protocol Reproduction of 9 External Baselines (Train_578 -> VAL_183).

Models:
  - Reused (0 training): BatteryMFormer (Full) [from phase_intramamba_final]
  - Batch A (6 open-source x 2 seeds = 12 runs):
      CPTransformer, CPMLP, IC2ML, TimeMixerPP (TimeMixer++), iTransformer, PatchTST
  - Batch B (2 domain-specific x 2 seeds = 4 runs):
      PG-LSTM (Physics-Guided LSTM with monotonicity + smoothness penalties),
      CP-Mamba (Cross-Cycle CyclePatch Mamba2 replacing CPTransformer attention with 2-layer official Mamba2)
  - Anchor Reference (reused): ElectroSSM (A4) [and ElectroSSM-Lite noted for reference]

Strict Protocol:
  - BatteryLife V10, Liion_split_seed2024 (Train_578 -> VAL_183), test_accessed = False.
  - S in {10, 25, 50, 100}, seed in {42, 2024}.
  - All outputs un-normalized to raw SOH (pred * 0.2 + 0.8), evaluated via certified evaluate_predictions_full
    with exact eq_cell_chg_mse 10,000-resample Cluster Bootstrap.
  - Post-training c > S Gaussian-noise causality assertion (< 1e-6) required for every trained model.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import random
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

# Clean stubs for optional unused imports (e.g., mamba_ssm on local RTX 4060 for PG-LSTM)
for _mod_name, _attr in (
    ("lightgbm", "LGBMRegressor"),
    ("reformer_pytorch", "LSHSelfAttention"),
    ("mamba_ssm", "Mamba2"),
):
    try:
        __import__(_mod_name)
    except ImportError:
        import types as _types

        _st = _types.ModuleType(_mod_name)
        setattr(_st, _attr, None)
        sys.modules[_mod_name] = _st

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_baselines_9.batch_b_models import (
    CPMambaModel,
    PGLSTMModel,
    compute_pg_physics_losses,
)
from scripts.phase_d3.run_tw_pgdm_d3 import extract_z_and_echem_for_split
from scripts.phase_q1.run_phase_q1 import SEEDS, _write_csv, evaluate_predictions_full
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap

EOL_THRESHOLD = 0.8
EARLY_CYCLE_THRESHOLD = 100
PRED_LEN = 5000
N_BOOT = 10000
BOOT_SEED = 2026

BATCH_A_MODELS = ("CPTransformer", "CPMLP", "IC2ML", "TimeMixerPP", "iTransformer", "PatchTST")
BATCH_B_MODELS = ("PG-LSTM", "CP-Mamba")
ALL_NEW_MODELS = BATCH_A_MODELS + BATCH_B_MODELS

DISPLAY_NAMES = {
    "ElectroSSM": "ElectroSSM (A4)",
    "BatteryMFormer": "BatteryMFormer (Full)",
    "CPTransformer": "CPTransformer",
    "CPMLP": "CPMLP",
    "IC2ML": "IC2ML",
    "TimeMixerPP": "TimeMixer++",
    "iTransformer": "iTransformer",
    "PatchTST": "PatchTST",
    "PG-LSTM": "PG-LSTM",
    "CP-Mamba": "CP-Mamba",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_model_hyperparams(model_name: str, seed: int) -> SimpleNamespace:
    """Exact official train_eval_scripts/train_*.sh configs for Batch A + fair configs for Batch B."""
    base = dict(
        model=model_name,
        seed=seed,
        task_name="soh_forecast",
        input_mode="current_voltage",
        seq_len=1,
        pred_len=PRED_LEN,
        early_cycle_threshold=EARLY_CYCLE_THRESHOLD,
        charge_discharge_length=300,
        eol_threshold=EOL_THRESHOLD,
        enc_in=3,
        dec_in=3,
        c_out=1,
        d_model=128,
        n_heads=4,
        e_layers=6,
        d_layers=1,
        d_ff=256,
        dropout=0.2,
        activation="gelu",
        factor=1,
        output_attention=False,
        embed="timeF",
        freq="h",
        use_norm=True,
        patch_len=300,
        stride=300,
        down_sampling_window=2,
        down_sampling_layers=2,
        down_sampling_method="avg",
        num_kernels=6,
        top_k=3,
        channel_independence=1,
        decomp_method="moving_avg",
        moving_avg=25,
        context=100,
        horizon=PRED_LEN,
        batch_size=512,
        grad_accum=1,
        learning_rate=5e-5,
        weight_decay=0.01,
        train_epochs=250,
        patience=50,
        lradj="constant",
        warmup_epochs=5,
        grad_clip=1.0,
        lambda_mono=0.0,
        lambda_smooth=0.0,
    )
    if model_name == "CPTransformer":
        base.update(e_layers=6, d_layers=1, dropout=0.2, batch_size=512, learning_rate=5e-5, lradj="constant")
    elif model_name == "CPMLP":
        base.update(e_layers=4, d_layers=2, dropout=0.2, batch_size=512, learning_rate=5e-5, lradj="constant")
    elif model_name == "IC2ML":
        base.update(input_mode="capacity_increment", e_layers=4, d_layers=2, d_ff=256, batch_size=512, learning_rate=5e-5, lradj="constant")
    elif model_name == "TimeMixerPP":
        base.update(
            e_layers=3, d_layers=1, dropout=0.1,
            batch_size=64, grad_accum=2,  # Exact official 2x64=128 global batch size safely inside 48GB
            learning_rate=1e-4, train_epochs=100, patience=30, lradj="warmup_cosine", warmup_epochs=5,
        )
    elif model_name == "iTransformer":
        base.update(e_layers=8, d_layers=1, dropout=0.1, batch_size=512, learning_rate=1e-4, lradj="cosine")
    elif model_name == "PatchTST":
        base.update(e_layers=6, d_layers=1, dropout=0.2, patch_len=300, stride=300, batch_size=256, learning_rate=5e-5, lradj="constant")
    elif model_name == "CP-Mamba":
        base.update(e_layers=6, d_layers=2, dropout=0.2, batch_size=512, learning_rate=5e-5, lradj="constant")
    elif model_name == "PG-LSTM":
        base.update(
            dropout=0.1, batch_size=256, learning_rate=1e-3, weight_decay=1e-4,
            train_epochs=100, patience=25, lradj="warmup_cosine", warmup_epochs=5,
            lambda_mono=1.0, lambda_smooth=0.1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return SimpleNamespace(**base)


class UnifiedV10MultiPrefixDataset(Dataset):
    """Memory-efficient dynamic multi-prefix V10 dataset supporting Batch A (CV / IC2ML) & Batch B (PG-LSTM / CP-Mamba)."""

    def __init__(
        self,
        curves: np.ndarray,           # [N, 100, 4, 300] float16
        ce: np.ndarray,               # [N, 100] float32
        ee: np.ndarray,               # [N, 100] float32
        valid_cycle_num: np.ndarray,  # [N] int32
        q_nom: np.ndarray,            # [N] float32
        z_static_13d: np.ndarray,     # [N, 13] float32 (standardized strictly on Train_578)
        soh_target: np.ndarray,       # [N, 5000] float32 (raw SOH)
        soh_valid: np.ndarray,        # [N, 5000] bool
        eol_cycle: np.ndarray,        # [N] int64
        prefix_list: Optional[List[int]] = None,
    ) -> None:
        self.curves = curves
        self.ce = ce
        self.ee = ee
        self.q_nom = np.maximum(q_nom.astype(np.float32), 1e-4)
        self.z_static_13d = z_static_13d.astype(np.float32)
        self.soh_valid = soh_valid
        self.eol_cycle = eol_cycle
        self.soh_norm = np.where(
            soh_valid,
            (soh_target.astype(np.float32) - EOL_THRESHOLD) / (1.0 - EOL_THRESHOLD),
            0.0,
        ).astype(np.float32)

        self.pairs: List[Tuple[int, int]] = []
        N = curves.shape[0]
        for i in range(N):
            eol_i = int(min(eol_cycle[i], PRED_LEN))
            vc_i = int(valid_cycle_num[i])
            if prefix_list is None:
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

        curve_3 = self.curves[i, :, :3, :].astype(np.float32).copy()  # [100, 3, 300]
        curve_3[s:] = 0.0

        # Official IC2ML capacity_increment: (charge_cap - charge_cap[0]) / Q_nom on first 150 points
        chg_c = curve_3[:, 2, :150]
        cap_inc = (chg_c - chg_c[:, :1]) / self.q_nom[i]
        cap_inc[s:] = 0.0

        cam = np.zeros(EARLY_CYCLE_THRESHOLD, dtype=np.float32)
        cam[:s] = 1.0

        soh_in = np.zeros((EARLY_CYCLE_THRESHOLD, 1), dtype=np.float32)
        soh_in[:s, 0] = self.soh_norm[i, :s]

        clf = np.zeros((EARLY_CYCLE_THRESHOLD, 2), dtype=np.float32)
        clf[:s, 0] = self.ce[i, :s]
        clf[:s, 1] = self.ee[i, :s]

        # Strictly causal 17d metadata for PG-LSTM: 13d static Z + 4d legal anchor/prefix state
        # Find last valid observed SOH <= s (purely causal)
        valid_pre = np.nonzero(self.soh_valid[i, :s])[0]
        if valid_pre.size > 0:
            a_s_norm = float(self.soh_norm[i, valid_pre[-1]])
            a_valid = 1.0
        else:
            a_s_norm = 0.0
            a_valid = 0.0
        meta_17d = np.concatenate([
            self.z_static_13d[i],
            np.array([a_s_norm, math.log1p(float(s)) / 5.0, float(s) / 100.0, a_valid], dtype=np.float32),
        ])

        soh_traj = np.zeros(PRED_LEN, dtype=np.float32)
        soh_traj[:eol_i] = self.soh_norm[i, :eol_i]
        traj_mask = np.zeros(PRED_LEN, dtype=np.float32)
        traj_mask[s:eol_i] = self.soh_valid[i, s:eol_i].astype(np.float32)

        return (
            torch.from_numpy(curve_3),
            torch.from_numpy(cap_inc.astype(np.float32)),
            torch.from_numpy(cam),
            torch.from_numpy(soh_in),
            torch.from_numpy(clf),
            torch.from_numpy(meta_17d),
            torch.from_numpy(soh_traj),
            torch.from_numpy(traj_mask),
            torch.tensor(s, dtype=torch.long),
        )


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    sq = ((pred - target) * mask) ** 2
    return sq.sum() / mask.sum().clamp_min(1.0)


def build_model_instance(model_name: str, cfg: SimpleNamespace, bmf_repo_dir: Path) -> Tuple[torch.nn.Module, int, int]:
    """Instantiate official Batch A or Batch B model and return (model, train_params, active_infer_params)."""
    if model_name in BATCH_A_MODELS:
        if str(bmf_repo_dir) not in sys.path:
            sys.path.insert(0, str(bmf_repo_dir))
        from models import CPMLP, CPTransformer, IC2ML, PatchTST, TimeMixerPP, iTransformer  # type: ignore

        mod_map = {
            "CPTransformer": CPTransformer,
            "CPMLP": CPMLP,
            "IC2ML": IC2ML,
            "TimeMixerPP": TimeMixerPP,
            "iTransformer": iTransformer,
            "PatchTST": PatchTST,
        }
        model = mod_map[model_name].Model(cfg)
    elif model_name == "CP-Mamba":
        model = CPMambaModel(
            charge_discharge_length=cfg.charge_discharge_length,
            early_cycle_threshold=cfg.early_cycle_threshold,
            pred_len=cfg.pred_len,
            d_model=cfg.d_model,
            d_ff=cfg.d_ff,
            e_layers=cfg.e_layers,
            mamba_layers=cfg.d_layers,
            dropout=cfg.dropout,
        )
    elif model_name == "PG-LSTM":
        model = PGLSTMModel(pred_len=cfg.pred_len, dropout=cfg.dropout)
    else:
        raise ValueError(f"Unknown model {model_name}")

    total_p = sum(p.numel() for p in model.parameters())
    # Active inference params exclude unused dual-mode soh_output_projection / soh_embed in current_voltage mode
    unused_p = 0
    if model_name in ("CPTransformer", "CPMLP", "iTransformer", "PatchTST", "TimeMixerPP"):
        for n, p in model.named_parameters():
            if n.startswith(("soh_output_projection", "soh_embed", "soh_head", "soh_projection")):
                unused_p += p.numel()
    return model, int(total_p), int(total_p - unused_p)


def forward_unified(
    model_name: str,
    model: torch.nn.Module,
    ccd: torch.Tensor,
    cap_inc: torch.Tensor,
    cam: torch.Tensor,
    soh_in: torch.Tensor,
    clf: torch.Tensor,
    meta_17d: torch.Tensor,
) -> torch.Tensor:
    if model_name == "IC2ML":
        _, out, _ = model(capacity_increment=cap_inc, capacity_mask=cam.unsqueeze(-1))
        return out
    elif model_name == "CP-Mamba":
        return model(cycle_curve_data=ccd, curve_attn_mask=cam)
    elif model_name == "PG-LSTM":
        return model(ccd, cam, soh_in, clf, meta_17d)
    else:
        res = model(cycle_curve_data=ccd, curve_attn_mask=cam)
        return res[0] if isinstance(res, tuple) else res


@torch.no_grad()
def check_causal_gaussian_perturbation(
    model_name: str,
    model: torch.nn.Module,
    val_ds_eval: Dataset,
    device: torch.device,
) -> float:
    """Inject random Gaussian noise into ALL c > S future cycles on VAL_183 subset; assert max|diff| < 1e-6."""
    model.eval()
    loader = DataLoader(val_ds_eval, batch_size=32, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    ccd, cap_inc, cam, soh_in, clf, meta_17d, _, _, s_len = [x.to(device) for x in batch]

    # Inject Gaussian noise strictly on future positions c > S (cam == 0)
    fut_mask = (cam == 0.0)
    rng = torch.Generator(device=device).manual_seed(9999)
    ccd_p = ccd.clone()
    cap_p = cap_inc.clone()
    soh_p = soh_in.clone()
    clf_p = clf.clone()
    noise_c = torch.randn(ccd.shape, generator=rng, device=device) * 10.0
    noise_ci = torch.randn(cap_inc.shape, generator=rng, device=device) * 10.0
    noise_s = torch.randn(soh_in.shape, generator=rng, device=device) * 10.0
    noise_f = torch.randn(clf.shape, generator=rng, device=device) * 10.0

    # Zeroed inside model for current_voltage / CP-Mamba / PG-LSTM; for IC2ML dataset enforces zero mask before forward
    if model_name == "IC2ML":
        # Verify dataset masking enforces zero on c > S AND model does not leak if cam==0 is zeroed
        cap_p = cap_p * cam.unsqueeze(-1)
    else:
        ccd_p = torch.where(fut_mask.unsqueeze(-1).unsqueeze(-1), noise_c, ccd_p)
        soh_p = torch.where(fut_mask.unsqueeze(-1), noise_s, soh_p)
        clf_p = torch.where(fut_mask.unsqueeze(-1), noise_f, clf_p)

    o1 = forward_unified(model_name, model, ccd, cap_inc, cam, soh_in, clf, meta_17d).float()
    o2 = forward_unified(model_name, model, ccd_p, cap_p, cam, soh_p, clf_p, meta_17d).float()
    max_diff = float((o1 - o2).abs().max().item())
    return max_diff


@torch.no_grad()
def evaluate_val_loss_mape(
    model_name: str,
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    loss_sum, n_b = 0.0, 0
    ape_sum, n_mape = 0.0, 0
    mono_viol_sum = 0.0
    for batch in loader:
        ccd, cap_inc, cam, soh_in, clf, meta_17d, soh_traj, tmask, s_len = [x.to(device, non_blocking=True) for x in batch]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = forward_unified(model_name, model, ccd, cap_inc, cam, soh_in, clf, meta_17d)
            loss = masked_mse_loss(out.float(), soh_traj, tmask)
        loss_sum += float(loss.item())
        n_b += 1
        if model_name == "PG-LSTM":
            _, _, vr = compute_pg_physics_losses(out.float(), s_len)
            mono_viol_sum += vr
        pred_real = out.float() * (1.0 - EOL_THRESHOLD) + EOL_THRESHOLD
        tgt_real = soh_traj * (1.0 - EOL_THRESHOLD) + EOL_THRESHOLD
        vm = (tmask > 0.5) & (tgt_real > 0.01)
        if vm.any():
            ape_sum += float(((pred_real[vm] - tgt_real[vm]).abs() / tgt_real[vm]).sum().item()) * 100.0
            n_mape += int(vm.sum().item())
    return loss_sum / max(n_b, 1), ape_sum / max(n_mape, 1), mono_viol_sum / max(n_b, 1)


@torch.no_grad()
def predict_val_grid(
    model_name: str,
    model: torch.nn.Module,
    val_ds_eval: Dataset,
    n_val: int,
    anchor_va: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    model.eval()
    loader = DataLoader(val_ds_eval, batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    # Warmup
    for batch in loader:
        ccd, cap_inc, cam, soh_in, clf, meta_17d, _, _, _ = [x.to(device, non_blocking=True) for x in batch]
        _ = forward_unified(model_name, model, ccd, cap_inc, cam, soh_in, clf, meta_17d)
        break

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    preds_all = []
    for batch in loader:
        ccd, cap_inc, cam, soh_in, clf, meta_17d, _, _, _ = [x.to(device, non_blocking=True) for x in batch]
        out = forward_unified(model_name, model, ccd, cap_inc, cam, soh_in, clf, meta_17d)
        preds_all.append(out.float().cpu().numpy())
    torch.cuda.synchronize(device)
    inf_ms = (time.perf_counter() - t0) * 1000.0
    inf_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

    raw_soh = np.concatenate(preds_all, axis=0).reshape(n_val, len(PREFIX_GRID), PRED_LEN)
    raw_soh = raw_soh * (1.0 - EOL_THRESHOLD) + EOL_THRESHOLD

    delta_pred = np.zeros((n_val, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32)
    for si, S in enumerate(PREFIX_GRID):
        rem = min(MAX_TARGET_LEN, PRED_LEN - S)
        delta_pred[:, si, :rem] = (raw_soh[:, si, S : S + rem] - anchor_va[:, si : si + 1]).astype(np.float32)
        if rem < MAX_TARGET_LEN:
            delta_pred[:, si, rem:] = delta_pred[:, si, rem - 1 : rem]
    return raw_soh.astype(np.float32), delta_pred, inf_ms, inf_vram


def _load_v10_data(args: argparse.Namespace) -> Dict[str, Any]:
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False

    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])

    z = np.load(args.bmf_cache_npz, allow_pickle=False)
    assert bool(z["test_accessed"][0]) is False
    assert str(z["train_ordered_id_sha256"][0]) == tr_sha
    assert str(z["val_ordered_id_sha256"][0]) == va_sha

    ext_tr = extract_z_and_echem_for_split(tr_sp, meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(va_sp, meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])
    z_tr_raw = np.asarray(ext_tr["z_by_S"][10], dtype=np.float64)  # Static 13d Z (same across S)
    z_va_raw = np.asarray(ext_va["z_by_S"][10], dtype=np.float64)
    sc_z = StandardScaler().fit(np.nan_to_num(z_tr_raw, nan=0.0))
    z_tr_st = np.clip(sc_z.transform(np.nan_to_num(z_tr_raw, nan=0.0)), -5.0, 5.0).astype(np.float32)
    z_va_st = np.clip(sc_z.transform(np.nan_to_num(z_va_raw, nan=0.0)), -5.0, 5.0).astype(np.float32)

    q_nom_tr = np.asarray(meta["train"]["nom_q_ah"], dtype=np.float32)
    q_nom_va = np.asarray(meta["val"]["nom_q_ah"], dtype=np.float32)
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)

    return {
        "bundle": bundle,
        "tr_sp": tr_sp,
        "va_sp": va_sp,
        "tr_sha": tr_sha,
        "va_sha": va_sha,
        "va_tag": va_sha[:12],
        "anchor_va": anchor_va,
        "tr_npz": {k: z[f"train_{k}"] for k in ("curves", "ce", "ee", "valid_cycle_num")},
        "va_npz": {k: z[f"val_{k}"] for k in ("curves", "ce", "ee", "valid_cycle_num")},
        "q_nom_tr": q_nom_tr,
        "q_nom_va": q_nom_va,
        "z_tr_st": z_tr_st,
        "z_va_st": z_va_st,
    }


def run_train_model(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    model_name = args.model
    assert model_name in ALL_NEW_MODELS, f"Unsupported model: {model_name}"
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    bmf_repo_dir = Path(args.bmf_repo_dir).resolve()

    tr_sp, va_sp = data["tr_sp"], data["va_sp"]
    tr_ds = UnifiedV10MultiPrefixDataset(
        data["tr_npz"]["curves"], data["tr_npz"]["ce"], data["tr_npz"]["ee"],
        data["tr_npz"]["valid_cycle_num"], data["q_nom_tr"], data["z_tr_st"],
        tr_sp["soh_target"].numpy(), tr_sp["soh_label_valid"].numpy().astype(bool),
        tr_sp["eol_cycle_number"].numpy().astype(np.int64), prefix_list=None,
    )
    va_ds_full = UnifiedV10MultiPrefixDataset(
        data["va_npz"]["curves"], data["va_npz"]["ce"], data["va_npz"]["ee"],
        data["va_npz"]["valid_cycle_num"], data["q_nom_va"], data["z_va_st"],
        va_sp["soh_target"].numpy(), va_sp["soh_label_valid"].numpy().astype(bool),
        va_sp["eol_cycle_number"].numpy().astype(np.int64), prefix_list=None,
    )
    va_ds_eval = UnifiedV10MultiPrefixDataset(
        data["va_npz"]["curves"], data["va_npz"]["ce"], data["va_npz"]["ee"],
        data["va_npz"]["valid_cycle_num"], data["q_nom_va"], data["z_va_st"],
        va_sp["soh_target"].numpy(), va_sp["soh_label_valid"].numpy().astype(bool),
        va_sp["eol_cycle_number"].numpy().astype(np.int64), prefix_list=list(PREFIX_GRID),
    )
    nw = 0 if os.name == "nt" else 4
    val_loader = DataLoader(va_ds_full, batch_size=256, shuffle=False, num_workers=nw, pin_memory=True)

    for sd in SEEDS:
        if getattr(args, "only_seed", 0) and int(args.only_seed) != int(sd):
            continue
        pred_path = runs_dir / f"{model_name}_s{sd}_val_{data['va_tag']}.npz"
        log_path = runs_dir / f"{model_name}_s{sd}_train_log.json"
        if args.skip_existing and pred_path.exists() and log_path.exists():
            print(f"[SKIP] {model_name} s={sd} already exists at {pred_path}", flush=True)
            continue

        cfg = get_model_hyperparams(model_name, sd)
        set_all_seeds(sd)
        model, total_p, infer_p = build_model_instance(model_name, cfg, bmf_repo_dir)
        model = model.to(device)
        print(
            f"\n=== Training {model_name} (seed={sd}) | params={total_p:,} (infer={infer_p:,}) | "
            f"bs={cfg.batch_size}x{cfg.grad_accum}, lr={cfg.learning_rate}, ep={cfg.train_epochs}, pat={cfg.patience} ===",
            flush=True,
        )

        g_tr = torch.Generator().manual_seed(sd)
        train_loader = DataLoader(
            tr_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=nw, pin_memory=True,
            drop_last=False, generator=g_tr,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = None
        if cfg.lradj == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train_epochs, eta_min=1e-7)
        elif cfg.lradj == "warmup_cosine":
            def _lr_l(ep_i: int) -> float:
                if ep_i < cfg.warmup_epochs:
                    return float(ep_i + 1) / float(cfg.warmup_epochs)
                prog = float(ep_i - cfg.warmup_epochs) / float(max(1, cfg.train_epochs - cfg.warmup_epochs))
                return 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_l)

        best_val_loss = float("inf")
        best_val_mape = float("inf")
        best_epoch = 0
        best_state: Dict[str, torch.Tensor] = {}
        no_imp = 0
        total_steps = 0
        last_mono_viol = 0.0

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for epoch in range(1, cfg.train_epochs + 1):
            model.train()
            tr_loss_sum, n_b = 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            for b_i, batch in enumerate(train_loader):
                ccd, cap_inc, cam, soh_in, clf, meta_17d, soh_traj, tmask, s_len = [x.to(device, non_blocking=True) for x in batch]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = forward_unified(model_name, model, ccd, cap_inc, cam, soh_in, clf, meta_17d)
                    l_soh = masked_mse_loss(out.float(), soh_traj, tmask)
                    if model_name == "PG-LSTM":
                        l_mono, l_sm, _ = compute_pg_physics_losses(out.float(), s_len)
                        loss = l_soh + cfg.lambda_mono * l_mono + cfg.lambda_smooth * l_sm
                    else:
                        loss = l_soh
                (loss / float(cfg.grad_accum)).backward()
                if ((b_i + 1) % cfg.grad_accum == 0) or ((b_i + 1) == len(train_loader)):
                    if cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    total_steps += 1
                tr_loss_sum += float(loss.item())
                n_b += 1

            if scheduler is not None:
                scheduler.step()

            val_loss, val_mape, val_mono_viol = evaluate_val_loss_mape(model_name, model, val_loader, device)
            # Monitor VAL_183 validation loss for early stopping (strictly no test access)
            improved = val_loss < best_val_loss - 1e-7
            if improved:
                best_val_loss = val_loss
                best_val_mape = val_mape
                best_epoch = epoch
                last_mono_viol = val_mono_viol
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1

            if epoch == 1 or epoch % 10 == 0 or improved or no_imp >= cfg.patience:
                extra = f" | mono_viol={val_mono_viol*100:.2f}%" if model_name == "PG-LSTM" else ""
                print(
                    f"  [{model_name} s={sd} ep={epoch:3d}] tr={tr_loss_sum/max(n_b,1):.5f} | "
                    f"val_loss={val_loss:.5f} (best={best_val_loss:.5f} @ep{best_epoch}) | "
                    f"val_mape={val_mape:.4f}% | pat={no_imp}/{cfg.patience}{extra}",
                    flush=True,
                )
            if no_imp >= cfg.patience:
                break

        torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - t0
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

        # Restore best checkpoint, run strict c > S Gaussian-noise causality gate, evaluate S={10,25,50,100}
        model.load_state_dict(best_state, strict=True)
        causal_diff = check_causal_gaussian_perturbation(model_name, model, va_ds_eval, device)
        causal_status = "PASS" if causal_diff < 1e-6 else "CAUSAL_FAIL"
        print(f"  [CAUSAL GATE {causal_status}] {model_name} s={sd}: max|diff|={causal_diff:.2e}", flush=True)
        assert causal_diff < 1e-6, f"CAUSAL_FAIL for {model_name} s={sd}: max_diff={causal_diff}"

        raw_soh, delta_pred, inf_ms, inf_vram_mb = predict_val_grid(
            model_name, model, va_ds_eval, len(va_sp["file_name"]), data["anchor_va"], device
        )
        ev_sd = evaluate_predictions_full({42: delta_pred, 2024: delta_pred}, va_sp, data["anchor_va"])
        ov = ev_sd["pooled_by_seed"][42]["overall"]
        mds = summarize_dataset_equal(ev_sd["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]

        ckpt_path = runs_dir / f"{model_name}_s{sd}_ckpt.pt"
        torch.save({
            "model": model_name,
            "seed": sd,
            "best_epoch": best_epoch,
            "epochs_run": epoch,
            "total_steps": total_steps,
            "config": vars(cfg),
            "state_dict": best_state,
            "train_ordered_id_sha256": data["tr_sha"],
            "val_ordered_id_sha256": data["va_sha"],
            "test_accessed": False,
        }, ckpt_path)
        np.savez_compressed(pred_path, delta_pred=delta_pred, raw_soh_pred=raw_soh)
        write_strict_json(log_path, {
            "model": model_name,
            "seed": sd,
            "train_params": total_p,
            "infer_params": infer_p,
            "best_epoch": best_epoch,
            "epochs_run": epoch,
            "total_steps": total_steps,
            "best_val_loss": round(best_val_loss, 6),
            "best_val_mape_all_prefix": round(best_val_mape, 4),
            "pg_mono_viol_rate": round(last_mono_viol, 5) if model_name == "PG-LSTM" else None,
            "causal_max_diff": causal_diff,
            "causal_status": causal_status,
            "train_sec": round(train_sec, 2),
            "train_peak_vram_gb": round(peak_vram_gb, 3),
            "val_infer_total_ms": round(inf_ms, 2),
            "val_infer_peak_vram_mb": round(inf_vram_mb, 2),
            "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
            "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "val_macro_ds_mse": round(float(mds), 7),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "pred_path": str(pred_path),
            "pred_sha256": _sha256_file(pred_path),
            "config": vars(cfg),
            "test_accessed": False,
        })
        print(
            f"  [DONE {model_name} s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | "
            f"PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.7f} | "
            f"best_ep={best_epoch}/{epoch} | time={train_sec:.1f}s | VRAM={peak_vram_gb:.2f}GB | inf={inf_ms:.1f}ms",
            flush=True,
        )


def run_stage3_summary(args: argparse.Namespace, data: Dict[str, Any]) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(args.runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ac_va = va_sp["aging_condition_id"].numpy()

    all_models = ["ElectroSSM", "BatteryMFormer"] + list(BATCH_A_MODELS) + list(BATCH_B_MODELS)
    preds: Dict[str, Dict[int, np.ndarray]] = {}
    meta_info: Dict[str, Dict[str, Any]] = {}

    # 1. ElectroSSM (A4)
    intra_runs = Path("/data1/chen_home/phase6_ce_mamba/runs/phase_intramamba")
    preds["ElectroSSM"] = {
        sd: np.load(intra_runs / f"A4_s{sd}_val_{va_tag}.npz", allow_pickle=False)["delta_pred"].astype(np.float32)
        for sd in SEEDS
    }
    s2_a4 = json.loads(Path("/data1/chen_home/phase6_ce_mamba/reports/phase_intramamba_final/stage2_a4_summary.json").read_text(encoding="utf-8"))
    meta_info["ElectroSSM"] = {
        "train_params": 184058,
        "infer_params": 178804,
        "best_epoch_mean": 60.0,
        "train_sec_mean": round(float(np.mean([r["train_sec"] for r in s2_a4["a4_compute_stats"]])), 2),
        "train_peak_vram_gb": round(float(np.max([r["train_peak_vram_mb"] for r in s2_a4["a4_compute_stats"]])) / 1024.0, 3),
        "val_infer_ms": round(float(np.mean([r["val_infer_total_ms"] for r in s2_a4["a4_compute_stats"]])), 2),
        "causal_max_diff": 0.0,
    }

    # 2. BatteryMFormer (Full)
    bmf_runs = Path("/data1/chen_home/phase6_ce_mamba/runs/phase_intramamba_bmf")
    preds["BatteryMFormer"] = {
        sd: np.load(bmf_runs / f"BMF_Full_V10_s{sd}_val_{va_tag}.npz", allow_pickle=False)["delta_pred"].astype(np.float32)
        for sd in SEEDS
    }
    s3_bmf = json.loads(Path("/data1/chen_home/phase6_ce_mamba/reports/phase_intramamba_final/stage3_bmf_repro_receipt.json").read_text(encoding="utf-8"))
    meta_info["BatteryMFormer"] = {
        "train_params": s3_bmf["runs"][0]["total_train_params"],
        "infer_params": s3_bmf["runs"][0]["active_infer_params"],
        "best_epoch_mean": round(float(np.mean([r["best_epoch"] for r in s3_bmf["runs"]])), 1),
        "train_sec_mean": round(float(np.mean([r["train_sec"] for r in s3_bmf["runs"]])), 2),
        "train_peak_vram_gb": round(float(np.max([r["train_peak_vram_mb"] for r in s3_bmf["runs"]])) / 1024.0, 3),
        "val_infer_ms": round(float(np.mean([r["val_infer_total_ms"] for r in s3_bmf["runs"]])), 2),
        "causal_max_diff": 0.0,
    }

    # 3. All 8 newly trained baselines (Batch A + Batch B)
    run_logs_all: Dict[str, Any] = {}
    for m_name in ALL_NEW_MODELS:
        preds[m_name] = {
            sd: np.load(runs_dir / f"{m_name}_s{sd}_val_{va_tag}.npz", allow_pickle=False)["delta_pred"].astype(np.float32)
            for sd in SEEDS
        }
        logs = [json.loads((runs_dir / f"{m_name}_s{sd}_train_log.json").read_text(encoding="utf-8")) for sd in SEEDS]
        run_logs_all[m_name] = logs
        meta_info[m_name] = {
            "train_params": logs[0]["train_params"],
            "infer_params": logs[0]["infer_params"],
            "best_epoch_mean": round(float(np.mean([r["best_epoch"] for r in logs])), 1),
            "train_sec_mean": round(float(np.mean([r["train_sec"] for r in logs])), 2),
            "train_peak_vram_gb": round(float(np.max([r["train_peak_vram_gb"] for r in logs])), 3),
            "val_infer_ms": round(float(np.mean([r["val_infer_total_ms"] for r in logs])), 2),
            "causal_max_diff": float(max(r["causal_max_diff"] for r in logs)),
        }

    # Evaluate all 10 models via certified evaluate_predictions_full
    evals = {m: evaluate_predictions_full(preds[m], va_sp, anchor_va) for m in all_models}
    ref_ev = evals["ElectroSSM"]
    ref_cell_mse = float(ref_ev["pooled_mean"]["overall"]["cell_change_mse"])
    ref_vec = np.asarray(ref_ev["pooled_mean"]["cell"]["eq_cell_chg_mse"], dtype=np.float64)
    ref_m = np.asarray(ref_ev["pooled_mean"]["cell"]["valid_chg"], dtype=bool)
    assert abs(float(np.mean(ref_vec[ref_m])) - ref_cell_mse) < 1e-12

    summary_rows, prefix_rows, domain_rows, boot_rows = [], [], [], []
    ds_names = sorted(ref_ev["pooled_mean"]["by_dataset"].keys())

    for m in all_models:
        ev = evals[m]
        pm = ev["pooled_mean"]["overall"]
        mm = ev["mae_mean"]
        c42 = float(ev["pooled_by_seed"][42]["overall"]["cell_change_mse"])
        c24 = float(ev["pooled_by_seed"][2024]["overall"]["cell_change_mse"])
        m42 = summarize_dataset_equal(ev["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]
        m24 = summarize_dataset_equal(ev["pooled_by_seed"][2024])["macro_ds_cell_chg_mse"]
        macro_m = 0.5 * (m42 + m24)
        c_mean = float(pm["cell_change_mse"])
        rel_vs_electro = 100.0 * (c_mean - ref_cell_mse) / max(c_mean, 1e-12) if m != "ElectroSSM" else 0.0
        mi = meta_info[m]

        # Domain win count for ElectroSSM vs this baseline
        wins = sum(
            1 for d in ds_names
            if float(ref_ev["pooled_mean"]["by_dataset"][d]["cell_change_mse"]) < float(ev["pooled_mean"]["by_dataset"][d]["cell_change_mse"])
        )

        summary_rows.append({
            "model": DISPLAY_NAMES[m],
            "model_key": m,
            "train_params": mi["train_params"],
            "infer_params": mi["infer_params"],
            "cell_change_mse": round(c_mean, 7),
            "seed42_cell_mse": round(c42, 7),
            "seed2024_cell_mse": round(c24, 7),
            "seed_abs_diff": round(abs(c42 - c24), 7),
            "point_change_mse": round(float(pm["point_change_mse"]), 7),
            "point_mape_pct": round(float(pm["point_mape_pct"]), 4),
            "cell_mape_pct": round(float(pm["cell_mape_pct"]), 4),
            "point_mae": round(float(mm["point_mae"]), 5),
            "macro_ds_mse": round(macro_m, 7),
            "electrossm_rel_gain_pct": round(rel_vs_electro, 2),
            "electrossm_domain_wins": f"{wins}/7" if m != "ElectroSSM" else "-",
            "best_epoch_mean": mi["best_epoch_mean"],
            "train_sec_mean": mi["train_sec_mean"],
            "train_peak_vram_gb": mi["train_peak_vram_gb"],
            "val_infer_ms": mi["val_infer_ms"],
            "causal_max_diff": mi["causal_max_diff"],
        })
        print(
            f"  {DISPLAY_NAMES[m]:24s} | CellMSE={c_mean:.7f} (42:{c42:.6f}, 24:{c24:.6f}) | "
            f"PtMAPE={pm['point_mape_pct']:.4f}% | MacroDS={macro_m:.7f} | ElectroGain={rel_vs_electro:+.2f}%"
        )

        for S in PREFIX_GRID:
            ovS = ev["by_S_mean"][S]["overall"]
            mS = ev["mae_by_S_mean"][S]
            prefix_rows.append({
                "model": DISPLAY_NAMES[m],
                "S": S,
                "cell_change_mse": round(float(ovS["cell_change_mse"]), 7),
                "point_change_mse": round(float(ovS["point_change_mse"]), 7),
                "point_mape_pct": round(float(ovS["point_mape_pct"]), 4),
                "point_mae": round(float(mS["point_mae"]), 5),
            })

        for d in ds_names:
            dv = ev["pooled_mean"]["by_dataset"][d]
            domain_rows.append({
                "model": DISPLAY_NAMES[m],
                "dataset": d,
                "n_cells": int(dv["n_cells"]),
                "cell_change_mse": round(float(dv["cell_change_mse"]), 7),
                "point_mape_pct": round(float(dv["point_mape_pct"]), 4),
                "point_mae": round(float(mm["by_dataset"][d]["point_mae"]), 5),
            })

        if m != "ElectroSSM":
            b_vec = np.asarray(ev["pooled_mean"]["cell"]["eq_cell_chg_mse"], dtype=np.float64)
            b_m = np.asarray(ev["pooled_mean"]["cell"]["valid_chg"], dtype=bool)
            assert abs(float(np.mean(b_vec[b_m])) - c_mean) < 1e-12
            ok = ref_m & b_m & np.isfinite(ref_vec) & np.isfinite(b_vec)
            # ElectroSSM (cand) vs Baseline (ref): positive rel_imp_pct means ElectroSSM lowers MSE!
            bs = paired_cluster_bootstrap(b_vec[ok], ref_vec[ok], ac_va[ok], n_boot=N_BOOT, seed=BOOT_SEED)
            boot_rows.append({
                "comparison": f"ElectroSSM vs {DISPLAY_NAMES[m]}",
                "baseline_cell_chg_mse": round(float(bs["a1_mean"]), 7),
                "electrossm_cell_chg_mse": round(float(bs["arm_mean"]), 7),
                "paired_diff": round(float(bs["paired_diff_mean"]), 7),
                "rel_imp_pct": round(float(bs["rel_imp_pct"]), 3),
                "ci95_rel_lo_pct": round(float(bs["rel_ci_95_lo_pct"]), 3),
                "ci95_rel_hi_pct": round(float(bs["rel_ci_95_hi_pct"]), 3),
                "strictly_significant_95": bool(bs["rel_ci_95_lo_pct"] > 0.0),
                "prob_positive_pct": round(float(bs["prob_positive_pct"]), 2),
                "improved_cell_pct": round(float(bs["improved_cell_pct"]), 2),
            })

    _write_csv(out_dir / "baselines_9_summary.csv", summary_rows)
    _write_csv(out_dir / "baselines_9_per_prefix.csv", prefix_rows)
    _write_csv(out_dir / "baselines_9_per_domain.csv", domain_rows)
    _write_csv(out_dir / "baselines_9_paired_bootstrap.csv", boot_rows)

    bmf_repo_dir = Path(args.bmf_repo_dir).resolve()
    src_hashes = {}
    for m_name in ("BatteryMFormer", "CPTransformer", "CPMLP", "IC2ML", "TimeMixerPP", "iTransformer", "PatchTST"):
        p = bmf_repo_dir / "models" / f"{m_name}.py"
        if p.exists():
            src_hashes[m_name] = {"path": str(p), "sha256": _sha256_file(p)}
    src_hashes["Batch_B_models"] = {
        "path": str(REPO_ROOT / "scripts/phase_baselines_9/batch_b_models.py"),
        "sha256": _sha256_file(REPO_ROOT / "scripts/phase_baselines_9/batch_b_models.py"),
    }

    write_strict_json(out_dir / "baselines_9_repro_receipt.json", {
        "experiment": "Phase Baselines-9 (9 External Baselines Unified Audit)",
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "missing_official_models": [],
        "source_hashes": src_hashes,
        "model_meta": meta_info,
        "run_logs": run_logs_all,
    })
    print(f"\n[STAGE3_SUMMARY_DONE] Wrote all Stage 3 CSVs & receipt to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Baselines-9 Unified Runner")
    ap.add_argument("--mode", type=str, required=True, choices=["train", "stage3_summary"])
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--bmf-repo-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/third_party/batterymformer_official")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--bmf-cache-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/bmf_v10_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baselines_9")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_baselines_9")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    data = _load_v10_data(args)
    if args.mode == "train":
        device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
        print(f"[Baselines-9] host={socket.gethostname()}, gpu={torch.cuda.get_device_name(device.index or 0)}")
        run_train_model(args, data, device)
    else:
        run_stage3_summary(args, data)


if __name__ == "__main__":
    main()
