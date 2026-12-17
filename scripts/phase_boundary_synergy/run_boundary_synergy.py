#!/usr/bin/env python3
"""Phase Boundary-Synergy: End-of-Charge Isolation (P0-2) & Mamba/MLP x 4-Region/MeanPool 2x2 Synergy (5 Seeds).

Strict Protocol & Redlines:
  - Test_171 strictly sealed (test_accessed = False).
  - Read-only reuse of historical 5-seed A0 (599.44), G2 (658.83), G7 (642.47), FS2_PA (702.98) with SHA256 audit.
  - Trains ONLY 2 new controlled variants x 5 seeds {7, 42, 123, 2024, 3407} (10 runs total):
      1. P0_2_NoChgEnd    : Exact A0 (176,042 params, zero extra params) with ONLY Region 2 replaced from
                            last-token(step in {0,1}) to masked mean over rest (step==1), falling back to
                            masked mean over charge+rest (step in {0,1}) when rest is absent (e.g. HUST).
      2. P0_3_MLP_MeanPool: Exact G7 2-layer Pointwise MLP backbone (56,370 params) + exact G2 readout
                            (MaskedMeanPool(64) -> Linear(64,256) + LayerNorm(256), cyc_fuse 256->144->96).
  - Exact A0/G2/G7 training protocol: 60 epochs, 4380 steps, bs=32, strict FP32, AdamW lr=1e-3,
    5% warmup + cosine to 1e-5, max_norm=1.0, 15% aux grad cap, NO VAL early stopping.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import inspect
import json
import math
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_arch_attribution.arch_attribution_models import (
    ArchAttributionNet,
    PointwiseMLPCycleBackbone,
    count_train_and_infer_params,
)
from scripts.phase_arch_attribution.run_arch_attribution import _build_param_groups_safe
from scripts.phase_arch_attribution_final.run_arch_attribution_final import (
    SEEDS_2,
    _paired_bootstrap_dual_mode,
    _seed_cell_matrix,
)
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_5, _eval_single_seed
from scripts.phase_electrossm_lite.electrossm_lite_models import (
    D_MACRO_LITE,
    ElectroSSMLiteNet,
    build_variant_from_full_init,
)
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BATCH_SIZE,
    BOOT_SEED,
    N_BOOT,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_intramamba.intramamba_models import (
    D_CYC_OUT,
    D_MODEL,
    D_POINT_IN,
    K_KNOTS,
    IntraMambaNet,
    Mamba2CycleBackbone,
)
from scripts.phase_intramamba.run_phase_intramamba import (
    AUX_GRAD_CAP_RATIO,
    _build_batch_tensors,
    _compute_soh_loss,
    _run_aux_packed,
)
from scripts.phase_q1.run_phase_q1 import (
    EPOCHS,
    ETA_MIN,
    LR,
    MAX_GRAD_NORM,
    WARMUP_FRAC,
    _write_csv,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

NEW_VARIANTS: Tuple[str, ...] = ("P0_2_NoChgEnd", "P0_3_MLP_MeanPool")
ALL_MODELS: Tuple[str, ...] = ("A0", "P0_2_NoChgEnd", "FS2_PA", "G2", "G7", "P0_3_MLP_MeanPool")
HIST_REFS: Dict[str, float] = {
    "A0": 599.44,
    "G2": 658.83,
    "G7": 642.47,
    "FS2_PA": 702.98,
}
DISPLAY_NAMES: Dict[str, str] = {
    "A0": "Mamba2 + 4-Region (A0)",
    "P0_2_NoChgEnd": "Mamba2 + 4-Region w/o ChgEnd (P0-2)",
    "FS2_PA": "Mamba2 + PA-PhaseAttn (FS2 ref)",
    "G2": "Mamba2 + MeanPool (G2)",
    "G7": "Pointwise MLP + 4-Region (G7)",
    "P0_3_MLP_MeanPool": "Pointwise MLP + MeanPool (P0-3)",
}
STATIC_PARAM_META: Dict[str, Tuple[int, int, int]] = {
    # (train_params, infer_params, backbone_params)
    "A0": (176042, 170788, 56432),
    "FS2_PA": (178350, 173096, 56432),
    "G2": (192618, 187364, 56432),
    "G7": (175980, 170726, 56370),
}


class BoundarySynergyNet(nn.Module):
    """Exact controlled implementation of P0_2_NoChgEnd and P0_3_MLP_MeanPool."""

    def __init__(self, variant: str, dropout: float = 0.1) -> None:
        super().__init__()
        if variant not in NEW_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}, expected one of {NEW_VARIANTS}")
        self.variant = variant
        self.use_aux = True

        # 1. Shared Point Projection + Single-Cycle Backbone
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        if variant == "P0_2_NoChgEnd":
            self.cycle_backbone: nn.Module = Mamba2CycleBackbone(d_model=D_MODEL, use_phys_time=False)
            self.global_readout_proj: Optional[nn.Module] = None
            cyc_in_dim = 4 * D_MODEL + 4  # 260 (exact A0)
        else:
            # P0_3_MLP_MeanPool: exact G7 backbone (56,370) + exact G2 readout (64->256+LN, no region flags)
            self.cycle_backbone = PointwiseMLPCycleBackbone(d_model=D_MODEL, hidden_dim=217, dropout=dropout)
            self.global_readout_proj = nn.Sequential(
                nn.Linear(D_MODEL, 4 * D_MODEL),
                nn.LayerNorm(4 * D_MODEL),
            )
            cyc_in_dim = 4 * D_MODEL  # 256 (exact G2)

        # 2. Per-Cycle Fusion
        self.cyc_fuse = nn.Sequential(
            nn.Linear(cyc_in_dim, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 3. Macro Condition-State Encoder (exact 17d: 13 static + 4 anchor)
        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO_LITE, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )

        # 4. Cross-Cycle 4-Stats Aggregation (480 -> 96) + 36-Knot Anchored B3 Head
        self.agg_proj = nn.Sequential(
            nn.Linear(4 * D_CYC_OUT + D_CYC_OUT, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.b3_head = nn.Linear(D_CYC_OUT, K_KNOTS)
        with torch.no_grad():
            nn.init.normal_(self.b3_head.weight, std=1e-3)
            self.b3_head.bias.zero_()

        # 5. Train-Only Zero-Shortcut Pure-Excitation RC Physical Overpotential Aux Head
        self.aux_r_head = nn.Sequential(
            nn.Linear(4 * D_MODEL, 16),
            nn.GELU(),
            nn.Linear(16, 5),
        )
        self.aux_eps_head = nn.Sequential(
            nn.Linear(D_MODEL, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        with torch.no_grad():
            self.aux_r_head[-1].bias.fill_(-2.0)
            nn.init.zeros_(self.aux_eps_head[-1].weight)
            nn.init.zeros_(self.aux_eps_head[-1].bias)

    @staticmethod
    def _readout_4_regions_no_chgend(
        h: torch.Tensor,        # [N, L, 64]
        step_id: torch.Tensor,  # [N, L] uint8 (0=chg, 1=rest, 2=dis, 3=pad)
        z_raw: torch.Tensor,    # [N, L] float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact A0 Regions 1, 3, 4; ONLY Region 2 replaced by rest masked mean (fallback chg+rest mean)."""
        N, L, _ = h.shape
        dt = h.dtype
        pos = torch.arange(L, device=h.device).unsqueeze(0).expand(N, L)

        def _masked_mean(msk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            cnt = msk.sum(dim=1, keepdim=True)
            has = (cnt > 0).to(dt)
            denom = cnt.clamp_min(1).to(dt)
            mean_v = (h * msk.to(dt).unsqueeze(-1)).sum(dim=1) / denom
            return torch.where(has > 0, mean_v, 0.0), has.squeeze(-1)

        # Region 1: Charge mean (step == 0) — bit-identical to A0
        m_chg = step_id == 0
        r1, f1 = _masked_mean(m_chg)

        # Region 2 (P0-2): Rest masked mean (step == 1); if no rest in cycle (e.g. HUST), fallback to chg+rest mean (step in {0, 1})
        m_rest = step_id == 1
        m_cr = (step_id == 0) | (step_id == 1)
        r_rest, has_rest = _masked_mean(m_rest)
        r_cr, f2 = _masked_mean(m_cr)
        r2 = torch.where(has_rest.unsqueeze(-1) > 0, r_rest, r_cr)

        # Region 3: Discharge mean (step == 2) — bit-identical to A0
        m_dis = step_id == 2
        r3, f3 = _masked_mean(m_dis)

        # Region 4: Discharge final 20% tail (step==2 & z<=0.20, fallback last step==2) — bit-identical to A0
        m_tail = m_dis & (z_raw <= 0.20 + 1e-6)
        cnt_tail = m_tail.sum(dim=1, keepdim=True)
        has_tail = cnt_tail > 0
        idx_last_dis = torch.where(m_dis, pos, -1).argmax(dim=1).clamp_min(0)
        r_last_dis = h.gather(1, idx_last_dis.view(N, 1, 1).expand(N, 1, D_MODEL)).squeeze(1)
        r_tail_mean = (h * m_tail.to(dt).unsqueeze(-1)).sum(dim=1) / cnt_tail.clamp_min(1).to(dt)
        has_dis = m_dis.any(dim=1)
        r4 = torch.where(has_tail, r_tail_mean, torch.where(has_dis.unsqueeze(-1), r_last_dis, 0.0))
        f4 = has_dis.to(dt)

        feats = torch.cat([r1, r2, r3, r4], dim=-1)  # [N, 256]
        flags = torch.stack([f1, f2, f3, f4], dim=-1)  # [N, 4]
        return feats, flags

    def _readout_cycle(
        self,
        h_seq: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.variant == "P0_2_NoChgEnd":
            return self._readout_4_regions_no_chgend(h_seq, step_id, z_raw)
        # P0_3_MLP_MeanPool: exact G2 masked global mean pool -> Linear(64, 256) + LayerNorm(256)
        assert self.global_readout_proj is not None
        valid_mask = step_id < 3
        m_f = valid_mask.to(h_seq.dtype).unsqueeze(-1)
        cnt = valid_mask.sum(dim=1).clamp_min(1).to(h_seq.dtype).unsqueeze(-1)
        h_mean = (h_seq * m_f).sum(dim=1) / cnt
        r_feats = self.global_readout_proj(h_mean)
        return r_feats, None

    def encode_cycles_packed(
        self,
        pt_in: torch.Tensor,
        dt_sec: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        valid_mask = step_id < 3
        m_f = valid_mask.to(pt_in.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_in * m_f))) * m_f
        h_seq = self.cycle_backbone(h0, valid_mask, dt_sec)
        r_feats, r_flags = self._readout_cycle(h_seq, step_id, z_raw)
        return h_seq, r_feats, r_flags

    def forward_b3_knots(
        self,
        pt_in_full: torch.Tensor,
        dt_sec_full: torch.Tensor,
        step_full: torch.Tensor,
        z_raw_full: torch.Tensor,
        bypass_full: Optional[torch.Tensor],
        cyc_valid: torch.Tensor,
        x_macro: torch.Tensor,
        s_len: torch.Tensor,
    ) -> Tuple[torch.Tensor, None]:
        B, S_max, L, _ = pt_in_full.shape
        cyc_idx = torch.arange(1, S_max + 1, device=pt_in_full.device).unsqueeze(0)
        causal_mask = cyc_valid & (cyc_idx <= s_len.view(B, 1))
        act_b, act_c = torch.nonzero(causal_mask, as_tuple=True)
        assert int(act_b.numel()) > 0, "Empty valid cycles in batch!"

        pt_act = pt_in_full[act_b, act_c]
        dt_act = dt_sec_full[act_b, act_c]
        st_act = step_full[act_b, act_c]
        z_act = z_raw_full[act_b, act_c]

        max_nv = int((st_act < 3).sum(dim=1).max().item())
        L_trim = min(L, max(64, ((max_nv + 63) // 64) * 64))
        pt_act = pt_act[:, :L_trim, :]
        dt_act = dt_act[:, :L_trim]
        st_act = st_act[:, :L_trim]
        z_act = z_act[:, :L_trim]

        _, r_feats, r_flags = self.encode_cycles_packed(pt_act, dt_act, st_act, z_act)
        if r_flags is not None:
            cyc_in = torch.cat([r_feats, r_flags], dim=-1)
        else:
            cyc_in = r_feats
        cyc_lat = self.cyc_fuse(cyc_in)

        grid = torch.zeros((B, S_max, D_CYC_OUT), dtype=cyc_lat.dtype, device=pt_in_full.device)
        grid[act_b, act_c] = cyc_lat

        cm_f = causal_mask.to(cyc_lat.dtype).unsqueeze(-1)
        cnt_tot = causal_mask.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        c_full_mean = (grid * cm_f).sum(dim=1) / cnt_tot

        m_ref = causal_mask & (cyc_idx <= 3)
        cnt_ref = m_ref.sum(dim=1).to(cyc_lat.dtype).unsqueeze(-1)
        sum_ref = (grid * m_ref.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1)
        c_ref = torch.where(cnt_ref > 0, sum_ref / cnt_ref.clamp_min(1.0), c_full_mean)

        last_idx = torch.where(causal_mask, cyc_idx - 1, -1).argmax(dim=1).clamp_min(0)
        c_end = grid.gather(1, last_idx.view(B, 1, 1).expand(B, 1, D_CYC_OUT)).squeeze(1)

        rk = torch.cumsum(causal_mask.to(torch.long), dim=1) - 1
        half_pt = (causal_mask.sum(dim=1, keepdim=True) + 1) // 2
        m_first = causal_mask & (rk < half_pt)
        m_second = causal_mask & (rk >= half_pt)
        c_h1 = (grid * m_first.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_first.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        c_h2 = (grid * m_second.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_second.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
        has_both = (m_first.any(dim=1) & m_second.any(dim=1)).to(cyc_lat.dtype).unsqueeze(-1)
        c_half_diff = (c_h2 - c_h1) * has_both

        h_mac = self.macro_enc(x_macro[:, :D_MACRO_LITE])
        h_fin = self.agg_proj(torch.cat([c_ref, c_end, c_full_mean, c_half_diff, h_mac], dim=-1))
        return self.b3_head(h_fin), None

    def compute_aux_overpotential_loss(
        self,
        pt_act: torch.Tensor,
        dt_act: torch.Tensor,
        st_act: torch.Tensor,
        z_act: torch.Tensor,
        raw_iq_act: torch.Tensor,
        eta_raw_act: torch.Tensor,
        u_valid_act: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        pt_zero_eta = pt_act.clone()
        pt_zero_eta[:, :, 1] = 0.0
        pt_zero_eta[:, :, 13] = 0.0

        h_aux, r_aux, _ = self.encode_cycles_packed(pt_zero_eta, dt_act, st_act, z_act)
        r_raw = self.aux_r_head(r_aux)
        R_coeffs = 0.5 * F.softplus(r_raw)

        eps_k = 0.10 * torch.tanh(self.aux_eps_head(h_aux).squeeze(-1))
        eta_lin = torch.sum(R_coeffs.unsqueeze(1) * raw_iq_act, dim=-1)
        eta_hat = eta_lin + eps_k

        i_raw = raw_iq_act[:, :, 0]
        sup_mask = u_valid_act & ((st_act == 0) | (st_act == 2)) & (i_raw.abs() >= 0.05) & torch.isfinite(eta_raw_act)
        if sup_mask.any():
            diff_mv_scaled = (eta_hat[sup_mask] - eta_raw_act[sup_mask]) / 0.1
            huber = F.huber_loss(diff_mv_scaled, torch.zeros_like(diff_mv_scaled), delta=1.0, reduction="mean")
            eps_reg = 1e-3 * torch.mean(eps_k[sup_mask] ** 2)
            loss_aux = huber + eps_reg
            rmse_v = torch.sqrt(torch.mean((eta_hat[sup_mask] - eta_raw_act[sup_mask]) ** 2)).detach()
        else:
            loss_aux = 0.0 * eta_hat.sum()
            rmse_v = torch.zeros((), device=pt_act.device)

        return {
            "loss_aux": loss_aux,
            "rmse_v": rmse_v,
            "n_sup_pts": sup_mask.sum().detach(),
        }

    def shared_encoder_params(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        params.extend(self.in_proj.parameters())
        params.extend(self.in_norm.parameters())
        params.extend(self.cycle_backbone.parameters())
        if self.global_readout_proj is not None:
            params.extend(self.global_readout_proj.parameters())
        return params

    def backbone_param_count(self) -> int:
        return int(sum(p.numel() for p in self.cycle_backbone.parameters() if p.requires_grad))


def build_boundary_synergy_model(variant: str, seed: int, device: torch.device, dropout: float = 0.1) -> BoundarySynergyNet:
    """Copy exact A0 shared initial weights (+ exact G2 cyc_fuse[:256] slice for P0_3) with deterministic new-module init."""
    ref_a0 = build_variant_from_full_init("ElectroSSM-Lite", seed, torch.device("cpu"), dropout=dropout)
    with isolated_cpu_seed(seed + 2000):
        model = BoundarySynergyNet(variant=variant, dropout=dropout)
    ref_sd = ref_a0.state_dict()
    tgt_sd = model.state_dict()
    new_sd: Dict[str, torch.Tensor] = {}
    for k, v_tgt in tgt_sd.items():
        if k in ref_sd and ref_sd[k].shape == v_tgt.shape:
            new_sd[k] = ref_sd[k].clone()
        elif k == "cyc_fuse.0.weight" and variant == "P0_3_MLP_MeanPool":
            new_sd[k] = ref_sd[k][:, :256].clone()
        else:
            new_sd[k] = v_tgt.clone()
    model.load_state_dict(new_sd, strict=True)
    return model.to(device)


def _resolve_pred_path(base_root: Path, runs_dir: Path, model_key: str, seed: int, va_tag: str) -> Path:
    if model_key == "A0":
        return (
            (base_root / "runs/phase_electrossm_lite" / f"ElectroSSM-Lite_s{seed}_val_{va_tag}.npz")
            if seed in SEEDS_2
            else (base_root / "runs/phase_core_ablation_ii" / f"A0_s{seed}_val_{va_tag}.npz")
        )
    if model_key == "G2":
        return (
            (base_root / "runs/phase_arch_attribution" / f"G2_s{seed}_val_{va_tag}.npz")
            if seed in SEEDS_2
            else (base_root / "runs/phase_arch_attribution_final" / f"G2_s{seed}_val_{va_tag}.npz")
        )
    if model_key == "G7":
        return (
            (base_root / "runs/phase_arch_attribution" / f"G7_s{seed}_val_{va_tag}.npz")
            if seed in SEEDS_2
            else (base_root / "runs/phase_arch_attribution_final" / f"G7_s{seed}_val_{va_tag}.npz")
        )
    if model_key == "FS2_PA":
        return base_root / "runs/phase_fastslow_iso" / f"FS2_PA_s{seed}_val_{va_tag}.npz"
    return runs_dir / f"{model_key}_s{seed}_val_{va_tag}.npz"


def _eval_split(
    model: BoundarySynergyNet,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
    *,
    eval_aux: bool = False,
) -> Tuple[np.ndarray, Optional[float]]:
    model.eval()
    n = sp_dev["x9"].shape[0]
    out = np.zeros((n, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32)
    chunk_ev = 64
    with torch.no_grad():
        for si_i, S in enumerate(PREFIX_GRID):
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
                s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, S)
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
                )
                out[st_i:ed_i, si_i, :] = (kn @ M_B3_dev).cpu().numpy().astype(np.float32)

    aux_rmse_mv: Optional[float] = None
    if eval_aux:
        sq_sum, pts_sum = 0.0, 0
        with torch.no_grad():
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), 3, dtype=torch.long, device=device)
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, PREFIX_LEN)
                act_b, act_c = torch.nonzero(bt["cyc_valid"], as_tuple=True)
                ao = _run_aux_packed(model, bt, act_b, act_c)
                np_c = int(ao["n_sup_pts"].item())
                rv = float(ao["rmse_v"].item())
                if np_c > 0:
                    sq_sum += (rv * rv) * np_c
                    pts_sum += np_c
        if pts_sum > 0:
            aux_rmse_mv = math.sqrt(sq_sum / pts_sum) * 1000.0
    return out, aux_rmse_mv


def _paired_bootstrap_synergy_2x2(
    a0_mat: np.ndarray,   # [5, n] Mamba2 + 4-Region (raw MSE)
    g2_mat: np.ndarray,   # [5, n] Mamba2 + MeanPool (raw MSE)
    g7_mat: np.ndarray,   # [5, n] MLP + 4-Region (raw MSE)
    p3_mat: np.ndarray,   # [5, n] MLP + MeanPool (raw MSE)
    clusters: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Dict[str, Any]]:
    """Compute Fixed-Seed Cluster & Matched Seed x Cluster Joint 10,000-resample Bootstrap 95% CIs for:
       - Delta_Mamba = MSE(G2) - MSE(A0)
       - Delta_MLP   = MSE(P0_3) - MSE(G7)
       - I_syn       = Delta_Mamba - Delta_MLP = (MSE(G2) + MSE(G7) - MSE(A0)) - MSE(P0_3)
         (> 0 means causal Mamba2 + 4-Region boundary readout has positive synergy beyond additive effects!)
    """
    n_s, n_cells = a0_mat.shape
    uniq = np.unique(clusters)
    c_idx = [np.nonzero(clusters == u)[0] for u in uniq]
    n_c = len(uniq)
    c_cnt = np.array([len(ix) for ix in c_idx], dtype=np.float64)

    def _cs(mat: np.ndarray) -> np.ndarray:
        return np.stack([mat[:, ix].sum(axis=1) for ix in c_idx], axis=1)

    cs_a0, cs_g2, cs_g7, cs_p3 = _cs(a0_mat), _cs(g2_mat), _cs(g7_mat), _cs(p3_mat)
    rng = np.random.default_rng(seed)
    cpicks = rng.integers(0, n_c, size=(n_boot, n_c))
    spicks = rng.integers(0, n_s, size=(n_boot, n_s))
    tot_cells = c_cnt[cpicks].sum(axis=1)

    def _boot_means(cs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        bf = cs.mean(axis=0)[cpicks].sum(axis=1) / tot_cells
        bj = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            bj[b] = cs[np.ix_(spicks[b], cpicks[b])].sum() / (tot_cells[b] * float(n_s))
        return bf, bj

    a0_f, a0_j = _boot_means(cs_a0)
    g2_f, g2_j = _boot_means(cs_g2)
    g7_f, g7_j = _boot_means(cs_g7)
    p3_f, p3_j = _boot_means(cs_p3)

    dm_f, dm_j = (g2_f - a0_f) * 1e6, (g2_j - a0_j) * 1e6
    dp_f, dp_j = (p3_f - g7_f) * 1e6, (p3_j - g7_j) * 1e6
    is_f, is_j = dm_f - dp_f, dm_j - dp_j

    a0_s = a0_mat.mean(axis=1) * 1e6
    g2_s = g2_mat.mean(axis=1) * 1e6
    g7_s = g7_mat.mean(axis=1) * 1e6
    p3_s = p3_mat.mean(axis=1) * 1e6
    dm_s = g2_s - a0_s
    dp_s = p3_s - g7_s
    is_s = dm_s - dp_s

    def _pack(name: str, per_s: np.ndarray, bf: np.ndarray, bj: np.ndarray) -> Dict[str, Any]:
        return {
            "effect": name,
            "n_cells": int(n_cells),
            "n_clusters": int(n_c),
            "point_x1e6": round(float(per_s.mean()), 2),
            "sd_across_seeds_x1e6": round(float(np.std(per_s, ddof=1)), 2),
            "per_seed_x1e6": [round(float(x), 2) for x in per_s],
            "positive_seed_count": f"{int(np.sum(per_s > 0.0))}/{n_s}",
            "fixed_ci95_lo_x1e6": round(float(np.percentile(bf, 2.5)), 2),
            "fixed_ci95_hi_x1e6": round(float(np.percentile(bf, 97.5)), 2),
            "fixed_boot_pos_share_pct": round(float(np.mean(bf > 0.0) * 100.0), 2),
            "joint_ci95_lo_x1e6": round(float(np.percentile(bj, 2.5)), 2),
            "joint_ci95_hi_x1e6": round(float(np.percentile(bj, 97.5)), 2),
            "joint_boot_pos_share_pct": round(float(np.mean(bj > 0.0) * 100.0), 2),
        }

    return {
        "Delta_Mamba": _pack("Delta_Mamba (G2 - A0)", dm_s, dm_f, dm_j),
        "Delta_MLP": _pack("Delta_MLP (P0_3 - G7)", dp_s, dp_f, dp_j),
        "I_syn": _pack("I_syn (Delta_Mamba - Delta_MLP)", is_s, is_f, is_j),
    }


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]

    print("\n=== Stage 0: Code Audit + Historical Parity + Structural Isolation Hard Assertions ===", flush=True)

    # 1. Code Audit of A0 4-Region & G2 Global MeanPool
    a0_readout_src = inspect.getsource(IntraMambaNet._readout_4_regions)
    g2_readout_src = inspect.getsource(ArchAttributionNet._readout_cycle)
    assert "m_cr = (step_id == 0) | (step_id == 1)" in a0_readout_src
    assert "idx2 = torch.where(m_cr, pos, -1).argmax(dim=1).clamp_min(0)" in a0_readout_src
    assert "self.global_readout_proj(h_mean)" in g2_readout_src
    g2_proto = ArchAttributionNet("G2")
    g2_tr_p, g2_inf_p = count_train_and_infer_params(g2_proto)
    code_audit = {
        "A0_region1": "step_id == 0 masked mean (Charge mean)",
        "A0_region2": "last token of (step_id == 0 | step_id == 1) via argmax(pos) (End-of-Charge / Rest terminal state)",
        "A0_region3": "step_id == 2 masked mean (Discharge mean)",
        "A0_region4": "step_id == 2 & z_raw <= 0.20 masked mean, fallback last step_id == 2 (Discharge final 20% tail)",
        "G2_readout": "MaskedMeanPool(step_id < 3, dim=64) -> Linear(64, 256) + LayerNorm(256); cyc_fuse 256->144->96 (no 4-region flags)",
        "G2_params": {"train": g2_tr_p, "infer": g2_inf_p},
    }
    print(f"  [AUDIT PASS] Verified A0 Region 1-4 exact code & G2 global_readout_proj ({g2_tr_p}/{g2_inf_p})", flush=True)

    # 2. Historical 5-seed reference parity check
    ref_audit: Dict[str, Any] = {}
    for mk, exp_v in HIST_REFS.items():
        mses = []
        shas = {}
        for sd in SEEDS_5:
            p = _resolve_pred_path(base_root, Path(args.runs_dir), mk, sd, va_tag)
            assert p.exists(), f"Missing ref pred: {p}"
            shas[f"s{sd}"] = _sha256_file(p)
            arr = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            ev = _eval_single_seed(arr, va_sp, anchor_va)
            mses.append(ev["overall"]["cell_change_mse"] * 1e6)
        mv = round(float(np.mean(mses)), 2)
        assert abs(mv - exp_v) <= 0.02, f"{mk} mismatch: {mv} vs {exp_v}"
        ref_audit[mk] = {"verified_5seed_x1e6": mv, "pred_sha256": shas}
        print(f"  [REF PASS] {mk:6s}: 5-seed verified = {mv:.2f} x1e-6", flush=True)

    # 3. Structural Isolation Assertions
    set_strict_fp32_determinism()
    m_a0 = build_variant_from_full_init("ElectroSSM-Lite", 42, device)
    m_p2 = build_boundary_synergy_model("P0_2_NoChgEnd", 42, device)
    m_p3 = build_boundary_synergy_model("P0_3_MLP_MeanPool", 42, device)

    a0_tr_p, a0_inf_p = count_train_and_infer_params(m_a0)
    p2_tr_p, p2_inf_p = count_train_and_infer_params(m_p2)
    p3_tr_p, p3_inf_p = count_train_and_infer_params(m_p3)
    assert p2_tr_p == a0_tr_p and p2_inf_p == a0_inf_p, f"P0_2 params {p2_tr_p}/{p2_inf_p} != A0 {a0_tr_p}/{a0_inf_p}"
    assert m_p3.backbone_param_count() == 56370, f"P0_3 backbone {m_p3.backbone_param_count()} != 56370"

    # (a) P0-2 Region single-point isolation assertion (shared identical random weights with A0)
    m_a0.eval()
    m_p2.eval()
    m_p3.eval()
    rng = torch.Generator(device=device).manual_seed(2026)
    B_syn, L_syn = 6, 128
    nv_syn = torch.tensor([90, 100, 128, 72, 110, 0], device=device)  # Row 5 is ALL-PADDING cycle!
    pos_grid = torch.arange(L_syn, device=device).unsqueeze(0)
    valid_syn = pos_grid < nv_syn.unsqueeze(1)
    # Rows 0..2 have rest (step==1 at 40..49), Rows 3..4 have NO rest (HUST-like), Row 5 is all-padding
    st_with_rest = torch.where(pos_grid < 40, 0, torch.where(pos_grid < 50, 1, 2)).to(torch.uint8)
    st_no_rest = torch.where(pos_grid < 50, 0, 2).to(torch.uint8)
    st_syn = torch.cat([st_with_rest.expand(3, L_syn), st_no_rest.expand(3, L_syn)], dim=0)
    st_syn = torch.where(valid_syn, st_syn, torch.tensor(3, dtype=torch.uint8, device=device))
    z_syn = torch.linspace(1.0, 0.0, L_syn, device=device).unsqueeze(0).expand(B_syn, L_syn).clone()
    pt_syn = torch.randn((B_syn, L_syn, D_POINT_IN), generator=rng, device=device) * 0.5
    dt_syn = torch.where(valid_syn, torch.rand((B_syn, L_syn), generator=rng, device=device) * 100.0, 0.0)

    with torch.no_grad():
        h_a0, rf_a0, fl_a0 = m_a0.encode_cycles_packed(pt_syn[:5], dt_syn[:5], st_syn[:5], z_syn[:5])
        h_p2, rf_p2, fl_p2 = m_p2.encode_cycles_packed(pt_syn[:5], dt_syn[:5], st_syn[:5], z_syn[:5])
    r1_diff = float((rf_a0[:, 0:64] - rf_p2[:, 0:64]).abs().max().item())
    r2_diff = float((rf_a0[:, 64:128] - rf_p2[:, 64:128]).abs().max().item())
    r3_diff = float((rf_a0[:, 128:192] - rf_p2[:, 128:192]).abs().max().item())
    r4_diff = float((rf_a0[:, 192:256] - rf_p2[:, 192:256]).abs().max().item())
    fl_diff = float((fl_a0 - fl_p2).abs().max().item())
    assert r1_diff == 0.0 and r3_diff == 0.0 and r4_diff == 0.0 and fl_diff == 0.0, (
        f"P0-2 leaked outside Region 2: r1={r1_diff}, r3={r3_diff}, r4={r4_diff}, fl={fl_diff}"
    )
    assert r2_diff > 1e-4, f"P0-2 Region 2 did not change: {r2_diff}"
    print(f"  [P0-2 ISOLATION PASS] R1={r1_diff}, R3={r3_diff}, R4={r4_diff}, flags={fl_diff} (all 0.0) | R2_diff={r2_diff:.4f} | params={p2_tr_p}==A0", flush=True)

    # (b) P0-3 MLP_MeanPool pointwise independence (k2 != k1 == 0.0) + All-padding cycle finite (zero NaN/Inf)
    pt_pert = pt_syn.clone()
    k1 = 17
    pt_pert[:5, k1, :] += 50.0
    with torch.no_grad():
        h_p3_a, rf_p3_a, _ = m_p3.encode_cycles_packed(pt_syn, dt_syn, st_syn, z_syn)
        h_p3_b, _, _ = m_p3.encode_cycles_packed(pt_pert, dt_syn, st_syn, z_syn)
    assert torch.isfinite(h_p3_a).all() and torch.isfinite(rf_p3_a).all(), "NaN/Inf on all-padding cycle in P0_3!"
    k_mask = torch.ones((L_syn,), dtype=torch.bool, device=device)
    k_mask[k1] = False
    pw_other_diff = float((h_p3_a[:5, k_mask] - h_p3_b[:5, k_mask]).abs().max().item())
    pw_self_diff = float((h_p3_a[:5, k1] - h_p3_b[:5, k1]).abs().max().item())
    assert pw_other_diff == 0.0 and pw_self_diff > 1e-2, f"P0-3 pointwise violation: other={pw_other_diff}, self={pw_self_diff}"
    print(f"  [P0-3 POINTWISE+ALLPAD PASS] k2!=k1 max_diff={pw_other_diff} | k1 diff={pw_self_diff:.4f} | all_pad finite=True | bb={m_p3.backbone_param_count()}", flush=True)

    # (c) Zero-leak c > S causality at S=10 and S=100 + Right-pad zero pollution + Aux shortcut + 15% grad cap
    ci_c = torch.arange(8, device=device)
    si_c = torch.full((8,), 3, dtype=torch.long, device=device)
    bt_c = _build_batch_tensors(data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], ci_c, si_c, PREFIX_LEN)

    var_checks: Dict[str, Any] = {}
    for var, m in [("P0_2_NoChgEnd", m_p2), ("P0_3_MLP_MeanPool", m_p3)]:
        m.eval()
        causal_res: Dict[str, float] = {}
        for s_idx, S in [(0, 10), (3, 100)]:
            s_v = torch.full((8,), S, dtype=torch.long, device=device)
            mac_s = data["tr_macro_dev"][ci_c, s_idx]
            pt_p = bt_c["pt_in"].clone()
            cv_p = bt_c["cyc_valid"].clone()
            if S < PREFIX_LEN:
                pt_p[:, S:] = 99.0
                cv_p[:, S:] = False
            with torch.no_grad():
                ka, _ = m.forward_b3_knots(bt_c["pt_in"], bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"], bt_c["bypass"], bt_c["cyc_valid"], mac_s, s_v)
                kb, _ = m.forward_b3_knots(pt_p, bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"], bt_c["bypass"], cv_p, mac_s, s_v)
                cd = float((ka - kb).abs().max().item())
            assert cd == 0.0, f"{var} causality failed at S={S}: {cd}"
            causal_res[f"S={S}"] = cd

        # Right-pad pollution check
        pt_syn2 = pt_syn[:5].clone()
        pt_syn2[~valid_syn[:5]] = 999.0
        with torch.no_grad():
            ha, ra, _ = m.encode_cycles_packed(pt_syn[:5], dt_syn[:5], st_syn[:5], z_syn[:5])
            hb, rb, _ = m.encode_cycles_packed(pt_syn2, dt_syn[:5], st_syn[:5], z_syn[:5])
            pad_diff = float(max((ha[valid_syn[:5]] - hb[valid_syn[:5]]).abs().max().item(), (ra - rb).abs().max().item()))
        assert pad_diff < 1e-5

        # Aux zero-eta shortcut + 15% cap check
        bt_10 = {k: (v[:, :10] if v.ndim >= 2 and v.shape[1] == PREFIX_LEN else v) for k, v in bt_c.items()}
        bt_10_p = dict(bt_10)
        pt_ep = bt_10["pt_in"].clone()
        pt_ep[:, :, :, 1] += 100.0
        bt_10_p["pt_in"] = pt_ep
        ab10, ac10 = torch.nonzero(bt_10["cyc_valid"], as_tuple=True)
        with torch.no_grad():
            o1 = _run_aux_packed(m, bt_10, ab10, ac10)
            o2 = _run_aux_packed(m, bt_10_p, ab10, ac10)
            eta_diff = float((o1["loss_aux"] - o2["loss_aux"]).abs().item())
        assert eta_diff == 0.0

        m.train()
        m.zero_grad(set_to_none=True)
        kn, _ = m.forward_b3_knots(bt_c["pt_in"], bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"], bt_c["bypass"], bt_c["cyc_valid"], bt_c["x_macro"], torch.full((8,), 100, dtype=torch.long, device=device))
        _compute_soh_loss(kn, data["gram_dev"], ci_c, si_c).backward()
        enc_p = m.shared_encoder_params()
        g_m = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
        m.zero_grad(set_to_none=True)
        ab, ac = torch.nonzero(bt_c["cyc_valid"], as_tuple=True)
        ao = _run_aux_packed(m, bt_c, ab, ac)
        ao["loss_aux"].backward()
        g_a = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
        nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_m))
        na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_a))
        cap_s = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / max(na, 1e-12))
        eff_r = (cap_s * na) / max(nm, 1e-12)
        assert eff_r <= AUX_GRAD_CAP_RATIO + 1e-6

        tr_p, inf_p = count_train_and_infer_params(m)
        var_checks[var] = {
            "train_params": tr_p,
            "infer_params": inf_p,
            "backbone_params": m.backbone_param_count(),
            "causality_c_gt_S": causal_res,
            "pad_max_diff": pad_diff,
            "aux_eta_shortcut_diff": eta_diff,
            "aux_grad_cap_eff_ratio": round(eff_r, 6),
            "status": "PASS",
        }
        print(f"  [GATE PASS] {var:17s}: params={tr_p}/{inf_p} (bb={m.backbone_param_count()}) | causal={causal_res} | pad={pad_diff:.1e} | eta=0 | cap={eff_r:.4f}", flush=True)

    write_strict_json(out_dir / "precheck.json", {
        "phase": "Phase Boundary-Synergy Precheck",
        "test_accessed": False,
        "code_audit": code_audit,
        "historical_refs": ref_audit,
        "p0_2_region_isolation": {
            "r1_diff": r1_diff,
            "r2_diff": round(r2_diff, 6),
            "r3_diff": r3_diff,
            "r4_diff": r4_diff,
            "flags_diff": fl_diff,
            "params_equal_A0": True,
        },
        "p0_3_pointwise_and_allpad": {
            "k2_neq_k1_max_diff": pw_other_diff,
            "k1_self_diff": round(pw_self_diff, 6),
            "all_pad_cycle_finite": True,
        },
        "variants": var_checks,
        "all_passed": True,
    })
    print(f"[PRECHECK_ALL_PASS] Saved {out_dir / 'precheck.json'}", flush=True)


def run_train(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    variant = args.variant
    sd = int(args.only_seed)
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    va_tag = data["va_tag"]
    pred_p = runs_dir / f"{variant}_s{sd}_val_{va_tag}.npz"
    ckpt_p = runs_dir / f"{variant}_s{sd}_ckpt.pt"
    log_p = runs_dir / f"{variant}_s{sd}_train_log.json"

    if args.skip_existing and pred_p.exists() and ckpt_p.exists():
        print(f"[SKIP] {variant} s={sd} already exists: {pred_p}", flush=True)
        return

    set_strict_fp32_determinism()
    model = build_boundary_synergy_model(variant, seed=sd, device=device)
    tr_p, inf_p = count_train_and_infer_params(model)
    bb_p = model.backbone_param_count()
    opt = torch.optim.AdamW(_build_param_groups_safe(model), lr=LR)  # type: ignore[arg-type]

    n_tr = data["tr_dev"]["x9"].shape[0]
    n_pairs = n_tr * len(PREFIX_GRID)
    steps_per_ep = (n_pairs + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = EPOCHS * steps_per_ep
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cos_v = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        return (ETA_MIN / LR) + (1.0 - (ETA_MIN / LR)) * cos_v

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    enc_params = model.shared_encoder_params()
    enc_ids = {id(p) for p in enc_params}

    all_ci = np.repeat(np.arange(n_tr, dtype=np.int64), len(PREFIX_GRID))
    all_si = np.tile(np.arange(len(PREFIX_GRID), dtype=np.int64), n_tr)
    rng = np.random.default_rng(sd + 1000)

    print(f"\n[TRAIN START] {variant} s={sd} | params={tr_p}/{inf_p} (bb={bb_p}) | epochs={EPOCHS} | steps={total_steps}", flush=True)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    ep_logs: List[Dict[str, Any]] = []
    step = 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = rng.permutation(n_pairs)
        soh_losses, aux_rmses = [], []

        for st_b in range(0, n_pairs, BATCH_SIZE):
            idx = perm[st_b : st_b + BATCH_SIZE]
            ci_t = torch.from_numpy(all_ci[idx]).to(device=device, dtype=torch.long)
            si_t = torch.from_numpy(all_si[idx]).to(device=device, dtype=torch.long)
            s_len_t = torch.tensor([PREFIX_GRID[int(x)] for x in all_si[idx]], device=device, dtype=torch.long)
            s_max_b = int(s_len_t.max().item())

            bt = _build_batch_tensors(data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], ci_t, si_t, s_max_b)

            opt.zero_grad(set_to_none=True)
            kn, _ = model.forward_b3_knots(
                bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len_t,
            )
            loss_soh = _compute_soh_loss(kn, data["gram_dev"], ci_t, si_t)
            loss_soh.backward()

            g_main_enc = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
            g_main_other = {
                id(p): p.grad.detach().clone()
                for p in model.parameters()
                if (id(p) not in enc_ids) and (p.grad is not None)
            }

            opt.zero_grad(set_to_none=True)
            cyc_idx_b = torch.arange(1, s_max_b + 1, device=device).unsqueeze(0)
            causal_m = bt["cyc_valid"] & (cyc_idx_b <= s_len_t.view(-1, 1))
            act_b, act_c = torch.nonzero(causal_m, as_tuple=True)
            ao = _run_aux_packed(model, bt, act_b, act_c)
            ao["loss_aux"].backward()

            g_aux_enc = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
            nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main_enc))
            na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux_enc))
            cap_s = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / max(na, 1e-12))

            for p, gm, ga in zip(enc_params, g_main_enc, g_aux_enc):
                p.grad = gm + cap_s * ga
            for p in model.parameters():
                if id(p) in g_main_other:
                    p.grad = g_main_other[id(p)] if p.grad is None else (p.grad + g_main_other[id(p)])

            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()
            step += 1

            soh_losses.append(float(loss_soh.item()))
            aux_rmses.append(float(ao["rmse_v"].item()) * 1000.0)

        if ep in (1, 20, 40, 60):
            ep_logs.append({
                "epoch": ep,
                "step": step,
                "mean_soh_loss": round(float(np.mean(soh_losses)), 7),
                "mean_aux_rmse_mv": round(float(np.mean(aux_rmses)), 3),
            })
            print(f"  [{variant} s={sd}] ep={ep:2d}/{EPOCHS} | soh={np.mean(soh_losses):.6f} | aux={np.mean(aux_rmses):.2f}mV | {time.time()-t0:.1f}s", flush=True)

    elapsed = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    val_pred, val_aux_mv = _eval_split(
        model, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device, eval_aux=True
    )
    ev = _eval_single_seed(val_pred, data["va_sp"], data["anchor_va"])
    ov = ev["overall"]
    mds = summarize_dataset_equal(ev)["macro_ds_cell_chg_mse"] * 1e6

    torch.save({
        "variant": variant,
        "seed": sd,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "train_params": tr_p,
        "infer_params": inf_p,
        "backbone_params": bb_p,
        "test_accessed": False,
    }, ckpt_p)
    np.savez_compressed(pred_p, delta_pred=val_pred, test_accessed=np.array([False]))
    write_strict_json(log_p, {
        "variant": variant,
        "seed": sd,
        "train_params": tr_p,
        "infer_params": inf_p,
        "backbone_params": bb_p,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "val_cell_chg_mse_x1e6": round(ov["cell_change_mse"] * 1e6, 2),
        "val_point_mape_pct": round(ov["point_mape_pct"], 4),
        "val_macro_ds_x1e6": round(mds, 2),
        "val_aux_rmse_mv": round(val_aux_mv, 3) if val_aux_mv is not None else None,
        "epoch_logs": ep_logs,
        "test_accessed": False,
    })
    print(
        f"[TRAIN DONE] {variant} s={sd} | VAL CellMSE={ov['cell_change_mse']*1e6:.2f} | "
        f"MAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.2f} | aux={val_aux_mv:.2f}mV | VRAM={peak_mb:.0f}MB | {elapsed:.1f}s",
        flush=True,
    )


def run_evaluate(args: argparse.Namespace, data: Dict[str, Any]) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(args.runs_dir)
    base_root = Path(args.base_root)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ds_va = np.asarray(va_sp["dataset"], dtype=object)
    ac_va = va_sp["aging_condition_id"].numpy()
    val_domains = sorted(set(str(d) for d in ds_va))

    print("\n=== Stage 2: 5-Seed P0-2 Isolation + 2x2 Boundary Synergy Statistical Evaluation ===", flush=True)
    evals5: Dict[str, Dict[int, Dict[str, Any]]] = {}
    files5: Dict[str, Dict[str, Any]] = {}
    param_meta = dict(STATIC_PARAM_META)

    for mk in ALL_MODELS:
        evals5[mk] = {}
        files5[mk] = {}
        for sd in SEEDS_5:
            p = _resolve_pred_path(base_root, runs_dir, mk, sd, va_tag)
            assert p.exists(), f"Missing pred: {p}"
            arr = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            evals5[mk][sd] = _eval_single_seed(arr, va_sp, anchor_va)
            files5[mk][f"s{sd}"] = {"pred_path": str(p), "pred_sha256": _sha256_file(p)}
            if mk in NEW_VARIANTS:
                lp = runs_dir / f"{mk}_s{sd}_train_log.json"
                if lp.exists():
                    lj = json.loads(lp.read_text(encoding="utf-8"))
                    param_meta[mk] = (int(lj["train_params"]), int(lj["infer_params"]), int(lj["backbone_params"]))

    for mk, exp_v in HIST_REFS.items():
        mv = round(float(np.mean([evals5[mk][sd]["overall"]["cell_change_mse"] * 1e6 for sd in SEEDS_5])), 2)
        assert abs(mv - exp_v) <= 0.02, f"{mk} parity mismatch: {mv} vs {exp_v}"

    mats_raw = {mk: _seed_cell_matrix(evals5[mk], SEEDS_5) for mk in ALL_MODELS}
    mats = {mk: mats_raw[mk][0] * 1e6 for mk in ALL_MODELS}  # [5, 183] in x1e-6
    valid_m = mats_raw["A0"][1] & np.all(np.isfinite(mats["A0"]), axis=0)

    mask_all = valid_m.copy()
    mask_ns6 = valid_m & (ds_va != "Stanford_2")
    mask_st2 = valid_m & (ds_va == "Stanford_2")
    mask_matr = valid_m & (ds_va == "MATR")

    # 1. Summary CSV
    summary_rows: List[Dict[str, Any]] = []
    for mk in ALL_MODELS:
        s_all = mats[mk][:, mask_all].mean(axis=1)
        s_ns6 = mats[mk][:, mask_ns6].mean(axis=1)
        s_st2 = mats[mk][:, mask_st2].mean(axis=1)
        s_matr = mats[mk][:, mask_matr].mean(axis=1)
        mapes = [evals5[mk][sd]["overall"]["point_mape_pct"] for sd in SEEDS_5]
        mdss = [summarize_dataset_equal(evals5[mk][sd])["macro_ds_cell_chg_mse"] * 1e6 for sd in SEEDS_5]
        tr_p, inf_p, bb_p = param_meta[mk]
        summary_rows.append({
            "model": mk,
            "display_name": DISPLAY_NAMES[mk],
            "train_params": tr_p,
            "infer_params": inf_p,
            "backbone_params": bb_p,
            "all7_mean_x1e6": round(float(s_all.mean()), 2),
            "all7_sd_x1e6": round(float(np.std(s_all, ddof=1)), 2),
            "s7": round(float(s_all[0]), 2),
            "s42": round(float(s_all[1]), 2),
            "s123": round(float(s_all[2]), 2),
            "s2024": round(float(s_all[3]), 2),
            "s3407": round(float(s_all[4]), 2),
            "ns6_mean_x1e6": round(float(s_ns6.mean()), 2),
            "ns6_sd_x1e6": round(float(np.std(s_ns6, ddof=1)), 2),
            "st2_mean_x1e6": round(float(s_st2.mean()), 2),
            "st2_sd_x1e6": round(float(np.std(s_st2, ddof=1)), 2),
            "matr_mean_x1e6": round(float(s_matr.mean()), 2),
            "matr_sd_x1e6": round(float(np.std(s_matr, ddof=1)), 2),
            "point_mape_mean_pct": round(float(np.mean(mapes)), 4),
            "macro_ds_mean_x1e6": round(float(np.mean(mdss)), 2),
        })

    # 2. Per-Domain + Per-Prefix CSV
    per_dom_rows: List[Dict[str, Any]] = []
    for d in val_domains + ["NON_STANFORD_6", "ALL_7_DOMAINS"]:
        sm = mask_ns6 if d == "NON_STANFORD_6" else (mask_all if d == "ALL_7_DOMAINS" else (valid_m & (ds_va == d)))
        row: Dict[str, Any] = {"kind": "domain", "slice": d, "n_cells": int(sm.sum())}
        s_a0 = mats["A0"][:, sm].mean(axis=1)
        s_g2 = mats["G2"][:, sm].mean(axis=1)
        s_g7 = mats["G7"][:, sm].mean(axis=1)
        s_p2 = mats["P0_2_NoChgEnd"][:, sm].mean(axis=1)
        s_p3 = mats["P0_3_MLP_MeanPool"][:, sm].mean(axis=1)
        for mk in ALL_MODELS:
            ms = mats[mk][:, sm].mean(axis=1)
            row[f"{mk}_mean"] = round(float(ms.mean()), 2)
            row[f"{mk}_sd"] = round(float(np.std(ms, ddof=1)), 2)
        row["P0_2_minus_A0"] = round(float((s_p2 - s_a0).mean()), 2)
        row["A0_wins_vs_P0_2"] = f"{int(np.sum(s_a0 < s_p2))}/5"
        dm = s_g2 - s_a0
        dp = s_p3 - s_g7
        isyn = dm - dp
        row["Delta_Mamba_G2_minus_A0"] = round(float(dm.mean()), 2)
        row["Delta_MLP_P03_minus_G7"] = round(float(dp.mean()), 2)
        row["I_syn"] = round(float(isyn.mean()), 2)
        row["I_syn_pos_seeds"] = f"{int(np.sum(isyn > 0.0))}/5"
        per_dom_rows.append(row)

    for S in PREFIX_GRID:
        row = {"kind": "prefix", "slice": f"S={S}", "n_cells": int(valid_m.sum())}
        s_map = {mk: np.array([evals5[mk][sd]["by_S"][S]["cell_change_mse"] * 1e6 for sd in SEEDS_5]) for mk in ALL_MODELS}
        for mk in ALL_MODELS:
            row[f"{mk}_mean"] = round(float(s_map[mk].mean()), 2)
            row[f"{mk}_sd"] = round(float(np.std(s_map[mk], ddof=1)), 2)
        row["P0_2_minus_A0"] = round(float((s_map["P0_2_NoChgEnd"] - s_map["A0"]).mean()), 2)
        row["A0_wins_vs_P0_2"] = f"{int(np.sum(s_map['A0'] < s_map['P0_2_NoChgEnd']))}/5"
        dm = s_map["G2"] - s_map["A0"]
        dp = s_map["P0_3_MLP_MeanPool"] - s_map["G7"]
        isyn = dm - dp
        row["Delta_Mamba_G2_minus_A0"] = round(float(dm.mean()), 2)
        row["Delta_MLP_P03_minus_G7"] = round(float(dp.mean()), 2)
        row["I_syn"] = round(float(isyn.mean()), 2)
        row["I_syn_pos_seeds"] = f"{int(np.sum(isyn > 0.0))}/5"
        per_dom_rows.append(row)

    # 3. Bootstrap CSV (Table 1 P0-2 contrasts + Table 2 2x2 Synergy contrasts across 4 key scopes)
    boot_rows: List[Dict[str, Any]] = []
    scopes = [
        ("ALL_7_DOMAINS", mask_all),
        ("STANFORD_2", mask_st2),
        ("NON_STANFORD_6", mask_ns6),
        ("MATR", mask_matr),
    ]
    for sc_nm, sm in scopes:
        # Table 1: P0_2 - A0 and FS2_PA - A0
        for cand, ref in [("P0_2_NoChgEnd", "A0"), ("FS2_PA", "A0")]:
            b = _paired_bootstrap_dual_mode(
                mats_raw[ref][0][:, sm], mats_raw[cand][0][:, sm], ac_va[sm], n_boot=N_BOOT, seed=BOOT_SEED
            )
            c_s = mats[cand][:, sm].mean(axis=1)
            r_s = mats[ref][:, sm].mean(axis=1)
            d_s = c_s - r_s
            boot_rows.append({
                "scope": sc_nm,
                "table_group": "Table1_P0_2_Isolation",
                "effect": f"{cand} - {ref}",
                "n_cells": int(sm.sum()),
                "n_clusters": int(b["n_clusters"]),
                "point_x1e6": round(float(d_s.mean()), 2),
                "sd_across_seeds_x1e6": round(float(np.std(d_s, ddof=1)), 2),
                "rel_pct_of_ref": round(float(d_s.mean() / r_s.mean() * 100.0), 2),
                "per_seed_x1e6": str([round(float(x), 2) for x in d_s]),
                "positive_seed_count": f"{int(np.sum(d_s > 0.0))}/5",
                "fixed_ci95_lo_x1e6": round(float(b["fixed_ci95_diff_lo_x1e6"]), 2),
                "fixed_ci95_hi_x1e6": round(float(b["fixed_ci95_diff_hi_x1e6"]), 2),
                "fixed_boot_pos_share_pct": round(float(b["fixed_boot_cand_worse_share_pct"]), 2),
                "joint_ci95_lo_x1e6": round(float(b["joint_ci95_diff_lo_x1e6"]), 2),
                "joint_ci95_hi_x1e6": round(float(b["joint_ci95_diff_hi_x1e6"]), 2),
                "joint_boot_pos_share_pct": round(float(b["joint_boot_cand_worse_share_pct"]), 2),
            })

        # Table 2: 2x2 Synergy (Delta_Mamba, Delta_MLP, I_syn)
        syn = _paired_bootstrap_synergy_2x2(
            mats_raw["A0"][0][:, sm],
            mats_raw["G2"][0][:, sm],
            mats_raw["G7"][0][:, sm],
            mats_raw["P0_3_MLP_MeanPool"][0][:, sm],
            ac_va[sm],
            n_boot=N_BOOT,
            seed=BOOT_SEED,
        )
        for key in ("Delta_Mamba", "Delta_MLP", "I_syn"):
            d = syn[key]
            boot_rows.append({
                "scope": sc_nm,
                "table_group": "Table2_2x2_Synergy",
                "effect": d["effect"],
                "n_cells": d["n_cells"],
                "n_clusters": d["n_clusters"],
                "point_x1e6": d["point_x1e6"],
                "sd_across_seeds_x1e6": d["sd_across_seeds_x1e6"],
                "rel_pct_of_ref": "",
                "per_seed_x1e6": str(d["per_seed_x1e6"]),
                "positive_seed_count": d["positive_seed_count"],
                "fixed_ci95_lo_x1e6": d["fixed_ci95_lo_x1e6"],
                "fixed_ci95_hi_x1e6": d["fixed_ci95_hi_x1e6"],
                "fixed_boot_pos_share_pct": d["fixed_boot_pos_share_pct"],
                "joint_ci95_lo_x1e6": d["joint_ci95_lo_x1e6"],
                "joint_ci95_hi_x1e6": d["joint_ci95_hi_x1e6"],
                "joint_boot_pos_share_pct": d["joint_boot_pos_share_pct"],
            })

    _write_csv(out_dir / "boundary_synergy_summary.csv", summary_rows)
    _write_csv(out_dir / "boundary_synergy_per_domain.csv", per_dom_rows)
    _write_csv(out_dir / "boundary_synergy_bootstrap.csv", boot_rows)

    write_strict_json(out_dir / "boundary_synergy_receipt.json", {
        "phase": "Phase Boundary-Synergy (P0-2 ChgEnd Isolation + 2x2 Mamba/MLP x 4-Region/MeanPool Synergy)",
        "test_accessed": False,
        "seeds_5": list(SEEDS_5),
        "n_bootstrap": N_BOOT,
        "boot_seed": BOOT_SEED,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "exact_param_counts": {
            mk: {"train_params": param_meta[mk][0], "infer_params": param_meta[mk][1], "backbone_params": param_meta[mk][2]}
            for mk in ALL_MODELS
        },
        "reused_and_new_files": files5,
        "output_csv_sha256": {
            fn: _sha256_file(out_dir / fn)
            for fn in ("boundary_synergy_summary.csv", "boundary_synergy_per_domain.csv", "boundary_synergy_bootstrap.csv")
        },
    })

    print("\n=== Phase Boundary-Synergy 5-Seed Summary (eq_cell_chg_mse x1e-6) ===", flush=True)
    for r in summary_rows:
        print(
            f"  {r['model']:17s} ({r['train_params']:6d}) | ALL7={r['all7_mean_x1e6']:6.2f}+/-{r['all7_sd_x1e6']:5.2f} | "
            f"NS6={r['ns6_mean_x1e6']:6.2f} | ST2={r['st2_mean_x1e6']:7.2f} | MATR={r['matr_mean_x1e6']:6.2f} | "
            f"MAPE={r['point_mape_mean_pct']:.4f}% | MacroDS={r['macro_ds_mean_x1e6']:6.2f}",
            flush=True,
        )
    print(f"[BOUNDARY_SYNERGY_EVAL_DONE] Saved all CSVs & receipt to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Boundary-Synergy Runner")
    ap.add_argument("--mode", type=str, required=True, choices=["precheck", "train", "evaluate"])
    ap.add_argument("--variant", type=str, default="P0_2_NoChgEnd", choices=list(NEW_VARIANTS))
    ap.add_argument("--only-seed", type=int, default=42)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--base-root", type=str, default="/data1/chen_home/phase6_ce_mamba")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_boundary_synergy")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_boundary_synergy")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(f"[ENV] host={socket.gethostname()} | device={device} ({torch.cuda.get_device_name(device.index or 0)}) | mode={args.mode}", flush=True)
    data = _load_common_data(args, device)

    if args.mode == "precheck":
        run_precheck(args, data, device)
    elif args.mode == "train":
        run_train(args, data, device)
    elif args.mode == "evaluate":
        run_evaluate(args, data)


if __name__ == "__main__":
    main()
