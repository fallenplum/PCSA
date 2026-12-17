#!/usr/bin/env python3
"""Phase Synergy-Autopsy: Region-2 2x2 (P0-4) + Zero-Train Order Probe + Stanford_2 Mechanism Audit.

Strict Protocol & Redlines:
  - Test_171 strictly sealed (test_accessed = False).
  - Read-only reuse of historical 5-seed A0, P0_2_NoChgEnd, G2, G7, P0_3_MLP_MeanPool, A8, M1 (SHA256 verified).
  - Module 1: Train ONLY P0_4_MLP_NoChgEnd (5 seeds {7, 42, 123, 2024, 3407}) — exact G7 56,370-param Pointwise MLP
              backbone + exact P0_2_NoChgEnd Region-2 replacement (rest masked mean, fallback chg+rest mean, 175,980 params).
              Computes Region-2 isolated 2x2 (A0, P0_2, G7, P0_4) with Fixed & Joint 10,000-resample Cluster Bootstrap.
  - Module 2: Zero-training boundary-preserving interior sequence reversal/permutation probe on 5-seed A0, G7, A8, M1.
              Strictly locks Region-2 index k_r2 and Region-4 index k_r4 (and preserves full-row z_raw multiset for r4),
              asserting max|diff| < 1e-4 on pointwise models G7 and M1 across all conditions.
  - Module 3: Zero-training 7-domain physical protocol profile, frozen A0 vs G7 latent accumulation differentiation
              (cos(r2, r1), L2 ratio, cross-cycle drift SNR at k_r2), and Stanford_2 per-cell 41-cell synergy concentration.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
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
    build_arch_attribution_model,
    count_train_and_infer_params,
)
from scripts.phase_arch_attribution.run_arch_attribution import _build_param_groups_safe
from scripts.phase_arch_attribution_final.run_arch_attribution_final import (
    SEEDS_2,
    _seed_cell_matrix,
)
from scripts.phase_boundary_synergy.run_boundary_synergy import (
    BoundarySynergyNet,
    _paired_bootstrap_synergy_2x2,
)
from scripts.phase_core_ablation_ii.core_ablation_ii_models import build_ca2_model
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
from scripts.phase_rc_mamba_sub.run_rc_mamba_sub import PointwiseMLPNoRCNet
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

PERM_SEEDS: Tuple[int, ...] = (101, 202, 303, 404, 505)
HIST_REFS: Dict[str, float] = {
    "A0": 599.44,
    "P0_2_NoChgEnd": 689.22,
    "G2": 658.83,
    "G7": 642.47,
    "P0_3_MLP_MeanPool": 663.23,
    "A8": 622.72,
    "M1": 656.66,
}


class MLPNoChgEndNet(nn.Module):
    """P0_4_MLP_NoChgEnd: Exact G7 Pointwise MLP (56,370 bb) + exact P0_2_NoChgEnd Region-2 readout (175,980 params)."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.variant = "P0_4_MLP_NoChgEnd"
        self.use_aux = True

        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        self.cycle_backbone = PointwiseMLPCycleBackbone(d_model=D_MODEL, hidden_dim=217, dropout=dropout)

        self.cyc_fuse = nn.Sequential(
            nn.Linear(4 * D_MODEL + 4, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )
        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO_LITE, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )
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

    def encode_cycles_packed(
        self,
        pt_in: torch.Tensor,
        dt_sec: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_mask = step_id < 3
        m_f = valid_mask.to(pt_in.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_in * m_f))) * m_f
        h_seq = self.cycle_backbone(h0, valid_mask, dt_sec)
        r_feats, r_flags = BoundarySynergyNet._readout_4_regions_no_chgend(h_seq, step_id, z_raw)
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
        cyc_lat = self.cyc_fuse(torch.cat([r_feats, r_flags], dim=-1))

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

        return {"loss_aux": loss_aux, "rmse_v": rmse_v, "n_sup_pts": sup_mask.sum().detach()}

    def shared_encoder_params(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        params.extend(self.in_proj.parameters())
        params.extend(self.in_norm.parameters())
        params.extend(self.cycle_backbone.parameters())
        return params

    def backbone_param_count(self) -> int:
        return int(sum(p.numel() for p in self.cycle_backbone.parameters() if p.requires_grad))


def build_p04_model(seed: int, device: torch.device, dropout: float = 0.1) -> MLPNoChgEndNet:
    """Bit-identical initial weights to G7 (shared A0 weights + G7's exact deterministic MLP init)."""
    ref_g7 = build_arch_attribution_model("G7", seed, torch.device("cpu"), dropout=dropout)
    model = MLPNoChgEndNet(dropout=dropout)
    model.load_state_dict(ref_g7.state_dict(), strict=True)
    return model.to(device)


def _resolve_pred_path(base_root: Path, runs_dir: Path, mk: str, sd: int, va_tag: str) -> Path:
    if mk == "A0":
        return (base_root / "runs/phase_electrossm_lite" / f"ElectroSSM-Lite_s{sd}_val_{va_tag}.npz") if sd in SEEDS_2 else (base_root / "runs/phase_core_ablation_ii" / f"A0_s{sd}_val_{va_tag}.npz")
    if mk == "G2":
        return (base_root / "runs/phase_arch_attribution" / f"G2_s{sd}_val_{va_tag}.npz") if sd in SEEDS_2 else (base_root / "runs/phase_arch_attribution_final" / f"G2_s{sd}_val_{va_tag}.npz")
    if mk == "G7":
        return (base_root / "runs/phase_arch_attribution" / f"G7_s{sd}_val_{va_tag}.npz") if sd in SEEDS_2 else (base_root / "runs/phase_arch_attribution_final" / f"G7_s{sd}_val_{va_tag}.npz")
    if mk == "A8":
        return (base_root / "runs/phase_core_ablation_ii" / f"A8_s{sd}_val_{va_tag}.npz") if sd in SEEDS_2 else (base_root / "runs/phase_core_ablation_iii" / f"A8_s{sd}_val_{va_tag}.npz")
    if mk == "M1":
        return base_root / "runs/phase_rc_mamba_sub" / f"M1_s{sd}_val_{va_tag}.npz"
    if mk in ("P0_2_NoChgEnd", "P0_3_MLP_MeanPool"):
        return base_root / "runs/phase_boundary_synergy" / f"{mk}_s{sd}_val_{va_tag}.npz"
    if mk == "P0_4_MLP_NoChgEnd":
        return runs_dir / f"P0_4_MLP_NoChgEnd_s{sd}_val_{va_tag}.npz"
    raise ValueError(mk)


def _resolve_ckpt_path(base_root: Path, mk: str, sd: int) -> Path:
    if mk == "A0":
        return (base_root / "runs/phase_electrossm_lite" / f"ElectroSSM-Lite_s{sd}_ckpt.pt") if sd in SEEDS_2 else (base_root / "runs/phase_core_ablation_ii" / f"A0_s{sd}_ckpt.pt")
    if mk == "G7":
        return (base_root / "runs/phase_arch_attribution" / f"G7_s{sd}_ckpt.pt") if sd in SEEDS_2 else (base_root / "runs/phase_arch_attribution_final" / f"G7_s{sd}_ckpt.pt")
    if mk == "A8":
        return (base_root / "runs/phase_core_ablation_ii" / f"A8_s{sd}_ckpt.pt") if sd in SEEDS_2 else (base_root / "runs/phase_core_ablation_iii" / f"A8_s{sd}_ckpt.pt")
    if mk == "M1":
        return base_root / "runs/phase_rc_mamba_sub" / f"M1_s{sd}_ckpt.pt"
    raise ValueError(mk)


def _load_frozen_model(base_root: Path, mk: str, sd: int, device: torch.device) -> nn.Module:
    ckpt_p = _resolve_ckpt_path(base_root, mk, sd)
    assert ckpt_p.exists(), f"Missing ckpt: {ckpt_p}"
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if mk == "A0":
        m: nn.Module = ElectroSSMLiteNet("ElectroSSM-Lite")
    elif mk == "G7":
        m = ArchAttributionNet("G7")
    elif mk == "A8":
        m = build_ca2_model("A8", 42, torch.device("cpu"))
    elif mk == "M1":
        m = PointwiseMLPNoRCNet()
    else:
        raise ValueError(mk)
    m.load_state_dict(ckpt["state_dict"], strict=True)
    m.to(device).eval()
    return m


def _build_perturbed_val_split(
    ev_cpu: Dict[str, torch.Tensor],
    cond: str,
    perm_seed: int,
) -> Dict[str, torch.Tensor]:
    """Boundary-preserving interior sequence perturbation on VAL_183.

    Strictly locks:
      - k_r2 = last token of (step == 0 | step == 1)
      - k_r4 = last token of (step == 2)
    Permutes/reverses FULL token rows (x9, dt_sec) together within the target step segment so that:
      - r1 (chg mean), r2 (locked k_r2), r3 (dis mean), and r4 (dis tail z_raw<=0.20 & locked k_r4)
        have mathematically IDENTICAL token multisets / boundary values for pointwise models G7 and M1!
    """
    if cond == "orig":
        return ev_cpu
    x9 = ev_cpu["x9"].clone().numpy()       # [N, 100, 192, 9] (col 2 is z_raw!)
    dt = ev_cpu["dt_sec"].clone().numpy()   # [N, 100, 192]
    st = ev_cpu["step_id"].numpy()          # [N, 100, 192]
    cv = ev_cpu["cyc_valid"].numpy()        # [N, 100]
    rng = np.random.default_rng(perm_seed)
    N, S_max, _ = st.shape

    for b in range(N):
        for c in range(S_max):
            if not cv[b, c]:
                continue
            s_row = st[b, c]
            cr_idx = np.nonzero((s_row == 0) | (s_row == 1))[0]
            k_r2 = int(cr_idx[-1]) if len(cr_idx) > 0 else -1
            dis_idx = np.nonzero(s_row == 2)[0]
            k_r4 = int(dis_idx[-1]) if len(dis_idx) > 0 else -1

            if cond in ("rev_chg", "perm_chg", "perm_both"):
                chg_int = np.nonzero(s_row == 0)[0]
                if k_r2 >= 0:
                    chg_int = chg_int[chg_int != k_r2]
                if len(chg_int) > 1:
                    new_ord = chg_int[::-1] if cond == "rev_chg" else rng.permutation(chg_int)
                    x9[b, c, chg_int] = x9[b, c, new_ord]
                    dt[b, c, chg_int] = dt[b, c, new_ord]

            if cond in ("perm_dis", "perm_both"):
                dis_int = dis_idx[dis_idx != k_r4] if k_r4 >= 0 else dis_idx
                if len(dis_int) > 1:
                    new_ord = rng.permutation(dis_int)
                    x9[b, c, dis_int] = x9[b, c, new_ord]
                    dt[b, c, dis_int] = dt[b, c, new_ord]

            if cond == "perm_rest":
                rest_int = np.nonzero(s_row == 1)[0]
                if k_r2 >= 0:
                    rest_int = rest_int[rest_int != k_r2]
                if len(rest_int) > 1:
                    new_ord = rng.permutation(rest_int)
                    x9[b, c, rest_int] = x9[b, c, new_ord]
                    dt[b, c, rest_int] = dt[b, c, new_ord]

    out = dict(ev_cpu)
    out["x9"] = torch.from_numpy(x9)
    out["dt_sec"] = torch.from_numpy(dt)
    return out


def _eval_model_on_split(
    model: nn.Module,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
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
    return out


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]

    print("\n=== Stage 0: Historical Parity + P0_4_MLP_NoChgEnd Structural Isolation Hard Assertions ===", flush=True)
    ref_audit: Dict[str, Any] = {}
    for mk, exp_v in HIST_REFS.items():
        mses = []
        for sd in SEEDS_5:
            p = _resolve_pred_path(base_root, Path(args.runs_dir), mk, sd, va_tag)
            assert p.exists(), f"Missing historical pred: {p}"
            arr = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            ev = _eval_single_seed(arr, va_sp, anchor_va)
            mses.append(ev["overall"]["cell_change_mse"] * 1e6)
        mv = round(float(np.mean(mses)), 2)
        assert abs(mv - exp_v) <= 0.02, f"{mk} mismatch: {mv} vs {exp_v}"
        ref_audit[mk] = mv
        print(f"  [REF PASS] {mk:17s}: 5-seed verified = {mv:.2f} x1e-6", flush=True)

    set_strict_fp32_determinism()
    m_g7 = build_arch_attribution_model("G7", 42, device)
    m_p4 = build_p04_model(42, device)
    g7_tr, g7_inf = count_train_and_infer_params(m_g7)
    p4_tr, p4_inf = count_train_and_infer_params(m_p4)
    assert p4_tr == g7_tr and p4_inf == g7_inf and m_p4.backbone_param_count() == 56370

    # Assertion 1 & 3: Pointwise k2 != k1 == 0.0 AND Region 1/3/4 == 0.0 vs G7 (only R2 differs)
    m_g7.eval()
    m_p4.eval()
    rng = torch.Generator(device=device).manual_seed(2026)
    B_syn, L_syn = 6, 128
    nv_syn = torch.tensor([90, 100, 128, 72, 110, 0], device=device)
    pos_grid = torch.arange(L_syn, device=device).unsqueeze(0)
    valid_syn = pos_grid < nv_syn.unsqueeze(1)
    st_with_rest = torch.where(pos_grid < 40, 0, torch.where(pos_grid < 50, 1, 2)).to(torch.uint8)
    st_no_rest = torch.where(pos_grid < 50, 0, 2).to(torch.uint8)
    st_syn = torch.cat([st_with_rest.expand(3, L_syn), st_no_rest.expand(3, L_syn)], dim=0)
    st_syn = torch.where(valid_syn, st_syn, torch.tensor(3, dtype=torch.uint8, device=device))
    z_syn = torch.linspace(1.0, 0.0, L_syn, device=device).unsqueeze(0).expand(B_syn, L_syn).clone()
    pt_syn = torch.randn((B_syn, L_syn, D_POINT_IN), generator=rng, device=device) * 0.5
    dt_syn = torch.where(valid_syn, torch.rand((B_syn, L_syn), generator=rng, device=device) * 100.0, 0.0)

    with torch.no_grad():
        _, rf_g7, fl_g7 = m_g7.encode_cycles_packed(pt_syn[:5], dt_syn[:5], st_syn[:5], z_syn[:5])
        h_p4_a, rf_p4, fl_p4 = m_p4.encode_cycles_packed(pt_syn[:5], dt_syn[:5], st_syn[:5], z_syn[:5])
        h_allpad, rf_allpad, _ = m_p4.encode_cycles_packed(pt_syn, dt_syn, st_syn, z_syn)
    assert torch.isfinite(h_allpad).all() and torch.isfinite(rf_allpad).all()

    r1_diff = float((rf_g7[:, 0:64] - rf_p4[:, 0:64]).abs().max().item())
    r2_diff = float((rf_g7[:, 64:128] - rf_p4[:, 64:128]).abs().max().item())
    r3_diff = float((rf_g7[:, 128:192] - rf_p4[:, 128:192]).abs().max().item())
    r4_diff = float((rf_g7[:, 192:256] - rf_p4[:, 192:256]).abs().max().item())
    fl_diff = float((fl_g7 - fl_p4).abs().max().item())
    assert r1_diff == 0.0 and r3_diff == 0.0 and r4_diff == 0.0 and fl_diff == 0.0 and r2_diff > 1e-4

    pt_pert = pt_syn[:5].clone()
    k1 = 17
    pt_pert[:, k1, :] += 50.0
    with torch.no_grad():
        h_p4_b, _, _ = m_p4.encode_cycles_packed(pt_pert, dt_syn[:5], st_syn[:5], z_syn[:5])
    km = torch.ones((L_syn,), dtype=torch.bool, device=device)
    km[k1] = False
    pw_other = float((h_p4_a[:, km] - h_p4_b[:, km]).abs().max().item())
    pw_self = float((h_p4_a[:, k1] - h_p4_b[:, k1]).abs().max().item())
    assert pw_other == 0.0 and pw_self > 1e-2

    # Assertion 2: Prefix causality c > S at S=10 and S=100
    ci_c = torch.arange(8, device=device)
    si_c = torch.full((8,), 3, dtype=torch.long, device=device)
    bt_c = _build_batch_tensors(data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], ci_c, si_c, PREFIX_LEN)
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
            ka, _ = m_p4.forward_b3_knots(bt_c["pt_in"], bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"], bt_c["bypass"], bt_c["cyc_valid"], mac_s, s_v)
            kb, _ = m_p4.forward_b3_knots(pt_p, bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"], bt_c["bypass"], cv_p, mac_s, s_v)
            cd = float((ka - kb).abs().max().item())
        assert cd == 0.0
        causal_res[f"S={S}"] = cd

    write_strict_json(out_dir / "precheck.json", {
        "phase": "Phase Synergy-Autopsy Precheck",
        "test_accessed": False,
        "historical_refs_verified_x1e6": ref_audit,
        "p0_4_assertions": {
            "train_params": p4_tr,
            "infer_params": p4_inf,
            "backbone_params": m_p4.backbone_param_count(),
            "params_equal_G7": True,
            "region_isolation_vs_G7": {"r1": r1_diff, "r2": round(r2_diff, 6), "r3": r3_diff, "r4": r4_diff, "flags": fl_diff},
            "pointwise_k2_neq_k1_max_diff": pw_other,
            "pointwise_k1_self_diff": round(pw_self, 6),
            "all_pad_finite": True,
            "causality_c_gt_S": causal_res,
            "status": "PASS",
        },
        "all_passed": True,
    })
    print(f"  [P0-4 ALL GATES PASS] params={p4_tr}==G7 (bb=56370) | R1/R3/R4/fl=0.0 | R2={r2_diff:.4f} | pw_other=0.0 | causal={causal_res}", flush=True)


def run_train(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    sd = int(args.only_seed)
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    va_tag = data["va_tag"]
    pred_p = runs_dir / f"P0_4_MLP_NoChgEnd_s{sd}_val_{va_tag}.npz"
    ckpt_p = runs_dir / f"P0_4_MLP_NoChgEnd_s{sd}_ckpt.pt"
    log_p = runs_dir / f"P0_4_MLP_NoChgEnd_s{sd}_train_log.json"

    if args.skip_existing and pred_p.exists() and ckpt_p.exists():
        print(f"[SKIP] P0_4_MLP_NoChgEnd s={sd} exists", flush=True)
        return

    set_strict_fp32_determinism()
    model = build_p04_model(seed=sd, device=device)
    tr_p, inf_p = count_train_and_infer_params(model)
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

    print(f"\n[TRAIN START] P0_4_MLP_NoChgEnd s={sd} | params={tr_p}/{inf_p} | epochs={EPOCHS} | steps={total_steps}", flush=True)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device)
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
            g_main_other = {id(p): p.grad.detach().clone() for p in model.parameters() if (id(p) not in enc_ids) and (p.grad is not None)}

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
            print(f"  [P0_4 s={sd}] ep={ep:2d}/{EPOCHS} | soh={np.mean(soh_losses):.6f} | aux={np.mean(aux_rmses):.2f}mV | {time.time()-t0:.1f}s", flush=True)

    elapsed = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    val_pred = _eval_model_on_split(model, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device)
    ev = _eval_single_seed(val_pred, data["va_sp"], data["anchor_va"])
    ov = ev["overall"]
    mds = summarize_dataset_equal(ev)["macro_ds_cell_chg_mse"] * 1e6

    torch.save({
        "variant": "P0_4_MLP_NoChgEnd",
        "seed": sd,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "train_params": tr_p,
        "infer_params": inf_p,
        "backbone_params": 56370,
        "test_accessed": False,
    }, ckpt_p)
    np.savez_compressed(pred_p, delta_pred=val_pred, test_accessed=np.array([False]))
    write_strict_json(log_p, {
        "variant": "P0_4_MLP_NoChgEnd",
        "seed": sd,
        "train_params": tr_p,
        "infer_params": inf_p,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "val_cell_chg_mse_x1e6": round(ov["cell_change_mse"] * 1e6, 2),
        "val_point_mape_pct": round(ov["point_mape_pct"], 4),
        "val_macro_ds_x1e6": round(mds, 2),
        "test_accessed": False,
    })
    print(f"[TRAIN DONE] P0_4_MLP_NoChgEnd s={sd} | VAL CellMSE={ov['cell_change_mse']*1e6:.2f} | MAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.2f} | {elapsed:.1f}s", flush=True)


def run_evaluate(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(args.runs_dir)
    base_root = Path(args.base_root)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ds_va = np.asarray(va_sp["dataset"], dtype=object)
    ac_va = va_sp["aging_condition_id"].numpy()
    val_domains = sorted(set(str(d) for d in ds_va))

    # =========================================================================
    # MODULE 1: Region-2 Isolated 2x2 (A0, P0_2_NoChgEnd, G7, P0_4_MLP_NoChgEnd)
    # =========================================================================
    print("\n=== MODULE 1: Region-2 Isolated 2x2 Synergy Table (A0, P0_2, G7, P0_4) ===", flush=True)
    m1_models = ("A0", "P0_2_NoChgEnd", "G7", "P0_4_MLP_NoChgEnd", "G2", "P0_3_MLP_MeanPool")
    evals5: Dict[str, Dict[int, Dict[str, Any]]] = {}
    files_receipt: Dict[str, Dict[str, Any]] = {}
    for mk in m1_models:
        evals5[mk] = {}
        files_receipt[mk] = {}
        for sd in SEEDS_5:
            p = _resolve_pred_path(base_root, runs_dir, mk, sd, va_tag)
            assert p.exists(), f"Missing pred: {p}"
            arr = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            evals5[mk][sd] = _eval_single_seed(arr, va_sp, anchor_va)
            files_receipt[mk][f"s{sd}"] = {"pred_path": str(p), "pred_sha256": _sha256_file(p)}

    mats_raw = {mk: _seed_cell_matrix(evals5[mk], SEEDS_5) for mk in m1_models}
    mats = {mk: mats_raw[mk][0] * 1e6 for mk in m1_models}
    valid_m = mats_raw["A0"][1] & np.all(np.isfinite(mats["A0"]), axis=0)
    mask_all = valid_m.copy()
    mask_ns6 = valid_m & (ds_va != "Stanford_2")
    mask_st2 = valid_m & (ds_va == "Stanford_2")
    mask_matr = valid_m & (ds_va == "MATR")

    r2_summary_rows: List[Dict[str, Any]] = []
    for mk in ("A0", "P0_2_NoChgEnd", "G7", "P0_4_MLP_NoChgEnd"):
        s_all = mats[mk][:, mask_all].mean(axis=1)
        s_ns6 = mats[mk][:, mask_ns6].mean(axis=1)
        s_st2 = mats[mk][:, mask_st2].mean(axis=1)
        s_matr = mats[mk][:, mask_matr].mean(axis=1)
        mapes = [evals5[mk][sd]["overall"]["point_mape_pct"] for sd in SEEDS_5]
        mdss = [summarize_dataset_equal(evals5[mk][sd])["macro_ds_cell_chg_mse"] * 1e6 for sd in SEEDS_5]
        r2_summary_rows.append({
            "model": mk,
            "all7_mean_x1e6": round(float(s_all.mean()), 2),
            "all7_sd_x1e6": round(float(np.std(s_all, ddof=1)), 2),
            "s7": round(float(s_all[0]), 2), "s42": round(float(s_all[1]), 2), "s123": round(float(s_all[2]), 2),
            "s2024": round(float(s_all[3]), 2), "s3407": round(float(s_all[4]), 2),
            "st2_mean_x1e6": round(float(s_st2.mean()), 2), "st2_sd_x1e6": round(float(np.std(s_st2, ddof=1)), 2),
            "matr_mean_x1e6": round(float(s_matr.mean()), 2), "matr_sd_x1e6": round(float(np.std(s_matr, ddof=1)), 2),
            "ns6_mean_x1e6": round(float(s_ns6.mean()), 2), "ns6_sd_x1e6": round(float(np.std(s_ns6, ddof=1)), 2),
            "point_mape_pct": round(float(np.mean(mapes)), 4),
            "macro_ds_x1e6": round(float(np.mean(mdss)), 2),
        })

    r2_boot_rows: List[Dict[str, Any]] = []
    scope_defs = [
        ("ALL_7_DOMAINS", mask_all),
        ("STANFORD_2", mask_st2),
        ("MATR", mask_matr),
        ("NON_STANFORD_6", mask_ns6),
    ] + [(d, valid_m & (ds_va == d)) for d in val_domains if d not in ("Stanford_2", "MATR")]

    for sc_nm, sm in scope_defs:
        syn = _paired_bootstrap_synergy_2x2(
            mats_raw["A0"][0][:, sm],
            mats_raw["P0_2_NoChgEnd"][0][:, sm],
            mats_raw["G7"][0][:, sm],
            mats_raw["P0_4_MLP_NoChgEnd"][0][:, sm],
            ac_va[sm],
            n_boot=N_BOOT,
            seed=BOOT_SEED,
        )
        rename = {
            "Delta_Mamba": "Delta_Mamba_R2 (P0_2 - A0)",
            "Delta_MLP": "Delta_MLP_R2 (P0_4 - G7)",
            "I_syn": "I_r2 (Delta_Mamba_R2 - Delta_MLP_R2)",
        }
        for key in ("Delta_Mamba", "Delta_MLP", "I_syn"):
            d = syn[key]
            r2_boot_rows.append({
                "scope": sc_nm,
                "effect": rename[key],
                "n_cells": d["n_cells"],
                "n_clusters": d["n_clusters"],
                "point_x1e6": d["point_x1e6"],
                "sd_across_seeds_x1e6": d["sd_across_seeds_x1e6"],
                "per_seed_x1e6": str(d["per_seed_x1e6"]),
                "positive_seed_count": d["positive_seed_count"],
                "fixed_ci95_lo_x1e6": d["fixed_ci95_lo_x1e6"],
                "fixed_ci95_hi_x1e6": d["fixed_ci95_hi_x1e6"],
                "fixed_boot_pos_share_pct": d["fixed_boot_pos_share_pct"],
                "joint_ci95_lo_x1e6": d["joint_ci95_lo_x1e6"],
                "joint_ci95_hi_x1e6": d["joint_ci95_hi_x1e6"],
                "joint_boot_pos_share_pct": d["joint_boot_pos_share_pct"],
            })

    _write_csv(out_dir / "m1_r2_2x2_summary.csv", r2_summary_rows)
    _write_csv(out_dir / "m1_r2_2x2_bootstrap.csv", r2_boot_rows)
    for r in r2_summary_rows:
        print(f"  [M1] {r['model']:17s} | ALL7={r['all7_mean_x1e6']:6.2f} | ST2={r['st2_mean_x1e6']:7.2f} | MATR={r['matr_mean_x1e6']:6.2f} | NS6={r['ns6_mean_x1e6']:6.2f}", flush=True)

    # =========================================================================
    # MODULE 2: Zero-Train Boundary-Preserving Interior Order Probe (A0, G7, A8, M1)
    # =========================================================================
    print("\n=== MODULE 2: Zero-Train Boundary-Preserving Interior Order Probe (A0, G7, A8, M1) ===", flush=True)
    ev_cpu = data["cache"]["ev"]
    # Pre-build perturbed GPU splits once (orig + rev_chg + 5 seeds each of perm_chg, perm_dis, perm_both, perm_rest)
    cond_specs: List[Tuple[str, Tuple[int, ...]]] = [
        ("orig", (0,)),
        ("rev_chg", (0,)),
        ("perm_chg", PERM_SEEDS),
        ("perm_dis", PERM_SEEDS),
        ("perm_both", PERM_SEEDS),
        ("perm_rest", PERM_SEEDS),
    ]
    dev_splits: Dict[Tuple[str, int], Dict[str, torch.Tensor]] = {}
    for cond, p_seeds in cond_specs:
        for ps in p_seeds:
            sp_c = _build_perturbed_val_split(ev_cpu, cond, ps)
            dev_splits[(cond, ps)] = {k: v.to(device) for k, v in sp_c.items()}

    probe_models = ("A0", "G7", "A8", "M1")
    invariance_audit: Dict[str, float] = {}
    m2_rows: List[Dict[str, Any]] = []
    scope_list_m2 = [("ALL_7_DOMAINS", mask_all), ("STANFORD_2", mask_st2), ("MATR", mask_matr), ("NON_STANFORD_6", mask_ns6)] + [
        (d, valid_m & (ds_va == d)) for d in val_domains if d not in ("Stanford_2", "MATR")
    ]

    for mk in probe_models:
        # Store per-seed per-condition cell MSE matrix [5, 183] (averaged across perm seeds for random perms)
        cond_cell_mats: Dict[str, np.ndarray] = {}
        max_inv_diff = 0.0
        for sd_i, sd in enumerate(SEEDS_5):
            model = _load_frozen_model(base_root, mk, sd, device)
            pred_orig = _eval_model_on_split(model, dev_splits[("orig", 0)], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device)
            # Verify exact parity with saved pred
            saved_p = np.load(_resolve_pred_path(base_root, runs_dir, mk, sd, va_tag), allow_pickle=False)["delta_pred"].astype(np.float32)
            assert float(np.max(np.abs(pred_orig - saved_p))) < 1e-4, f"Frozen parity mismatch on {mk} s={sd}"

            for cond, p_seeds in cond_specs:
                perm_vecs = []
                for ps in p_seeds:
                    if cond == "orig":
                        pred_c = pred_orig
                    else:
                        pred_c = _eval_model_on_split(model, dev_splits[(cond, ps)], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device)
                        if mk in ("G7", "M1"):
                            max_inv_diff = max(max_inv_diff, float(np.max(np.abs(pred_c - pred_orig))))
                    ev_c = _eval_single_seed(pred_c, va_sp, anchor_va)
                    perm_vecs.append(np.asarray(ev_c["cell_vec"], dtype=np.float64) * 1e6)
                avg_vec = np.mean(np.stack(perm_vecs, axis=0), axis=0)  # [183]
                cond_cell_mats.setdefault(cond, np.zeros((len(SEEDS_5), len(avg_vec)), dtype=np.float64))[sd_i] = avg_vec
            del model
            torch.cuda.empty_cache()

        if mk in ("G7", "M1"):
            invariance_audit[mk] = max_inv_diff
            assert max_inv_diff < 1e-4, f"Pointwise invariance FAILED for {mk}: max_diff={max_inv_diff}!"
            print(f"  [INVARIANCE PASS] {mk}: max|pred_pert - pred_orig| across ALL conditions = {max_inv_diff:.2e} (<1e-4)", flush=True)

        orig_mat = cond_cell_mats["orig"]
        for sc_nm, sm in scope_list_m2:
            orig_s = orig_mat[:, sm].mean(axis=1)
            orig_m = float(orig_s.mean())
            for cond, _ in cond_specs:
                c_s = cond_cell_mats[cond][:, sm].mean(axis=1)
                c_m = float(c_s.mean())
                dm = c_m - orig_m
                rel = (dm / orig_m * 100.0) if orig_m > 0 else 0.0
                m2_rows.append({
                    "model": mk,
                    "scope": sc_nm,
                    "n_cells": int(sm.sum()),
                    "condition": cond,
                    "mse_mean_x1e6": round(c_m, 2),
                    "mse_sd_x1e6": round(float(np.std(c_s, ddof=1)), 2),
                    "delta_mse_x1e6": round(dm, 2),
                    "rel_increase_pct": round(rel, 2),
                    "worse_seed_count": f"{int(np.sum(c_s > orig_s))}/5",
                })
        print(
            f"  [M2 {mk}] ST2 orig={orig_mat[:, mask_st2].mean():.1f} | "
            f"rev_chg={cond_cell_mats['rev_chg'][:, mask_st2].mean()-orig_mat[:, mask_st2].mean():+.1f} | "
            f"perm_chg={cond_cell_mats['perm_chg'][:, mask_st2].mean()-orig_mat[:, mask_st2].mean():+.1f} | "
            f"perm_dis={cond_cell_mats['perm_dis'][:, mask_st2].mean()-orig_mat[:, mask_st2].mean():+.1f} | "
            f"perm_both={cond_cell_mats['perm_both'][:, mask_st2].mean()-orig_mat[:, mask_st2].mean():+.1f}",
            flush=True,
        )

    _write_csv(out_dir / "m2_order_probe.csv", m2_rows)

    # =========================================================================
    # MODULE 3: Zero-Train "Why ONLY Stanford_2?" Mechanism Audit + 41-Cell Concentration
    # =========================================================================
    print("\n=== MODULE 3: 7-Domain Physical Structure, Latent Differentiation & Stanford_2 41-Cell Synergy Audit ===", flush=True)
    x9_va = ev_cpu["x9"].numpy()        # [183, 100, 192, 9]: 0=i, 1=eta, 2=z, 3=q, 4=u_init, 5..8=q1..q4
    st_va = ev_cpu["step_id"].numpy()   # [183, 100, 192]
    cv_va = ev_cpu["cyc_valid"].numpy() # [183, 100]
    soh_va = va_sp["soh_target"].numpy()
    lv_va = va_sp["soh_label_valid"].numpy().astype(bool)

    # 3.1 Extract frozen A0 & G7 Region 1 (charge mean) and Region 2 (boundary endpoint) latents across 5 seeds on VAL_183 S=100
    lat_stats: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        mk: {d: {"cos_r2_r1": [], "l2_ratio_r2_r1": [], "r2_drift_snr": []} for d in val_domains}
        for mk in ("A0", "G7")
    }
    ci_all = torch.arange(len(ds_va), dtype=torch.long, device=device)
    si_100 = torch.full((len(ds_va),), 3, dtype=torch.long, device=device)
    bt_all = _build_batch_tensors(data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], ci_all, si_100, PREFIX_LEN)
    act_b, act_c = torch.nonzero(bt_all["cyc_valid"], as_tuple=True)
    pt_act = bt_all["pt_in"][act_b, act_c]
    dt_act = bt_all["dt_sec"][act_b, act_c]
    st_act = bt_all["step_id"][act_b, act_c]
    z_act = bt_all["z_raw"][act_b, act_c]
    ab_np, ac_np = act_b.cpu().numpy(), act_c.cpu().numpy()

    for mk in ("A0", "G7"):
        for sd in SEEDS_5:
            model = _load_frozen_model(base_root, mk, sd, device)
            # Chunked encode_cycles_packed to keep VRAM light
            r1_list, r2_list = [], []
            n_act = pt_act.shape[0]
            with torch.no_grad():
                for st_i in range(0, n_act, 512):
                    ed_i = min(n_act, st_i + 512)
                    _, rf, _ = model.encode_cycles_packed(pt_act[st_i:ed_i], dt_act[st_i:ed_i], st_act[st_i:ed_i], z_act[st_i:ed_i])
                    r1_list.append(rf[:, 0:64].cpu().numpy())
                    r2_list.append(rf[:, 64:128].cpu().numpy())
            r1_all = np.concatenate(r1_list, axis=0)  # [N_act, 64]
            r2_all = np.concatenate(r2_list, axis=0)  # [N_act, 64]
            del model
            torch.cuda.empty_cache()

            # Unpack to [183, 100, 64]
            r1_grid = np.zeros((len(ds_va), PREFIX_LEN, 64), dtype=np.float32)
            r2_grid = np.zeros((len(ds_va), PREFIX_LEN, 64), dtype=np.float32)
            r1_grid[ab_np, ac_np] = r1_all
            r2_grid[ab_np, ac_np] = r2_all

            for d in val_domains:
                d_cells = np.nonzero(ds_va == d)[0]
                d_cyc_m = np.isin(ab_np, d_cells)
                a_r1, a_r2 = r1_all[d_cyc_m], r2_all[d_cyc_m]
                n1 = np.linalg.norm(a_r1, axis=-1) + 1e-8
                n2 = np.linalg.norm(a_r2, axis=-1) + 1e-8
                cos_v = float(np.mean(np.sum(a_r1 * a_r2, axis=-1) / (n1 * n2)))
                l2_rat = float(np.mean(np.linalg.norm(a_r2 - a_r1, axis=-1) / n1))

                # Cross-cycle degradation drift SNR at k_r2: ||r2(S) - r2(ref)||_2 / domain_std(r2)
                r2_ref_list, r2_end_list = [], []
                for ci_i in d_cells:
                    vc = np.nonzero(cv_va[ci_i])[0]
                    if len(vc) < 2:
                        continue
                    ref_vc = vc[vc < 3]
                    r2_ref = r2_grid[ci_i, ref_vc].mean(axis=0) if len(ref_vc) > 0 else r2_grid[ci_i, vc[0]]
                    r2_end = r2_grid[ci_i, vc[-1]]
                    r2_ref_list.append(r2_ref)
                    r2_end_list.append(r2_end)
                drift_norms = np.linalg.norm(np.stack(r2_end_list) - np.stack(r2_ref_list), axis=-1)
                dom_std = float(np.sqrt(np.mean(np.sum((a_r2 - a_r2.mean(axis=0, keepdims=True)) ** 2, axis=-1)))) + 1e-8
                snr = float(np.mean(drift_norms) / dom_std)

                lat_stats[mk][d]["cos_r2_r1"].append(cos_v)
                lat_stats[mk][d]["l2_ratio_r2_r1"].append(l2_rat)
                lat_stats[mk][d]["r2_drift_snr"].append(snr)

    # 3.2 Assemble 7-domain physical + latent mechanism table
    mech_rows: List[Dict[str, Any]] = []
    for d in val_domains:
        d_cells = np.nonzero(ds_va == d)[0]
        chg_pts, rest_pts, dis_pts, tot_pts = 0, 0, 0, 0
        n_cyc_d, n_has_rest, n_r2_chg, n_r2_rest = 0, 0, 0, 0
        eta_diffs, rc_diffs = [], []
        for ci_i in d_cells:
            for c in range(PREFIX_LEN):
                if not cv_va[ci_i, c]:
                    continue
                n_cyc_d += 1
                s_row = st_va[ci_i, c]
                m0, m1, m2 = (s_row == 0), (s_row == 1), (s_row == 2)
                chg_pts += int(m0.sum())
                rest_pts += int(m1.sum())
                dis_pts += int(m2.sum())
                tot_pts += int((s_row < 3).sum())
                if m1.any():
                    n_has_rest += 1
                cr = np.nonzero(m0 | m1)[0]
                if len(cr) > 0:
                    kr2 = int(cr[-1])
                    if s_row[kr2] == 0:
                        n_r2_chg += 1
                    else:
                        n_r2_rest += 1
                    if m0.any():
                        eta_chg_m = float(x9_va[ci_i, c, m0, 1].mean())
                        eta_r2 = float(x9_va[ci_i, c, kr2, 1])
                        eta_diffs.append(abs(eta_r2 - eta_chg_m))
                        rc_chg_m = x9_va[ci_i, c, m0, 5:9].mean(axis=0)
                        rc_r2 = x9_va[ci_i, c, kr2, 5:9]
                        rc_diffs.append(float(np.linalg.norm(rc_r2 - rc_chg_m)))

        # Early SOH drop median & IQR across S in {10, 25, 50, 100}
        early_d: Dict[str, str] = {}
        for S in PREFIX_GRID:
            vals = []
            for ci_i in d_cells:
                vc = np.nonzero(lv_va[ci_i, :S])[0]
                if len(vc) >= 2:
                    vals.append(abs(float(soh_va[ci_i, vc[-1]] - soh_va[ci_i, vc[0]])) * 100.0)
            if vals:
                q25, q50, q75 = np.percentile(vals, [25, 50, 75])
                early_d[f"early_soh_S{S}_med_iqr_pct"] = f"{q50:.2f} ({q75-q25:.2f})"
            else:
                early_d[f"early_soh_S{S}_med_iqr_pct"] = "N/A"

        # 2x2 synergy summary on this domain
        sm_d = valid_m & (ds_va == d)
        i_syn_d = float(((mats["G2"][:, sm_d].mean(axis=1) - mats["A0"][:, sm_d].mean(axis=1)) - (mats["P0_3_MLP_MeanPool"][:, sm_d].mean(axis=1) - mats["G7"][:, sm_d].mean(axis=1))).mean())

        mech_rows.append({
            "dataset": d,
            "n_cells": int(len(d_cells)),
            "i_syn_2x2_x1e6": round(i_syn_d, 2),
            "chg_pt_pct": round(chg_pts / max(tot_pts, 1) * 100.0, 1),
            "rest_pt_pct": round(rest_pts / max(tot_pts, 1) * 100.0, 1),
            "dis_pt_pct": round(dis_pts / max(tot_pts, 1) * 100.0, 1),
            "has_rest_cyc_pct": round(n_has_rest / max(n_cyc_d, 1) * 100.0, 1),
            "r2_at_chgend_pct": round(n_r2_chg / max(n_r2_chg + n_r2_rest, 1) * 100.0, 1),
            "r2_at_restend_pct": round(n_r2_rest / max(n_r2_chg + n_r2_rest, 1) * 100.0, 1),
            "abs_vrel_r2_vs_chg_mv": round(float(np.mean(eta_diffs)) * 1000.0, 2) if eta_diffs else 0.0,
            "l2_rc_r2_vs_chg": round(float(np.mean(rc_diffs)), 4) if rc_diffs else 0.0,
            "A0_cos_r2_r1": round(float(np.mean(lat_stats["A0"][d]["cos_r2_r1"])), 4),
            "G7_cos_r2_r1": round(float(np.mean(lat_stats["G7"][d]["cos_r2_r1"])), 4),
            "A0_l2_ratio_r2_r1": round(float(np.mean(lat_stats["A0"][d]["l2_ratio_r2_r1"])), 4),
            "G7_l2_ratio_r2_r1": round(float(np.mean(lat_stats["G7"][d]["l2_ratio_r2_r1"])), 4),
            "A0_r2_drift_snr": round(float(np.mean(lat_stats["A0"][d]["r2_drift_snr"])), 4),
            "G7_r2_drift_snr": round(float(np.mean(lat_stats["G7"][d]["r2_drift_snr"])), 4),
            **early_d,
        })

    _write_csv(out_dir / "stanford2_mechanism_audit.csv", mech_rows)

    # 3.3 Stanford_2 41-Cell Synergy Concentration Table
    st2_idx = np.nonzero(mask_st2)[0]
    eol_va = va_sp["eol"].numpy() if "eol" in va_sp else np.zeros(len(ds_va))
    st2_rows: List[Dict[str, Any]] = []
    for ci_i in st2_idx:
        a0_v = float(mats["A0"][:, ci_i].mean())
        g2_v = float(mats["G2"][:, ci_i].mean())
        g7_v = float(mats["G7"][:, ci_i].mean())
        p3_v = float(mats["P0_3_MLP_MeanPool"][:, ci_i].mean())
        p2_v = float(mats["P0_2_NoChgEnd"][:, ci_i].mean())
        p4_v = float(mats["P0_4_MLP_NoChgEnd"][:, ci_i].mean())
        dm = g2_v - a0_v
        dp = p3_v - g7_v
        isyn = dm - dp
        ir2 = (p2_v - a0_v) - (p4_v - g7_v)
        st2_rows.append({
            "cell_idx": int(ci_i),
            "file_name": str(va_sp["file_name"][ci_i]),
            "aging_condition_id": int(ac_va[ci_i]),
            "eol_cycle": int(eol_va[ci_i]) if np.isfinite(eol_va[ci_i]) else -1,
            "A0_x1e6": round(a0_v, 2),
            "G2_x1e6": round(g2_v, 2),
            "G7_x1e6": round(g7_v, 2),
            "P0_3_x1e6": round(p3_v, 2),
            "Delta_Mamba_x1e6": round(dm, 2),
            "Delta_MLP_x1e6": round(dp, 2),
            "I_syn_cell_x1e6": round(isyn, 2),
            "I_r2_cell_x1e6": round(ir2, 2),
        })
    st2_rows.sort(key=lambda r: r["I_syn_cell_x1e6"], reverse=True)
    _write_csv(out_dir / "stanford2_per_cell_synergy.csv", st2_rows)

    isyn_vals = np.array([r["I_syn_cell_x1e6"] for r in st2_rows], dtype=np.float64)
    clust_means = []
    for cid in sorted(set(r["aging_condition_id"] for r in st2_rows)):
        clust_means.append(float(np.mean([r["I_syn_cell_x1e6"] for r in st2_rows if r["aging_condition_id"] == cid])))
    st2_conc_summary = {
        "n_cells": int(len(st2_rows)),
        "n_clusters": int(len(clust_means)),
        "mean_I_syn_x1e6": round(float(isyn_vals.mean()), 2),
        "median_I_syn_x1e6": round(float(np.median(isyn_vals)), 2),
        "pos_cell_count": f"{int(np.sum(isyn_vals > 0))}/{len(st2_rows)}",
        "pos_cluster_count": f"{int(np.sum(np.array(clust_means) > 0))}/{len(clust_means)}",
        "mean_excl_top3_x1e6": round(float(isyn_vals[3:].mean()), 2),
        "mean_excl_stanford270_x1e6": round(float(np.mean([r["I_syn_cell_x1e6"] for r in st2_rows if "270" not in r["file_name"]])), 2),
    }
    print(f"  [M3 ST2 CONCENTRATION] {st2_conc_summary}", flush=True)

    write_strict_json(out_dir / "synergy_autopsy_receipt.json", {
        "phase": "Phase Synergy-Autopsy (M1 Region-2 2x2 + M2 Order Probe + M3 Stanford_2 Mechanism Audit)",
        "test_accessed": False,
        "seeds_5": list(SEEDS_5),
        "perm_seeds_5": list(PERM_SEEDS),
        "n_bootstrap": N_BOOT,
        "boot_seed": BOOT_SEED,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "pointwise_invariance_max_diff": invariance_audit,
        "stanford2_synergy_concentration": st2_conc_summary,
        "reused_and_new_files": files_receipt,
        "output_csv_sha256": {
            fn: _sha256_file(out_dir / fn)
            for fn in (
                "m1_r2_2x2_summary.csv",
                "m1_r2_2x2_bootstrap.csv",
                "m2_order_probe.csv",
                "stanford2_mechanism_audit.csv",
                "stanford2_per_cell_synergy.csv",
            )
        },
    })
    print(f"[SYNERGY_AUTOPSY_EVAL_DONE] Saved all CSVs & receipt to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Synergy-Autopsy Runner")
    ap.add_argument("--mode", type=str, required=True, choices=["precheck", "train", "evaluate"])
    ap.add_argument("--only-seed", type=int, default=42)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--base-root", type=str, default="/data1/chen_home/phase6_ce_mamba")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_synergy_autopsy")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_synergy_autopsy")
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
        run_evaluate(args, data, device)


if __name__ == "__main__":
    main()
