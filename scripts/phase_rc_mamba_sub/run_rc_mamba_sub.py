#!/usr/bin/env python3
"""Phase RC-Mamba-Substitution: 2x2 Physical Memory (RC+Aux) x Dynamic Memory (Mamba2 vs Pointwise MLP) (5 Seeds).

Strict Protocol & Redlines:
  - Test_171 strictly sealed (test_accessed = False).
  - ZERO modifications and ZERO retraining of historical A0, A8, G7 (all 5 seeds read-only reused with SHA256 check).
  - Trains ONLY M1 (Pointwise MLP w/o RC & Aux) on seeds {7, 42, 123, 2024, 3407}, mirroring A8's exact RC-channel
    zeroing (pt_in[:, :, 5:9] = 0.0) and aux disabling (use_aux = False) on top of G7's exact 56,370-param pointwise MLP.
  - Computes 2x2 substitution tables (ALL_7_DOMAINS, NON_STANFORD_6, STANFORD_2, per-domain 7 domains, per-prefix S)
    with BOTH Fixed-Seed Cluster Bootstrap AND Matched Seed x Cluster Joint Bootstrap (10,000 resamples, 95% CI).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
)
from scripts.phase_intramamba.run_phase_intramamba import (
    _build_batch_tensors,
    _compute_soh_loss,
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

RC_CHANNEL_SLICE = slice(5, 9)  # Exact A8/A2 4-scale RC polarization channels [q1, q2, q3, q4] in 14-d pt_in
MODELS_2X2: Tuple[str, ...] = ("A0", "G7", "A8", "M1")
HIST_REFS_5SEED: Dict[str, float] = {
    "A0": 599.44,
    "A8": 622.72,
    "G7": 642.47,
}
META_2X2: Dict[str, Dict[str, Any]] = {
    "A0": {"display_name": "Mamba2 w/ RC+Aux (A0)", "encoder": "Mamba2", "phys_prior": "w/ RC+Aux", "total_params": 176042, "infer_params": 170788, "backbone_params": 56432},
    "G7": {"display_name": "Pointwise MLP w/ RC+Aux (G7)", "encoder": "Pointwise MLP", "phys_prior": "w/ RC+Aux", "total_params": 175980, "infer_params": 170726, "backbone_params": 56370},
    "A8": {"display_name": "Mamba2 w/o RC+Aux (A8)", "encoder": "Mamba2", "phys_prior": "w/o RC+Aux", "total_params": 170788, "infer_params": 170788, "backbone_params": 56432},
    "M1": {"display_name": "Pointwise MLP w/o RC+Aux (M1)", "encoder": "Pointwise MLP", "phys_prior": "w/o RC+Aux", "total_params": 170726, "infer_params": 170726, "backbone_params": 56370},
}


class PointwiseMLPNoRCNet(nn.Module):
    """M1: Pointwise MLP w/o RC & Aux — exact mirror of A8's RC masking/no-aux on top of G7's 56,370-param MLP."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.variant = "M1"
        self.use_aux = False
        self.mask_rc_input = True
        self.use_anchoring = True

        # Exact same 14-d point projection as A8/G7 (RC channels 5:9 strictly zeroed before projection)
        self.in_proj = nn.Linear(D_POINT_IN, D_MODEL)
        self.in_norm = nn.LayerNorm(D_MODEL)
        self.cycle_backbone = PointwiseMLPCycleBackbone(d_model=D_MODEL, hidden_dim=217, dropout=dropout)

        # Exact same 4-region readout -> cyc_fuse (260 -> 144 -> 96)
        self.cyc_fuse = nn.Sequential(
            nn.Linear(4 * D_MODEL + 4, 144),
            nn.LayerNorm(144),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(144, D_CYC_OUT),
            nn.LayerNorm(D_CYC_OUT),
        )

        # Exact same 17-d macro encoder (13 static + 4 anchor)
        self.macro_enc = nn.Sequential(
            nn.Linear(D_MACRO_LITE, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
            nn.Linear(D_CYC_OUT, D_CYC_OUT),
            nn.GELU(),
            nn.LayerNorm(D_CYC_OUT),
        )

        # Exact same cross-cycle 4-stats aggregation (480 -> 96) + 36-knot B3 anchored head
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

        self.aux_r_head = None
        self.aux_eps_head = None

    @staticmethod
    def _mask_rc_channels(pt_in: torch.Tensor) -> torch.Tensor:
        """Exact A8 RC masking: zero standardized 4-scale RC polarization channels [5:9]."""
        out = pt_in.clone()
        out[..., RC_CHANNEL_SLICE] = 0.0
        return out

    def encode_cycles_packed(
        self,
        pt_in: torch.Tensor,
        dt_sec: torch.Tensor,
        step_id: torch.Tensor,
        z_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pt_use = self._mask_rc_channels(pt_in)
        valid_mask = step_id < 3
        m_f = valid_mask.to(pt_use.dtype).unsqueeze(-1)
        h0 = F.gelu(self.in_norm(self.in_proj(pt_use * m_f))) * m_f
        h_seq = self.cycle_backbone(h0, valid_mask, dt_sec)
        r_feats, r_flags = ElectroSSMLiteNet._readout_4_regions(h_seq, step_id, z_raw)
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

    def backbone_param_count(self) -> int:
        return int(sum(p.numel() for p in self.cycle_backbone.parameters() if p.requires_grad))


def build_m1_model(seed: int, device: torch.device, dropout: float = 0.1) -> PointwiseMLPNoRCNet:
    """Copy exact unmodified A0 shared initial weights + G7's deterministic PointwiseMLP init."""
    ref_a0 = build_variant_from_full_init("ElectroSSM-Lite", seed, torch.device("cpu"), dropout=dropout)
    with isolated_cpu_seed(seed + 2000):
        model = PointwiseMLPNoRCNet(dropout=dropout)
    ref_sd = ref_a0.state_dict()
    tgt_sd = model.state_dict()
    new_sd = {k: (ref_sd[k].clone() if (k in ref_sd and ref_sd[k].shape == v.shape) else v.clone()) for k, v in tgt_sd.items()}
    model.load_state_dict(new_sd, strict=True)
    return model.to(device)


def _resolve_2x2_pred_path(base_root: Path, m1_runs_dir: Path, model_key: str, seed: int, va_tag: str) -> Path:
    if model_key == "A0":
        return (base_root / "runs/phase_electrossm_lite" / f"ElectroSSM-Lite_s{seed}_val_{va_tag}.npz") if seed in SEEDS_2 else (base_root / "runs/phase_core_ablation_ii" / f"A0_s{seed}_val_{va_tag}.npz")
    if model_key == "A8":
        return (base_root / "runs/phase_core_ablation_ii" / f"A8_s{seed}_val_{va_tag}.npz") if seed in SEEDS_2 else (base_root / "runs/phase_core_ablation_iii" / f"A8_s{seed}_val_{va_tag}.npz")
    if model_key == "G7":
        return (base_root / "runs/phase_arch_attribution" / f"G7_s{seed}_val_{va_tag}.npz") if seed in SEEDS_2 else (base_root / "runs/phase_arch_attribution_final" / f"G7_s{seed}_val_{va_tag}.npz")
    if model_key == "M1":
        return m1_runs_dir / f"M1_s{seed}_val_{va_tag}.npz"
    raise ValueError(model_key)


def _eval_m1_split(
    model: PointwiseMLPNoRCNet,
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


def _paired_bootstrap_interaction_2x2(
    a0_mat: np.ndarray,   # [5, n_sub] Mamba + RC
    g7_mat: np.ndarray,   # [5, n_sub] MLP + RC
    a8_mat: np.ndarray,   # [5, n_sub] Mamba no RC
    m1_mat: np.ndarray,   # [5, n_sub] MLP no RC
    clusters: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Dict[str, Any]]:
    """Compute Fixed-Seed Cluster & Matched Seed x Cluster Joint Bootstrap 95% CI for:
       - Delta_RC   = G7 - A0   (Mamba advantage WITH RC+Aux)
       - Delta_noRC = M1 - A8   (Mamba advantage WITHOUT RC+Aux)
       - I_sub      = Delta_noRC - Delta_RC = (M1 - A8) - (G7 - A0)  (> 0 means RC substituted for Mamba!)
    """
    n_s, n_cells = a0_mat.shape
    uniq = np.unique(clusters)
    c_idx = [np.nonzero(clusters == u)[0] for u in uniq]
    n_c = len(uniq)
    c_cnt = np.array([len(ix) for ix in c_idx], dtype=np.float64)

    def _cs(mat: np.ndarray) -> np.ndarray:
        return np.stack([mat[:, ix].sum(axis=1) for ix in c_idx], axis=1)

    cs_a0, cs_g7, cs_a8, cs_m1 = _cs(a0_mat), _cs(g7_mat), _cs(a8_mat), _cs(m1_mat)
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
    g7_f, g7_j = _boot_means(cs_g7)
    a8_f, a8_j = _boot_means(cs_a8)
    m1_f, m1_j = _boot_means(cs_m1)

    d_rc_f, d_rc_j = g7_f - a0_f, g7_j - a0_j
    d_norc_f, d_norc_j = m1_f - a8_f, m1_j - a8_j
    isub_f, isub_j = d_norc_f - d_rc_f, d_norc_j - d_rc_j

    a0_s, g7_s, a8_s, m1_s = a0_mat.mean(axis=1), g7_mat.mean(axis=1), a8_mat.mean(axis=1), m1_mat.mean(axis=1)
    d_rc_s = g7_s - a0_s
    d_norc_s = m1_s - a8_s
    isub_s = d_norc_s - d_rc_s

    def _pack(name: str, s_vec: np.ndarray, bf: np.ndarray, bj: np.ndarray, denom_ref: float) -> Dict[str, Any]:
        pt = float(s_vec.mean())
        return {
            "effect": name,
            "n_seeds": int(n_s),
            "n_cells": int(n_cells),
            "n_clusters": int(n_c),
            "point_x1e6": round(pt * 1e6, 2),
            "sd_across_seeds_x1e6": round(float(np.std(s_vec, ddof=1)) * 1e6, 2),
            "per_seed_x1e6": [round(float(x) * 1e6, 2) for x in s_vec],
            "positive_seed_count": f"{int(np.sum(s_vec > 0.0))}/{n_s}",
            "rel_pct_of_ref": round(100.0 * pt / max(denom_ref, 1e-12), 2),
            "fixed_ci95_lo_x1e6": round(float(np.percentile(bf, 2.5)) * 1e6, 2),
            "fixed_ci95_hi_x1e6": round(float(np.percentile(bf, 97.5)) * 1e6, 2),
            "fixed_boot_pos_share_pct": round(float(np.mean(bf > 0.0) * 100.0), 2),
            "joint_ci95_lo_x1e6": round(float(np.percentile(bj, 2.5)) * 1e6, 2),
            "joint_ci95_hi_x1e6": round(float(np.percentile(bj, 97.5)) * 1e6, 2),
            "joint_boot_pos_share_pct": round(float(np.mean(bj > 0.0) * 100.0), 2),
        }

    return {
        "Delta_RC (G7 - A0)": _pack("Delta_RC (G7 - A0)", d_rc_s, d_rc_f, d_rc_j, float(a0_s.mean())),
        "Delta_noRC (M1 - A8)": _pack("Delta_noRC (M1 - A8)", d_norc_s, d_norc_f, d_norc_j, float(a8_s.mean())),
        "I_sub (Delta_noRC - Delta_RC)": _pack("I_sub (Delta_noRC - Delta_RC)", isub_s, isub_f, isub_j, float(a0_s.mean())),
    }


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)
    m1_runs = Path(args.runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]

    print("\n=== STAGE 0 PRECHECK: Verify 5-Seed Historical References (A0, A8, G7) ===", flush=True)
    ref_receipts: Dict[str, Any] = {}
    for mk, exp_x1e6 in HIST_REFS_5SEED.items():
        ev_s = {}
        files_s = {}
        for sd in SEEDS_5:
            p = _resolve_2x2_pred_path(base_root, m1_runs, mk, sd, va_tag)
            assert p.exists(), f"Missing {mk} s={sd}: {p}"
            sha = _sha256_file(p)
            ev_s[sd] = _eval_single_seed(np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32), va_sp, anchor_va)
            files_s[f"s{sd}"] = {"path": str(p), "sha256": sha}
        mat, vm = _seed_cell_matrix(ev_s, SEEDS_5)
        mean_x1e6 = float(mat[:, vm].mean()) * 1e6
        assert abs(mean_x1e6 - exp_x1e6) < 0.05, f"{mk} 5-seed mean {mean_x1e6:.2f} != {exp_x1e6}"
        ref_receipts[mk] = {"verified_5seed_mse_x1e6": round(mean_x1e6, 2), "files": files_s}
        print(f"  [REF VERIFY PASS] {mk:3s} 5-seed mean = {mean_x1e6:.2f} x1e-6 (target {exp_x1e6:.2f})", flush=True)

    print("\n=== STAGE 0 PRECHECK: M1 Mirror & Three Hard Perturbation Assertions ===", flush=True)
    set_strict_fp32_determinism()
    m1 = build_m1_model(42, device)
    tr_p, inf_p = count_train_and_infer_params(m1)
    bb_p = m1.backbone_param_count()
    assert tr_p == 170726 and inf_p == 170726 and bb_p == 56370
    assert m1.use_aux is False and m1.aux_r_head is None and m1.aux_eps_head is None

    tr_dev, tr_macro_dev, stats_dev = data["tr_dev"], data["tr_macro_dev"], data["stats_dev"]
    ci_b = torch.arange(8, dtype=torch.long, device=device)

    m1.eval()
    with torch.no_grad():
        # Assertion 1: Heavy perturbation of 4-d RC channels [5:9] -> exact 0.0 output diff
        si_m = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
        s_m = torch.tensor([PREFIX_GRID[int(k)] for k in si_m.cpu()], dtype=torch.long, device=device)
        bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_b, si_m, PREFIX_LEN)
        k_base, _ = m1.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_m)
        pt_rc = bt["pt_in"].clone()
        pt_rc[:, :, :, 5:9] = 987.654
        k_rc, _ = m1.forward_b3_knots(pt_rc, bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_m)
        rc_diff = float((k_base - k_rc).abs().max().item())
        assert rc_diff == 0.0, f"M1 RC channel leak: {rc_diff}"

        # Assertion 2: Heavy perturbation of c > S future cycles at BOTH S=10 and S=100 -> exact 0.0 diff
        causal_diffs = {}
        for si_idx, S_val in ((0, 10), (3, 100)):
            si_b = torch.full((8,), si_idx, dtype=torch.long, device=device)
            s_b = torch.full((8,), S_val, dtype=torch.long, device=device)
            bt_s = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_b, si_b, PREFIX_LEN)
            if S_val == 100:
                pt_ext = torch.cat([bt_s["pt_in"], torch.zeros_like(bt_s["pt_in"][:, :4])], dim=1)
                dt_ext = torch.cat([bt_s["dt_sec"], torch.zeros_like(bt_s["dt_sec"][:, :4])], dim=1)
                st_ext = torch.cat([bt_s["step_id"], torch.zeros_like(bt_s["step_id"][:, :4])], dim=1)
                zr_ext = torch.cat([bt_s["z_raw"], torch.zeros_like(bt_s["z_raw"][:, :4])], dim=1)
                bp_ext = torch.cat([bt_s["bypass"], torch.zeros_like(bt_s["bypass"][:, :4])], dim=1)
                cv_ext = torch.cat([bt_s["cyc_valid"], torch.ones_like(bt_s["cyc_valid"][:, :4])], dim=1)
            else:
                pt_ext, dt_ext, st_ext, zr_ext, bp_ext, cv_ext = bt_s["pt_in"], bt_s["dt_sec"], bt_s["step_id"], bt_s["z_raw"], bt_s["bypass"], bt_s["cyc_valid"]
            kc1, _ = m1.forward_b3_knots(pt_ext, dt_ext, st_ext, zr_ext, bp_ext, cv_ext, bt_s["x_macro"], s_b)
            pt_f = pt_ext.clone()
            pt_f[:, S_val:, :, :] = -555.0
            kc2, _ = m1.forward_b3_knots(pt_f, dt_ext, st_ext, zr_ext, bp_ext, cv_ext, bt_s["x_macro"], s_b)
            cdiff = float((kc1 - kc2).abs().max().item())
            assert cdiff == 0.0, f"M1 S={S_val} causality leak: {cdiff}"
            causal_diffs[f"S={S_val}"] = cdiff

        # Assertion 3: Perturbing any valid token k1 inside a cycle produces exact 0.0 diff at ALL k2 != k1 pre-readout
        pt_p = bt["pt_in"][:4, 0, :64, :].clone()
        dt_p = bt["dt_sec"][:4, 0, :64].clone()
        st_p = bt["step_id"][:4, 0, :64].clone()
        zr_p = bt["z_raw"][:4, 0, :64].clone()
        h1, _, _ = m1.encode_cycles_packed(pt_p, dt_p, st_p, zr_p)
        pt_p2 = pt_p.clone()
        k1 = 10
        pt_p2[:, k1, :] += 100.0
        h2, _, _ = m1.encode_cycles_packed(pt_p2, dt_p, st_p, zr_p)
        other_idx = [j for j in range(64) if j != k1]
        ptw_diff = float((h1[:, other_idx, :] - h2[:, other_idx, :]).abs().max().item())
        assert ptw_diff == 0.0, f"M1 cross-token interaction leak: {ptw_diff}"

    # Finite forward/backward grad check
    m1.train()
    m1.zero_grad()
    kn, _ = m1.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_m)
    l_soh = _compute_soh_loss(kn, data["gram_dev"], ci_b, si_m)
    l_soh.backward()
    gn = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in m1.parameters() if p.grad is not None)).item())
    assert math.isfinite(gn) and gn > 0.0

    print(
        f"  [M1 HARD GATES PASS] tot={tr_p:,} bb={bb_p:,} | rc_pert_diff={rc_diff:.1e} | "
        f"causal(S=10)={causal_diffs['S=10']:.1e} causal(S=100)={causal_diffs['S=100']:.1e} | "
        f"pointwise_k2!=k1={ptw_diff:.1e} | gn={gn:.4f}",
        flush=True,
    )
    write_strict_json(out_dir / "precheck.json", {
        "phase": "Phase RC-Mamba-Substitution Precheck (M1 Mirror Audit)",
        "test_accessed": False,
        "a8_mirror_spec": {
            "rc_channels_zeroed": [5, 6, 7, 8],
            "rc_channel_names": ["q1_10s", "q2_45s", "q3_180s", "q4_900s"],
            "use_aux": False,
            "m1_total_params": tr_p,
            "m1_infer_params": inf_p,
            "m1_backbone_params": bb_p,
            "a8_total_params": 170788,
            "a8_backbone_params": 56432,
        },
        "verified_5seed_references": ref_receipts,
        "m1_hard_assertions": {
            "rc_channel_perturbation_max_diff": rc_diff,
            "causality_c_gt_S_max_diff": causal_diffs,
            "pointwise_k2_neq_k1_max_diff": ptw_diff,
            "main_grad_norm": round(gn, 6),
            "status": "PASS",
        },
    })
    print(f"[PRECHECK_DONE] Saved to {out_dir / 'precheck.json'}", flush=True)


def run_train(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    sd = int(args.only_seed)
    assert sd in SEEDS_5, f"Seed {sd} not in {SEEDS_5}"
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    tr_dev, ev_dev = data["tr_dev"], data["ev_dev"]
    tr_macro_dev, ev_macro_dev, stats_dev = data["tr_macro_dev"], data["ev_macro_dev"], data["stats_dev"]
    M_B3_dev, gram = data["M_B3_dev"], data["gram_dev"]

    ckpt_path = runs_dir / f"M1_s{sd}_ckpt.pt"
    pred_path = runs_dir / f"M1_s{sd}_val_{va_tag}.npz"
    log_path = runs_dir / f"M1_s{sd}_train_log.json"
    if args.skip_existing and ckpt_path.exists() and pred_path.exists() and log_path.exists():
        print(f"[SKIP] M1 s={sd} already exists.", flush=True)
        return

    N_tr = tr_dev["x9"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    steps_per_epoch = math.ceil(n_pairs / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))
    assert total_steps == 4380

    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

    print(f"\n=== Training M1 (Pointwise MLP w/o RC & Aux) seed={sd} on {torch.cuda.get_device_name(device.index or 0)} ===", flush=True)
    set_strict_fp32_determinism()
    torch.manual_seed(sd)
    torch.cuda.manual_seed_all(sd)

    model = build_m1_model(sd, device)
    tr_p, inf_p = count_train_and_infer_params(model)
    bb_p = model.backbone_param_count()
    opt = torch.optim.AdamW(_build_param_groups_safe(model), lr=LR)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
        return (ETA_MIN / LR) + (1.0 - (ETA_MIN / LR)) * cos_w

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    rng = torch.Generator(device="cpu").manual_seed(sd + 10007)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    epoch_logs: List[Dict[str, Any]] = []
    last_soh = float("nan")

    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_pairs, generator=rng).to(device)
        for step_start in range(0, n_pairs, BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            b_idx = perm[step_start : min(n_pairs, step_start + BATCH_SIZE)]
            ci = all_c[b_idx]
            si = all_si[b_idx]
            s_batch = prefix_vals[si]
            s_max_b = int(s_batch.max().item())
            bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci, si, s_max_b)
            kn, _ = model.forward_b3_knots(
                bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_batch,
            )
            l_soh = _compute_soh_loss(kn, gram, ci, si)
            last_soh = float(l_soh.detach().item())
            l_soh.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()
        if ep in (5, 30, 60):
            epoch_logs.append({"epoch": ep, "last_soh_loss": round(last_soh, 6)})
            print(f"  [M1 s={sd} ep={ep:2d}] last_soh={last_soh:.6f}", flush=True)

    torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

    deltas_val = _eval_m1_split(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device)
    ev_sd = _eval_single_seed(deltas_val, va_sp, anchor_va)
    ov = ev_sd["overall"]
    mds = ev_sd["macro_ds_mse"]

    torch.save({
        "variant": "M1",
        "seed": sd,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "test_accessed": False,
    }, ckpt_path)
    np.savez_compressed(pred_path, delta_pred=deltas_val)
    write_strict_json(log_path, {
        "variant": "M1",
        "display_name": META_2X2["M1"]["display_name"],
        "seed": sd,
        "total_params": tr_p,
        "infer_params": inf_p,
        "backbone_params": bb_p,
        "epochs": EPOCHS,
        "steps": total_steps,
        "batch_size": BATCH_SIZE,
        "train_sec": round(train_sec, 2),
        "train_peak_vram_gb": round(peak_vram_gb, 3),
        "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
        "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
        "val_macro_ds_mse": round(float(mds), 7),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": _sha256_file(ckpt_path),
        "pred_path": str(pred_path),
        "pred_sha256": _sha256_file(pred_path),
        "test_accessed": False,
        "epoch_logs": epoch_logs,
    })
    print(
        f"  [DONE M1 s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | PtMAPE={ov['point_mape_pct']:.4f}% | "
        f"MacroDS={mds:.7f} | time={train_sec:.1f}s | VRAM={peak_vram_gb:.2f}GB",
        flush=True,
    )


def run_evaluate(args: argparse.Namespace, data: Dict[str, Any]) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)
    m1_runs = Path(args.runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ac_va = va_sp["aging_condition_id"].numpy()
    ds_va = np.asarray(list(va_sp["dataset"]))
    ds_names = sorted(set(ds_va.tolist()))

    print("\n=== STAGE 2 EVALUATE: 2x2 Physical Memory x Dynamic Memory Substitution Analysis (5 Seeds) ===", flush=True)
    evals5: Dict[str, Dict[int, Dict[str, Any]]] = {}
    mats5: Dict[str, np.ndarray] = {}
    files5: Dict[str, Any] = {}
    valid_m = None

    for mk in MODELS_2X2:
        evals5[mk] = {}
        files5[mk] = {}
        for sd in SEEDS_5:
            p = _resolve_2x2_pred_path(base_root, m1_runs, mk, sd, va_tag)
            assert p.exists(), f"Missing {mk} s={sd}: {p}"
            sha = _sha256_file(p)
            evals5[mk][sd] = _eval_single_seed(np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32), va_sp, anchor_va)
            files5[mk][f"s{sd}"] = {"pred_path": str(p), "pred_sha256": sha}
        mat, vm = _seed_cell_matrix(evals5[mk], SEEDS_5)
        mats5[mk] = mat
        valid_m = vm if valid_m is None else (valid_m & vm)
    assert valid_m is not None

    # Verify historical 5-seed references
    for mk, exp_x1e6 in HIST_REFS_5SEED.items():
        got = float(mats5[mk][:, valid_m].mean()) * 1e6
        assert abs(got - exp_x1e6) < 0.05, f"{mk} mismatch: {got:.2f} != {exp_x1e6}"

    ns6_m = valid_m & (ds_va != "Stanford_2")
    st2_m = valid_m & (ds_va == "Stanford_2")

    # 1. Summary CSV (all 4 models x 5 seeds)
    summary_rows: List[Dict[str, Any]] = []
    for mk in MODELS_2X2:
        mat = mats5[mk]
        s_all = [float(mat[i, valid_m].mean()) * 1e6 for i in range(5)]
        s_ns6 = [float(mat[i, ns6_m].mean()) * 1e6 for i in range(5)]
        s_st2 = [float(mat[i, st2_m].mean()) * 1e6 for i in range(5)]
        s_mape = [float(evals5[mk][sd]["overall"]["point_mape_pct"]) for sd in SEEDS_5]
        s_macro = [float(evals5[mk][sd]["macro_ds_mse"]) * 1e6 for sd in SEEDS_5]
        dom_m = {ds: float(mat[:, valid_m & (ds_va == ds)].mean()) * 1e6 for ds in ds_names}
        w_dom = max(ds_names, key=lambda d: dom_m[d])
        summary_rows.append({
            "model": mk,
            "display_name": META_2X2[mk]["display_name"],
            "encoder": META_2X2[mk]["encoder"],
            "phys_prior": META_2X2[mk]["phys_prior"],
            "total_params": META_2X2[mk]["total_params"],
            "backbone_params": META_2X2[mk]["backbone_params"],
            "all7_mean_x1e6": round(float(np.mean(s_all)), 2),
            "all7_sd_x1e6": round(float(np.std(s_all, ddof=1)), 2),
            "s7": round(s_all[0], 2), "s42": round(s_all[1], 2), "s123": round(s_all[2], 2), "s2024": round(s_all[3], 2), "s3407": round(s_all[4], 2),
            "ns6_mean_x1e6": round(float(np.mean(s_ns6)), 2),
            "ns6_sd_x1e6": round(float(np.std(s_ns6, ddof=1)), 2),
            "st2_mean_x1e6": round(float(np.mean(s_st2)), 2),
            "st2_sd_x1e6": round(float(np.std(s_st2, ddof=1)), 2),
            "point_mape_mean_pct": round(float(np.mean(s_mape)), 4),
            "macro_ds_mean_x1e6": round(float(np.mean(s_macro)), 2),
            "worst_domain_name": w_dom,
            "worst_domain_mean_x1e6": round(dom_m[w_dom], 2),
        })

    # 2. Bootstrap CSV (2x2 effects + pairwise M1 vs A8, G7 vs A0, M1 vs G7, A8 vs A0) across scopes
    boot_rows: List[Dict[str, Any]] = []
    for scope_nm, smask in (("ALL_7_DOMAINS", valid_m), ("NON_STANFORD_6", ns6_m), ("STANFORD_2", st2_m)):
        inter = _paired_bootstrap_interaction_2x2(
            mats5["A0"][:, smask], mats5["G7"][:, smask], mats5["A8"][:, smask], mats5["M1"][:, smask], ac_va[smask]
        )
        for eff_nm, res in inter.items():
            boot_rows.append({"scope": scope_nm, "analysis": "2x2_substitution", **res})
        # Also M1 vs G7 (effect of removing RC+Aux from Pointwise MLP) and A8 vs A0 (effect of removing RC+Aux from Mamba2)
        for comp_nm, rm, cm in (
            ("M1 vs G7 (MLP: noRC - RC)", mats5["G7"][:, smask], mats5["M1"][:, smask]),
            ("A8 vs A0 (Mamba: noRC - RC)", mats5["A0"][:, smask], mats5["A8"][:, smask]),
            ("M1 vs A8 (noRC: MLP - Mamba)", mats5["A8"][:, smask], mats5["M1"][:, smask]),
            ("G7 vs A0 (RC: MLP - Mamba)", mats5["A0"][:, smask], mats5["G7"][:, smask]),
        ):
            bd = _paired_bootstrap_dual_mode(rm, cm, ac_va[smask])
            boot_rows.append({
                "scope": scope_nm,
                "analysis": "paired_contrast",
                "effect": comp_nm,
                "n_seeds": bd["n_seeds"],
                "n_cells": bd["n_cells"],
                "n_clusters": bd["n_clusters"],
                "point_x1e6": bd["diff_cand_minus_ref_x1e6"],
                "sd_across_seeds_x1e6": None,
                "per_seed_x1e6": None,
                "positive_seed_count": bd["ref_seed_wins_over_cand"],
                "rel_pct_of_ref": bd["rel_change_pct"],
                "fixed_ci95_lo_x1e6": bd["fixed_ci95_diff_lo_x1e6"],
                "fixed_ci95_hi_x1e6": bd["fixed_ci95_diff_hi_x1e6"],
                "fixed_boot_pos_share_pct": bd["fixed_boot_cand_worse_share_pct"],
                "joint_ci95_lo_x1e6": bd["joint_ci95_diff_lo_x1e6"],
                "joint_ci95_hi_x1e6": bd["joint_ci95_diff_hi_x1e6"],
                "joint_boot_pos_share_pct": bd["joint_boot_cand_worse_share_pct"],
            })

    # 3. Per-domain & per-prefix substitution table (CSV)
    per_domain_rows: List[Dict[str, Any]] = []
    reg6_mamba_wins_rc = 0
    reg6_mamba_wins_norc = 0
    for scope_nm, smask in [(d, valid_m & (ds_va == d)) for d in ds_names] + [
        ("NON_STANFORD_6", ns6_m),
        ("ALL_7_DOMAINS", valid_m),
    ]:
        s_a0 = mats5["A0"][:, smask].mean(axis=1) * 1e6
        s_g7 = mats5["G7"][:, smask].mean(axis=1) * 1e6
        s_a8 = mats5["A8"][:, smask].mean(axis=1) * 1e6
        s_m1 = mats5["M1"][:, smask].mean(axis=1) * 1e6
        d_rc = s_g7 - s_a0
        d_norc = s_m1 - s_a8
        i_sub = d_norc - d_rc
        w_rc = int(np.sum(s_a0 < s_g7))
        w_norc = int(np.sum(s_a8 < s_m1))
        if scope_nm in ds_names and scope_nm != "Stanford_2":
            reg6_mamba_wins_rc += w_rc
            reg6_mamba_wins_norc += w_norc
        per_domain_rows.append({
            "kind": "domain",
            "slice": scope_nm,
            "n_cells": int(smask.sum()),
            "A0_mean": round(float(s_a0.mean()), 2), "A0_sd": round(float(np.std(s_a0, ddof=1)), 2),
            "G7_mean": round(float(s_g7.mean()), 2), "G7_sd": round(float(np.std(s_g7, ddof=1)), 2),
            "A8_mean": round(float(s_a8.mean()), 2), "A8_sd": round(float(np.std(s_a8, ddof=1)), 2),
            "M1_mean": round(float(s_m1.mean()), 2), "M1_sd": round(float(np.std(s_m1, ddof=1)), 2),
            "Delta_RC_G7_minus_A0": round(float(d_rc.mean()), 2),
            "Delta_noRC_M1_minus_A8": round(float(d_norc.mean()), 2),
            "I_sub": round(float(i_sub.mean()), 2),
            "M1_minus_G7": round(float((s_m1 - s_g7).mean()), 2),
            "A8_minus_A0": round(float((s_a8 - s_a0).mean()), 2),
            "mamba_wins_with_RC": f"{w_rc}/5",
            "mamba_wins_without_RC": f"{w_norc}/5",
        })

    # Per-prefix rows (appended to per_domain CSV with kind="prefix" for unified audit)
    for S in PREFIX_GRID:
        s_a0 = np.array([evals5["A0"][sd]["by_S"][S]["cell_change_mse"] * 1e6 for sd in SEEDS_5])
        s_g7 = np.array([evals5["G7"][sd]["by_S"][S]["cell_change_mse"] * 1e6 for sd in SEEDS_5])
        s_a8 = np.array([evals5["A8"][sd]["by_S"][S]["cell_change_mse"] * 1e6 for sd in SEEDS_5])
        s_m1 = np.array([evals5["M1"][sd]["by_S"][S]["cell_change_mse"] * 1e6 for sd in SEEDS_5])
        d_rc = s_g7 - s_a0
        d_norc = s_m1 - s_a8
        i_sub = d_norc - d_rc
        per_domain_rows.append({
            "kind": "prefix",
            "slice": f"S={S}",
            "n_cells": int(valid_m.sum()),
            "A0_mean": round(float(s_a0.mean()), 2), "A0_sd": round(float(np.std(s_a0, ddof=1)), 2),
            "G7_mean": round(float(s_g7.mean()), 2), "G7_sd": round(float(np.std(s_g7, ddof=1)), 2),
            "A8_mean": round(float(s_a8.mean()), 2), "A8_sd": round(float(np.std(s_a8, ddof=1)), 2),
            "M1_mean": round(float(s_m1.mean()), 2), "M1_sd": round(float(np.std(s_m1, ddof=1)), 2),
            "Delta_RC_G7_minus_A0": round(float(d_rc.mean()), 2),
            "Delta_noRC_M1_minus_A8": round(float(d_norc.mean()), 2),
            "I_sub": round(float(i_sub.mean()), 2),
            "M1_minus_G7": round(float((s_m1 - s_g7).mean()), 2),
            "A8_minus_A0": round(float((s_a8 - s_a0).mean()), 2),
            "mamba_wins_with_RC": f"{int(np.sum(s_a0 < s_g7))}/5",
            "mamba_wins_without_RC": f"{int(np.sum(s_a8 < s_m1))}/5",
        })

    _write_csv(out_dir / "rc_mamba_sub_summary.csv", summary_rows)
    _write_csv(out_dir / "rc_mamba_sub_per_domain.csv", per_domain_rows)
    _write_csv(out_dir / "rc_mamba_sub_bootstrap.csv", boot_rows)

    write_strict_json(out_dir / "rc_mamba_sub_receipt.json", {
        "phase": "Phase RC-Mamba-Substitution (5-Seed 2x2 Physical Memory x Dynamic Memory)",
        "test_accessed": False,
        "zero_retrain_historical": True,
        "seeds_5": list(SEEDS_5),
        "n_bootstrap": N_BOOT,
        "boot_seed": BOOT_SEED,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "regular_6domain_x_5seed_mamba_wins": {
            "with_RC_A0_vs_G7": f"{reg6_mamba_wins_rc}/30",
            "without_RC_A8_vs_M1": f"{reg6_mamba_wins_norc}/30",
        },
        "reused_and_new_files": files5,
        "output_csv_sha256": {
            fn: _sha256_file(out_dir / fn)
            for fn in ("rc_mamba_sub_summary.csv", "rc_mamba_sub_per_domain.csv", "rc_mamba_sub_bootstrap.csv")
        },
    })
    print(f"\n[REG 6-DOMAIN x 5-SEED MAMBA WINS] w/ RC (A0<G7): {reg6_mamba_wins_rc}/30 | w/o RC (A8<M1): {reg6_mamba_wins_norc}/30", flush=True)
    for r in summary_rows:
        print(f"  {r['model']:3s} ({r['display_name']:30s}) | ALL7={r['all7_mean_x1e6']:6.2f}+/-{r['all7_sd_x1e6']:5.2f} | NS6={r['ns6_mean_x1e6']:6.2f} | ST2={r['st2_mean_x1e6']:7.2f}", flush=True)
    print(f"[RC_MAMBA_SUB_EVAL_DONE] Saved all CSVs & receipt to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase RC-Mamba-Substitution (M1 + 2x2 Eval)")
    ap.add_argument("--mode", type=str, required=True, choices=["precheck", "train", "evaluate"])
    ap.add_argument("--only-seed", type=int, default=7)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--base-root", type=str, default="/data1/chen_home/phase6_ce_mamba")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_rc_mamba_sub")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_rc_mamba_sub")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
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
