"""Phase 3-1 Four-Arm Decoders & Frozen Phase 3-0 Feature Extractor.

Strict guardrails:
  - Frozen Phase 3-0 encoder + anchor_cal (`frozen_encoder_anchor_seed{42,2024}.pt`), always eval().
  - Identical 131-dim input feat = [z_prefix(64), meta_emb(64), anchor_age/100, cutoff_s/100, hat_a_S],
    unified time origin at cutoff S (h = c - S), Delta_SOH(0) == 0.
  - B1/B2 share exact Phase 3-0 A1_Anchored head init (661,896 params).
  - B3/B4 share exact compact MLP capacity (21,540 params, 0.000% diff <= 1%) and aligned
    short-horizon 32-knot resolution: [5,10,...,100] + [125,150,...,400].
    B3 appends 4 long-horizon knots [500, 1000, 2000, 5000].
    B4 uses train-normalized K4 monotone basis + cubic smoothstep residual strictly 0 for h >= 500,
    with train-only 99th-percentile residual amplitude R_cap (NO old A3 20% global budget).
  - Pre-locked SoftReg weights for B2/B3 (h > 100): LAMBDA_MONO = 0.60, LAMBDA_SMOOTH = 0.15.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import nnls
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase3_0.anchored_model import A1AnchoredModel, AnchoredDirectTrajectoryHead, ENCODER_PREFIXES
from scripts.phase3_0.basis_oracle import BASIS_EPS, BASIS_H_REF, BASIS_NAMES, eval_fixed_basis
from scripts.phaseband_mamba_phase2b.data_fast import slice_phase2b_prefix_batch
from scripts.signal_only_4lodo_epo.model import _seed
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

PHASE31_ARMS: Tuple[str, ...] = ("B1", "B2", "B3", "B4")

# Locked 32 non-uniform local residual knots: 20 fine short knots + 12 medium knots
LOCAL_KNOTS_32: Tuple[int, ...] = tuple(range(5, 101, 5)) + tuple(range(125, 401, 25))
assert len(LOCAL_KNOTS_32) == 32

# B3 aligned 36-knot layout: identical 32 short/mid knots + 4 long-horizon anchors
B3_KNOTS_36: Tuple[int, ...] = LOCAL_KNOTS_32 + (500, 1000, 2000, 5000)
assert len(B3_KNOTS_36) == 36

# Locked pre-training SoftReg weights (~7.2% of train initial traj_loss)
LAMBDA_MONO: float = 0.60
LAMBDA_SMOOTH: float = 0.15

B4_RESID_ZERO_END_H: int = 500
B4_GATE_START_H: int = 100
B4_GATE_END_H: int = 500

P30_CKPT_DIR = REPO_ROOT / ".cache" / "phase3_0_ckpts"


def compute_train_only_b4_constants(p2b_cpu: Dict[str, Any]) -> Dict[str, Any]:
    """Derive K4 column normalization and 99th-pct residual cap R_cap STRICTLY from train split."""
    tr = p2b_cpu["train"]
    n_tr = len(tr["file_name"])
    h_train_max = int((tr["eol_cycle_number"] - 1).max().item())
    phi_norm_scale = eval_fixed_basis(np.array([float(h_train_max)]), h_ref=BASIS_H_REF, eps=BASIS_EPS)[0]

    idx = torch.arange(n_tr, dtype=torch.long)
    s_100 = torch.full((n_tr,), PREFIX_LEN, dtype=torch.long)
    b100 = slice_phase2b_prefix_batch(tr, idx, s_100, p2b_cpu["scalers"], include_b0=False)

    abs_res_400 = []
    for i in range(n_tr):
        y_anc = float(tr["soh_target"][i, PREFIX_LEN - 1].item())
        pm = b100["pred_mask"][i].numpy()
        vc = np.nonzero(pm)[0] + 1
        h = (vc - PREFIX_LEN).astype(np.float64)
        yf = tr["soh_target"][i].numpy()[pm].astype(np.float64)
        Phi = eval_fixed_basis(h, h_ref=BASIS_H_REF, eps=BASIS_EPS)
        w, _ = nnls(Phi, y_anc - yf)
        res = (y_anc - (Phi @ w)) - yf
        sel = h <= 400.0
        if np.any(sel):
            abs_res_400.extend(np.abs(res[sel]).tolist())

    arr = np.asarray(abs_res_400, dtype=np.float64)
    r_cap = float(np.quantile(arr, 0.99))
    return {
        "h_train_max": h_train_max,
        "phi_norm_scale": phi_norm_scale,  # shape (4,) FP64
        "r_cap": r_cap,
        "n_train_h400_pts": int(len(arr)),
        "train_nnls_h400_p95": float(np.quantile(arr, 0.95)),
        "train_nnls_h400_p99": r_cap,
    }


def build_piecewise_linear_interp_matrix(
    knots: Sequence[int],
    max_h: int = MAX_TARGET_LEN,
    zero_end_at: Optional[int] = None,
) -> torch.Tensor:
    """Build [K, max_h] piecewise linear interpolation weights with fixed 0 at h=0."""
    ks = [int(k) for k in knots]
    assert all(a < b for a, b in zip(ks, ks[1:])) and ks[0] >= 1
    K = len(ks)
    M = torch.zeros((K, max_h), dtype=torch.float32)

    for h in range(1, max_h + 1):
        col = h - 1
        if zero_end_at is not None and h >= zero_end_at:
            continue  # strictly 0 for h >= zero_end_at
        if h <= ks[0]:
            M[0, col] = float(h) / float(ks[0])
        elif h <= ks[-1]:
            # Locate bracket ks[j-1] < h <= ks[j]
            for j in range(1, K):
                if h <= ks[j]:
                    span = float(ks[j] - ks[j - 1])
                    w1 = float(h - ks[j - 1]) / span
                    M[j - 1, col] = 1.0 - w1
                    M[j, col] = w1
                    break
        else:
            if zero_end_at is not None:
                # Linear decay from last knot ks[-1] to fixed 0 at zero_end_at
                span = float(zero_end_at - ks[-1])
                M[K - 1, col] = float(zero_end_at - h) / span
            else:
                M[K - 1, col] = 1.0
    return M


def build_cubic_smoothstep_gate(
    h_start: int = B4_GATE_START_H,
    h_end: int = B4_GATE_END_H,
    max_h: int = MAX_TARGET_LEN,
) -> torch.Tensor:
    """1.0 on [1, h_start], cubic 1 - 3u^2 + 2u^3 on (h_start, h_end), exact 0.0 on [h_end, max_h]."""
    h = torch.arange(1, max_h + 1, dtype=torch.float32)
    u = torch.clamp((h - float(h_start)) / float(h_end - h_start), min=0.0, max=1.0)
    gate = 1.0 - 3.0 * u.square() + 2.0 * (u ** 3)
    gate = torch.where(h <= float(h_start), torch.ones_like(gate), gate)
    gate = torch.where(h >= float(h_end), torch.zeros_like(gate), gate)
    return gate


def shift_delta_to_pred(
    delta_full: torch.Tensor,
    hat_a_S: torch.Tensor,
    cutoff_s: torch.Tensor,
) -> torch.Tensor:
    """Shift h=1..5000 degradation curve to cutoff origin S (`h = c - S`), keeping Delta(0)==0."""
    dev = delta_full.device
    c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=dev)[None, :]
    h = c_grid - cutoff_s[:, None]
    h_idx = (h - 1).clamp(min=0, max=MAX_TARGET_LEN - 1)
    delta_h = torch.where(h > 0, delta_full.gather(1, h_idx), 0.0)
    return hat_a_S[:, None] + delta_h


def compute_softreg_losses(delta_full: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Monotonicity (non-increasing Delta_SOH) and 2nd-diff smoothness penalties on h > 100."""
    # delta_full[:, 99] == h=100, delta_full[:, 100:] == h=101..5000
    seg = delta_full[:, 100:]
    d1 = seg[:, 1:] - seg[:, :-1]
    d2 = seg[:, 2:] - 2.0 * seg[:, 1:-1] + seg[:, :-2]
    l_mono = torch.relu(d1).square().mean()
    l_smooth = d2.square().mean()
    return l_mono, l_smooth


# ---------------------------------------------------------------------------
# Four Phase 3-1 Decoders
# ---------------------------------------------------------------------------

class Direct131Decoder(nn.Module):
    """Shared B1/B2 131-dim DirectHead inherited verbatim from Phase 3-0 A1_Anchored."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__()
        with isolated_cpu_seed(_seed(seed, "phase2a_direct_head")):
            self.head = AnchoredDirectTrajectoryHead()
        ckpt = P30_CKPT_DIR / f"A1_Anchored_seed{seed}.pt"
        assert ckpt.is_file(), f"Missing Phase 3-0 A1_Anchored checkpoint: {ckpt}"
        raw = torch.load(ckpt, map_location="cpu", weights_only=True)
        head_sd = {k[len("head."):]: v for k, v in raw.items() if k.startswith("head.")}
        self.head.load_state_dict(head_sd, strict=True)

    def forward_delta(self, feat_131: torch.Tensor) -> torch.Tensor:
        return self.head.mlp(feat_131)

    def forward(self, feat_131: torch.Tensor, hat_a_S: torch.Tensor, cutoff_s: torch.Tensor) -> torch.Tensor:
        return shift_delta_to_pred(self.forward_delta(feat_131), hat_a_S, cutoff_s)


class B3CompactKnotDecoder(nn.Module):
    """B3: Compact 131->128->36 piecewise-linear knot DirectHead matching B4 capacity/layout."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__()
        with isolated_cpu_seed(_seed(seed, "phase31_compact_36")):
            self.mlp = nn.Sequential(
                nn.Linear(131, 128),
                nn.GELU(),
                nn.Linear(128, 36),
            )
            with torch.no_grad():
                nn.init.normal_(self.mlp[-1].weight, std=1e-3)
                self.mlp[-1].bias.zero_()
        self.register_buffer("interp_mat", build_piecewise_linear_interp_matrix(B3_KNOTS_36, MAX_TARGET_LEN, zero_end_at=None))

    def forward_delta(self, feat_131: torch.Tensor) -> torch.Tensor:
        knots = self.mlp(feat_131)  # [B, 36]
        return knots @ self.interp_mat

    def forward(self, feat_131: torch.Tensor, hat_a_S: torch.Tensor, cutoff_s: torch.Tensor) -> torch.Tensor:
        return shift_delta_to_pred(self.forward_delta(feat_131), hat_a_S, cutoff_s)


class B4HorizonAdaptiveDecoder(nn.Module):
    """B4: Non-negative train-normalized K4 basis + cubic-gated 32-knot short residual (0 for h>=500)."""

    def __init__(self, b4_consts: Dict[str, Any], seed: int = 42) -> None:
        super().__init__()
        self.r_cap = float(b4_consts["r_cap"])
        self.h_train_max = int(b4_consts["h_train_max"])
        with isolated_cpu_seed(_seed(seed, "phase31_compact_36")):
            self.mlp = nn.Sequential(
                nn.Linear(131, 128),
                nn.GELU(),
                nn.Linear(128, 36),
            )
            with torch.no_grad():
                nn.init.normal_(self.mlp[-1].weight, std=1e-3)
                # softplus(-2.97) ~= 0.05 reasonable small monotone init; residual starts at 0
                self.mlp[-1].bias[:4].fill_(-2.97)
                self.mlp[-1].bias[4:].zero_()

        h_arr = np.arange(1, MAX_TARGET_LEN + 1, dtype=np.float64)
        Phi_raw = eval_fixed_basis(h_arr, h_ref=BASIS_H_REF, eps=BASIS_EPS)
        phi_scale = np.asarray(b4_consts["phi_norm_scale"], dtype=np.float64)
        Phi_norm = (Phi_raw / phi_scale[None, :]).T  # [4, 5000]
        self.register_buffer("phi_norm", torch.from_numpy(Phi_norm.astype(np.float32)))
        self.register_buffer(
            "res_interp_mat",
            build_piecewise_linear_interp_matrix(LOCAL_KNOTS_32, MAX_TARGET_LEN, zero_end_at=B4_RESID_ZERO_END_H),
        )
        self.register_buffer(
            "res_gate",
            build_cubic_smoothstep_gate(B4_GATE_START_H, B4_GATE_END_H, MAX_TARGET_LEN),
        )

    def forward_components(
        self,
        feat_131: torch.Tensor,
        hat_a_S: torch.Tensor,
        cutoff_s: torch.Tensor,
        *,
        disable_residual: bool = False,
    ) -> Dict[str, torch.Tensor]:
        raw = self.mlp(feat_131)                          # [B, 36]
        w = F.softplus(raw[:, :4])                        # [B, 4] strictly > 0
        D_full = w @ self.phi_norm                        # [B, 5000], non-decreasing in h

        r_knots = self.r_cap * torch.tanh(raw[:, 4:])     # [B, 32], |r_knots| < R_cap
        if disable_residual:
            eps_full = torch.zeros_like(D_full)
        else:
            eps_raw = r_knots @ self.res_interp_mat       # [B, 5000], 0 at h=0 and h>=500
            eps_full = eps_raw * self.res_gate[None, :]   # strict 0 for h >= 500, smooth fade on (100, 500)

        delta_full = -D_full + eps_full
        pred = shift_delta_to_pred(delta_full, hat_a_S, cutoff_s)
        return {
            "pred": pred,
            "delta_full": delta_full,
            "D_full": D_full,
            "eps_full": eps_full,
            "w": w,
            "r_knots": r_knots,
        }

    def forward(
        self,
        feat_131: torch.Tensor,
        hat_a_S: torch.Tensor,
        cutoff_s: torch.Tensor,
        *,
        disable_residual: bool = False,
    ) -> torch.Tensor:
        return self.forward_components(feat_131, hat_a_S, cutoff_s, disable_residual=disable_residual)["pred"]


def build_phase31_decoder(arm: str, *, seed: int, b4_consts: Optional[Dict[str, Any]] = None) -> nn.Module:
    if arm in ("B1", "B2"):
        return Direct131Decoder(seed=seed)
    if arm == "B3":
        return B3CompactKnotDecoder(seed=seed)
    if arm == "B4":
        assert b4_consts is not None
        return B4HorizonAdaptiveDecoder(b4_consts=b4_consts, seed=seed)
    raise ValueError(f"Unknown Phase 3-1 arm: {arm!r}")


# ---------------------------------------------------------------------------
# Frozen Phase 3-0 Bundle Wrapper & Causal Feature Cache Builder
# ---------------------------------------------------------------------------

class FrozenPhase30Extractor:
    """Loads frozen Phase 3-0 encoder+anchor bundle and caches causal 131-dim features."""

    def __init__(self, seed: int, device: torch.device) -> None:
        bundle_path = P30_CKPT_DIR / f"frozen_encoder_anchor_seed{seed}.pt"
        assert bundle_path.is_file(), f"Missing frozen Phase 3-0 bundle: {bundle_path}"
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
        assert bundle["metadata"]["test_accessed"] is False

        model = A1AnchoredModel(seed=seed).to(device)
        incompat = model.load_state_dict(bundle["state_dict"], strict=False)
        assert not incompat.unexpected_keys
        assert all(k.startswith("head.") for k in incompat.missing_keys)
        model.freeze_encoder_and_anchor()
        model.eval()

        assert model.encoder_state_sha256() == bundle["encoder_sha256"]
        assert model.anchor_state_sha256() == bundle["anchor_sha256"]
        for n, p in model.named_parameters():
            if not n.startswith("head."):
                assert not p.requires_grad, f"Parameter unexpectedly trainable: {n}"

        self.seed = seed
        self.device = device
        self.model = model
        self.bundle_path = bundle_path
        self.encoder_sha256: str = bundle["encoder_sha256"]
        self.anchor_sha256: str = bundle["anchor_sha256"]

    @torch.no_grad()
    def extract_split_cache(
        self,
        split_data: Dict[str, Any],
        scalers: Dict[str, torch.Tensor],
        *,
        batch_size: int = 128,
    ) -> Dict[str, torch.Tensor]:
        """Precompute [N, 100, 131] frozen prefix features and [N, 100] hat_a_S on self.device."""
        n = len(split_data["file_name"])
        feat_out = torch.empty((n, PREFIX_LEN, 131), dtype=torch.float32, device=self.device)
        anc_out = torch.empty((n, PREFIX_LEN), dtype=torch.float32, device=self.device)

        cell_list = torch.arange(n, dtype=torch.long).repeat_interleave(PREFIX_LEN)
        s_list = torch.arange(1, PREFIX_LEN + 1, dtype=torch.long).repeat(n)
        total = int(len(cell_list))

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            b_idx = cell_list[start:end]
            b_s = s_list[start:end].to(self.device)
            batch = slice_phase2b_prefix_batch(split_data, b_idx, b_s, scalers, include_b0=False)
            for k, v in list(batch.items()):
                if isinstance(v, torch.Tensor) and v.device != self.device:
                    batch[k] = v.to(self.device)
            z_p, m_e = self.model.encode_frozen_trunk(batch)
            hat_a_S, _ = self.model.anchor_cal(
                z_p, m_e, batch["physics_anchor"], batch["anchor_valid"], batch["anchor_age"], batch["cutoff_s"]
            )
            feat = torch.cat([
                z_p,
                m_e,
                (batch["anchor_age"].float() / 100.0)[:, None],
                (batch["cutoff_s"].float() / 100.0)[:, None],
                hat_a_S[:, None],
            ], dim=-1)
            idx_dev = b_idx.to(self.device)
            feat_out[idx_dev, b_s - 1] = feat
            anc_out[idx_dev, b_s - 1] = hat_a_S

        assert self.model.encoder_state_sha256() == self.encoder_sha256
        assert self.model.anchor_state_sha256() == self.anchor_sha256
        return {"feat": feat_out, "hat_a_S": anc_out}
