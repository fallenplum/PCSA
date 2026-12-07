"""Five-arm Phase 1 model definitions: B0, B8, S1-FUSE, S1-IntraDelta, S1-BiDelta.

Strictly zero analytic Flow/ODE decoders, zero Stage 2, zero modifications to B/C
in S1 arms, exact missing-cycle state preservation (delta=0, x=0 -> h_t = h_{t-1}),
and strict zero-init + <=1% parameter parity across S1-FUSE / S1-IntraDelta / S1-BiDelta.
"""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.signal_only_4lodo_epo.model import _seed
from src.models.battery_mamba_prefix_future.model import (
    GatedRMSNorm,
    dense_ssd,
    isolated_cpu_seed,
    sinusoid,
)

PHASE1_ARMS = ("B0", "B8", "S1-FUSE", "S1-IntraDelta", "S1-BiDelta")
S1_ARMS = ("S1-FUSE", "S1-IntraDelta", "S1-BiDelta")
WIDTH = 64


class DeltaModulatedMamba2(nn.Module):
    """Restricted 1-group Mamba2/SSD with optional additive dt_inject and untouched B/C."""

    def __init__(self, d_model: int = WIDTH, d_state: int = 16, d_conv: int = 4, expand: int = 2, headdim: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.headdim = headdim
        assert self.d_inner % headdim == 0
        self.nheads = self.d_inner // headdim

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + self.nheads, bias=False)
        ch = self.d_inner + 2 * d_state
        self.conv1d = nn.Conv1d(ch, ch, d_conv, padding=d_conv - 1, groups=ch, bias=True)
        dt = torch.exp(torch.rand(self.nheads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.nheads, dtype=torch.float32).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = GatedRMSNorm(self.d_inner, eps=1e-5)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.last_telemetry: Dict[str, float] = {}

    def project_xbc_dt(self, u: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if valid.shape != u.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("BOOLEAN_MAMBA_TOKEN_MASK_REQUIRED")
        u_clean = torch.where(valid[..., None], u, 0.0)
        z, xbc, dt_base = torch.split(
            self.in_proj(u_clean),
            [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads],
            dim=-1,
        )
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[:, :, : u.shape[1]].transpose(1, 2))
        xbc = torch.where(valid[..., None], xbc, 0.0)
        x, B, C = torch.split(xbc, [self.d_inner, self.d_state, self.d_state], dim=-1)
        return z, x, B, C, dt_base

    def forward(self, u: torch.Tensor, valid: torch.Tensor, dt_inject: Optional[torch.Tensor] = None) -> torch.Tensor:
        z, x, B, C, dt_base = self.project_xbc_dt(u, valid)
        dt_logit = dt_base if dt_inject is None else (dt_base + dt_inject)
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = torch.where(valid[..., None], F.softplus(dt_logit.to(acc) + self.dt_bias.to(acc)), 0.0)
        x_in = torch.where(valid[..., None], x, 0.0)
        A = -self.A_log.to(acc).exp()

        y = dense_ssd(x_in.reshape(*x_in.shape[:2], self.nheads, self.headdim), delta, A, B, C, self.D)
        y = y.reshape(*x_in.shape[:2], self.d_inner).to(x.dtype)
        out = self.out_proj(self.norm(y, z))
        out = torch.where(valid[..., None], out, 0.0)

        with torch.no_grad():
            if bool(valid.any()):
                decay_a = torch.exp(delta * A[None, None, :])[valid]  # [N_valid, nheads]
                self.last_telemetry = {
                    "sat_low": float((decay_a < 0.01).float().mean().item()),
                    "sat_high": float((decay_a > 0.99).float().mean().item()),
                    "delta_mean": float(delta[valid].mean().item()),
                    "dt_inject_rms": float(dt_inject[valid].square().mean().sqrt().item()) if dt_inject is not None else 0.0,
                }
        return out


class DeltaResidualBlock(nn.Module):
    def __init__(self, d_state: int = 16, expand: int = 2, headdim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.mixer = DeltaModulatedMamba2(d_model=WIDTH, d_state=d_state, expand=expand, headdim=headdim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, value: torch.Tensor, valid: torch.Tensor, dt_inject: Optional[torch.Tensor] = None) -> torch.Tensor:
        value = torch.where(valid[..., None], value, 0.0)
        res = self.mixer(self.norm(value), valid, dt_inject=dt_inject)
        return torch.where(valid[..., None], value + self.dropout(res), 0.0)


class MetaEncoder(nn.Module):
    """Encodes legal Qwen3 (1024) + static metadata (4) -> 64."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1024 + 4, 64),
            nn.GELU(),
            nn.LayerNorm(64),
        )

    def forward(self, qwen3_emb: torch.Tensor, static_meta: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([qwen3_emb, static_meta], dim=-1))


class DirectAnchoredTrajectoryHead(nn.Module):
    """Shared direct neural trajectory head anchored at PhysicsAnchor a_S (no Flow/ODE)."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(WIDTH + 64 + 2, 128),
            nn.GELU(),
            nn.Linear(128, MAX_TARGET_LEN),
        )
        with torch.no_grad():
            nn.init.normal_(self.mlp[-1].weight, std=1e-3)
            self.mlp[-1].bias.zero_()

    def forward(
        self,
        z_prefix: torch.Tensor,
        meta_emb: torch.Tensor,
        physics_anchor: torch.Tensor,
        anchor_age: torch.Tensor,
        cutoff_s: torch.Tensor,
    ) -> torch.Tensor:
        B = z_prefix.shape[0]
        dev = z_prefix.device
        feat = torch.cat([
            z_prefix,
            meta_emb,
            (anchor_age.float() / 100.0)[:, None],
            (cutoff_s.float() / 100.0)[:, None],
        ], dim=-1)
        rel_delta = self.mlp(feat)  # [B, 5000] for offsets h = 1..5000 after cutoff_s
        c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=dev)[None, :]  # [1, 5000]
        h_idx = (c_grid - cutoff_s[:, None] - 1).clamp(min=0, max=MAX_TARGET_LEN - 1)
        shifted_delta = rel_delta.gather(1, h_idx)
        return physics_anchor[:, None] + torch.where(c_grid > cutoff_s[:, None], shifted_delta, 0.0)


class BiRoleS1Model(nn.Module):
    """Unified S1 architecture for S1-FUSE, S1-IntraDelta, and S1-BiDelta.

    All 3 arms take IDENTICAL inputs (R, R_mask, d, d_mask, E, E_mask, Meta, PhysicsAnchor)
    and share the exact same R frontend, Mamba2 local & cross-cycle backbones, Meta encoder,
    and DirectAnchoredTrajectoryHead. Only the zero-initialized d/E injection pathways differ.
    """

    def __init__(self, arm: str, seed: int = 42):
        super().__init__()
        canonical = {"S1-IntraΔ": "S1-IntraDelta", "S1-BiΔ": "S1-BiDelta"}.get(arm, arm)
        if canonical not in S1_ARMS:
            raise ValueError(f"Unsupported S1 arm: {arm!r}")
        self.arm = canonical

        with isolated_cpu_seed(_seed(seed, "s1_common_backbone")):
            # R patch encoder: unfold 101 SOC bins with kernel=11, stride=10 -> 10 patches * (2*11 + 11 = 33)
            self.r_patch = nn.Sequential(nn.Linear(33, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH))
            self.phase_embed = nn.Parameter(torch.empty(2, WIDTH).normal_(std=0.02))
            self.register_buffer("patch_pos", sinusoid(10, WIDTH))
            self.local_block = DeltaResidualBlock(d_state=4, expand=1, headdim=16, dropout=0.1)

            # Shared d_stem and e_stem
            self.d_stem = nn.Sequential(nn.Linear(22, 32), nn.GELU(), nn.LayerNorm(32))
            self.e_stem = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.LayerNorm(32))

            self.cycle_proj = nn.Linear(2 * WIDTH + 2, WIDTH)
            self.register_buffer("cycle_pos", sinusoid(PREFIX_LEN, WIDTH))
            self.history_blocks = nn.ModuleList([
                DeltaResidualBlock(d_state=16, expand=2, headdim=16, dropout=0.1) for _ in range(2)
            ])
            self.history_norm = nn.LayerNorm(WIDTH)
            self.pool_proj = nn.Linear(2 * WIDTH, WIDTH)
            self.meta_enc = MetaEncoder()
            self.head = DirectAnchoredTrajectoryHead()

        # Arm-specific d & E zero-initialized pathways (all strictly zero-init at final linear!)
        with isolated_cpu_seed(_seed(seed, f"s1_pathway_{self.arm}")):
            if self.arm == "S1-FUSE":
                self.d_fuse_proj = nn.Linear(32, WIDTH)
                self.e_fuse_proj = nn.Linear(32, WIDTH)
                nn.init.zeros_(self.d_fuse_proj.weight)
                nn.init.zeros_(self.d_fuse_proj.bias)
                nn.init.zeros_(self.e_fuse_proj.weight)
                nn.init.zeros_(self.e_fuse_proj.bias)
            elif self.arm == "S1-IntraDelta":
                self.delta_d_proj = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 4))
                self.e_fuse_proj = nn.Linear(32, WIDTH)
                nn.init.zeros_(self.delta_d_proj[-1].weight)
                nn.init.zeros_(self.delta_d_proj[-1].bias)
                nn.init.zeros_(self.e_fuse_proj.weight)
                nn.init.zeros_(self.e_fuse_proj.bias)
            else:  # S1-BiDelta
                self.delta_d_proj = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 4))
                self.delta_e_proj = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 16))
                nn.init.zeros_(self.delta_d_proj[-1].weight)
                nn.init.zeros_(self.delta_d_proj[-1].bias)
                nn.init.zeros_(self.delta_e_proj[-1].weight)
                nn.init.zeros_(self.delta_e_proj[-1].bias)

    def encode_and_predict(self, batch: Dict[str, Any]) -> torch.Tensor:
        R = batch["R"]                      # [B, 100, 2, 2, 101]
        Rm = batch["R_mask"]                # [B, 100, 2, 101]
        d = batch["d"]                      # [B, 100, 2, 101]
        dm = batch["d_mask"]                # [B, 100, 2, 101]
        E = batch["E"]                      # [B, 100, 8]
        Em = batch["E_mask"]                # [B, 100, 8]
        cyc_valid = batch["cycle_valid_mask"]  # [B, 100]

        B, L, BR, CH, G = R.shape
        # Patchify R: [B, L, BR, 2, 10, 11] + mask [B, L, BR, 10, 11]
        r_u = R.unfold(-1, 11, 10).permute(0, 1, 2, 4, 3, 5).reshape(B, L, BR, 10, 22)
        rm_u = Rm.unfold(-1, 11, 10)  # [B, L, BR, 10, 11]
        r_tok = self.r_patch(torch.cat([r_u, rm_u.float()], dim=-1))
        r_tok = r_tok + self.phase_embed[None, None, :, None, :] + self.patch_pos[None, None, None, :, :]
        local_valid = rm_u.any(-1)  # [B, L, BR, 10]
        r_tok = torch.where(local_valid[..., None], r_tok, 0.0)

        # Patchify d: [B, L, BR, 10, 22]
        d_u = d.unfold(-1, 11, 10)
        dm_u = dm.unfold(-1, 11, 10)
        d_valid = dm_u.any(-1)
        d_feat = self.d_stem(torch.cat([d_u, dm_u.float()], dim=-1))
        d_feat = torch.where(d_valid[..., None], d_feat, 0.0)

        if self.arm == "S1-FUSE":
            r_tok = r_tok + torch.where(d_valid[..., None], self.d_fuse_proj(d_feat), 0.0)
            local_dt_inj = None
        else:
            local_dt_inj = torch.where(d_valid[..., None], self.delta_d_proj(d_feat), 0.0).reshape(B * L, BR * 10, 4)

        flat_tok = r_tok.reshape(B * L, BR * 10, WIDTH)
        flat_valid = local_valid.reshape(B * L, BR * 10)
        flat_out = self.local_block(flat_tok, flat_valid, dt_inject=local_dt_inj)
        tok_out = flat_out.reshape(B, L, BR, 10, WIDTH)

        # Pool per branch cleanly
        w_b = local_valid.float()[..., None]
        pooled = (tok_out * w_b).sum(dim=3) / w_b.sum(dim=3).clamp_min(1.0)  # [B, L, 2, 64]
        branch_valid = local_valid.any(-1)                                    # [B, L, 2]
        tok_valid = branch_valid.any(-1) & cyc_valid                          # [B, L]

        u_hist = self.cycle_proj(torch.cat([pooled.flatten(2), branch_valid.float()], dim=-1)) + self.cycle_pos[None]
        u_hist = torch.where(tok_valid[..., None], u_hist, 0.0)

        # Encode E: [B, L, 16] -> [B, L, 32]
        e_feat = self.e_stem(torch.cat([E, Em.float()], dim=-1))
        e_valid = Em.any(-1) & tok_valid
        e_feat = torch.where(e_valid[..., None], e_feat, 0.0)

        if self.arm in ("S1-FUSE", "S1-IntraDelta"):
            u_hist = u_hist + torch.where(e_valid[..., None], self.e_fuse_proj(e_feat), 0.0)
            hist_dt_inj = None
        else:
            e_dt = torch.where(e_valid[..., None], self.delta_e_proj(e_feat), 0.0)  # [B, L, 16]
            hist_dt_inj = e_dt.chunk(2, dim=-1)  # 2 * [B, L, 8]

        h = u_hist
        for idx, blk in enumerate(self.history_blocks):
            inj = None if hist_dt_inj is None else hist_dt_inj[idx]
            h = blk(h, tok_valid, dt_inject=inj)
        h = torch.where(tok_valid[..., None], self.history_norm(h), 0.0)

        w_c = tok_valid.float()[..., None]
        mean_h = (h * w_c).sum(dim=1) / w_c.sum(dim=1).clamp_min(1.0)
        slots = torch.arange(L, device=h.device)[None, :].expand(B, -1)
        last_idx = torch.where(tok_valid, slots, -1).max(dim=1).values
        last_h = h[torch.arange(B, device=h.device), last_idx.clamp_min(0)]
        last_h = torch.where((last_idx >= 0)[:, None], last_h, 0.0)
        z_prefix = self.pool_proj(torch.cat([mean_h, last_h], dim=-1))

        meta_emb = self.meta_enc(batch["qwen3_emb"], batch["static_meta"])
        return self.head(z_prefix, meta_emb, batch["physics_anchor"], batch["anchor_age"], batch["cutoff_s"])

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        return self.encode_and_predict(batch)

    def telemetry(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for k, v in self.local_block.mixer.last_telemetry.items():
            out[f"local_{k}"] = v
        for idx, blk in enumerate(self.history_blocks):
            for k, v in blk.mixer.last_telemetry.items():
                out[f"hist{idx}_{k}"] = v
        return out


class B8SR111Baseline(nn.Module):
    """Restored B8 baseline: SR-111 local (dt,B,C) from d + Meta + PhysicsAnchor + shared Direct head."""

    def __init__(self, seed: int = 42):
        super().__init__()
        with isolated_cpu_seed(_seed(seed, "b8_sr111_meta_anchor")):
            self.r_patch = nn.Sequential(nn.Linear(33, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH))
            self.d_patch = nn.Sequential(nn.Linear(22, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH))
            self.phase_embed = nn.Parameter(torch.empty(2, WIDTH).normal_(std=0.02))
            self.register_buffer("patch_pos", sinusoid(10, WIDTH))
            self.local_block = DeltaResidualBlock(d_state=4, expand=1, headdim=16, dropout=0.1)
            self.cycle_proj = nn.Linear(2 * WIDTH + 2, WIDTH)
            self.register_buffer("cycle_pos", sinusoid(PREFIX_LEN, WIDTH))
            self.history_blocks = nn.ModuleList([
                DeltaResidualBlock(d_state=16, expand=2, headdim=16, dropout=0.1) for _ in range(2)
            ])
            self.history_norm = nn.LayerNorm(WIDTH)
            self.pool_proj = nn.Linear(2 * WIDTH, WIDTH)
            self.meta_enc = MetaEncoder()
            self.head = DirectAnchoredTrajectoryHead()

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        R, Rm = batch["R"], batch["R_mask"]
        d, dm = batch["d"], batch["d_mask"]
        cyc_valid = batch["cycle_valid_mask"]
        B, L, BR, _, _ = R.shape

        r_u = R.unfold(-1, 11, 10).permute(0, 1, 2, 4, 3, 5).reshape(B, L, BR, 10, 22)
        rm_u = Rm.unfold(-1, 11, 10)
        d_u = d.unfold(-1, 11, 10)
        dm_u = dm.unfold(-1, 11, 10)
        local_valid = rm_u.any(-1)

        r_tok = self.r_patch(torch.cat([r_u, rm_u.float()], dim=-1)) + self.phase_embed[None, None, :, None, :] + self.patch_pos[None, None, None, :, :]
        d_tok = self.d_patch(torch.cat([d_u, dm_u.float()], dim=-1)) + self.phase_embed[None, None, :, None, :] + self.patch_pos[None, None, None, :, :]
        r_tok = torch.where(local_valid[..., None], r_tok, 0.0)
        d_tok = torch.where(dm_u.any(-1)[..., None], d_tok, r_tok)

        # SR-111 local routing: R supplies x,z; d supplies dt,B,C (strictly within SR-111 B8 baseline)
        flat_r = r_tok.reshape(B * L, BR * 10, WIDTH)
        flat_d = d_tok.reshape(B * L, BR * 10, WIDTH)
        flat_v = local_valid.reshape(B * L, BR * 10)

        mixer = self.local_block.mixer
        z, x, _, _, _ = mixer.project_xbc_dt(self.local_block.norm(flat_r), flat_v)
        _, _, B_ref, C_ref, dt_ref = mixer.project_xbc_dt(self.local_block.norm(flat_d), flat_v)
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = torch.where(flat_v[..., None], F.softplus(dt_ref.to(acc) + mixer.dt_bias.to(acc)), 0.0)
        y = dense_ssd(x.reshape(B * L, BR * 10, mixer.nheads, mixer.headdim), delta, -mixer.A_log.to(acc).exp(), B_ref, C_ref, mixer.D)
        out_loc = mixer.out_proj(mixer.norm(y.reshape(B * L, BR * 10, mixer.d_inner).to(x.dtype), z))
        tok_out = torch.where(flat_v[..., None], flat_r + self.local_block.dropout(out_loc), 0.0).reshape(B, L, BR, 10, WIDTH)

        w_b = local_valid.float()[..., None]
        pooled = (tok_out * w_b).sum(dim=3) / w_b.sum(dim=3).clamp_min(1.0)
        branch_valid = local_valid.any(-1)
        tok_valid = branch_valid.any(-1) & cyc_valid

        h = torch.where(tok_valid[..., None], self.cycle_proj(torch.cat([pooled.flatten(2), branch_valid.float()], dim=-1)) + self.cycle_pos[None], 0.0)
        for blk in self.history_blocks:
            h = blk(h, tok_valid)
        h = torch.where(tok_valid[..., None], self.history_norm(h), 0.0)

        w_c = tok_valid.float()[..., None]
        mean_h = (h * w_c).sum(dim=1) / w_c.sum(dim=1).clamp_min(1.0)
        slots = torch.arange(L, device=h.device)[None, :].expand(B, -1)
        last_idx = torch.where(tok_valid, slots, -1).max(dim=1).values
        last_h = h[torch.arange(B, device=h.device), last_idx.clamp_min(0)]
        last_h = torch.where((last_idx >= 0)[:, None], last_h, 0.0)
        z_prefix = self.pool_proj(torch.cat([mean_h, last_h], dim=-1))

        meta_emb = self.meta_enc(batch["qwen3_emb"], batch["static_meta"])
        return self.head(z_prefix, meta_emb, batch["physics_anchor"], batch["anchor_age"], batch["cutoff_s"])


class B0BatteryMFormerWrapper(nn.Module):
    """Official BatteryMFormer (seed2024 Li_ion config) taking causal historical SOH & CE/EE."""

    def __init__(self, seed: int = 42):
        super().__init__()
        bmf_root = str(REPO_ROOT / "baselines" / "BatteryMFormer")
        added = False
        if bmf_root not in sys.path:
            sys.path.insert(0, bmf_root)
            added = True
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from models.BatteryMFormer import Model as BMFModel
            cfg = SimpleNamespace(
                seq_len=1, top_k=2, early_cycle_threshold=100, pred_len=MAX_TARGET_LEN,
                d_model=128, d_ff=128, d_ffs=128, d_llm=1024, n_heads=8,
                e_layers=2, e_layers2=3, d_layers=4, dropout=0.2,
                kernel_size=10, activation="gelu", factor=1,
                charge_discharge_length=300, k_dim=512, enc_in=3,
                num_query=8, cnn_channels=16, stride=10, num_slots=64,
                temperature=1.0, num_segments=50,
            )
            with isolated_cpu_seed(_seed(seed, "b0_official_bmf")):
                self.inner = BMFModel(cfg)
        finally:
            if added and bmf_root in sys.path:
                sys.path.remove(bmf_root)

    def forward(self, batch: Dict[str, Any], return_losses: bool = False):
        age_emb = batch["qwen3_emb"].unsqueeze(1)  # [B, 1, 1024]
        soh_norm_target = torch.where(batch["pred_mask"], (batch["soh_target"] - 0.8) / 0.2, 0.0)
        mask_f = batch["pred_mask"].float()
        if self.training and return_losses:
            out_n, rec_loss, _, align_loss, _ = self.inner(
                cycle_curve_data=batch["b0_curves"],
                curve_attn_mask=batch["b0_mask"],
                soh_trajectory=soh_norm_target,
                trajectory_mask=mask_f,
                aging_condition_embedding=age_emb,
                soc_input=batch["b0_soc"],
                soh_input=batch["b0_soh_input"],
                cycle_level_features=batch["b0_ce_ee"],
                life_labels=batch["eol_cycle_number"].float(),
            )
            return out_n * 0.2 + 0.8, out_n, rec_loss, align_loss, soh_norm_target, mask_f
        out_n = self.inner(
            cycle_curve_data=batch["b0_curves"],
            curve_attn_mask=batch["b0_mask"],
            soh_trajectory=soh_norm_target,
            trajectory_mask=mask_f,
            aging_condition_embedding=age_emb,
            soc_input=batch["b0_soc"],
            soh_input=batch["b0_soh_input"],
            cycle_level_features=batch["b0_ce_ee"],
        )
        return out_n * 0.2 + 0.8


def build_phase1_arm(arm: str, seed: int = 42) -> nn.Module:
    canonical = {"S1-IntraΔ": "S1-IntraDelta", "S1-BiΔ": "S1-BiDelta"}.get(arm, arm)
    if canonical == "B0":
        return B0BatteryMFormerWrapper(seed=seed)
    if canonical == "B8":
        return B8SR111Baseline(seed=seed)
    if canonical in S1_ARMS:
        return BiRoleS1Model(arm=canonical, seed=seed)
    raise ValueError(f"Unknown Phase 1 arm: {arm!r}")
