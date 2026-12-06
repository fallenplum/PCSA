"""Unified Phase B model family (Clean-Base, Static-Align-Abs, Static-Align-ETC, Static-Align-CTE) and B2 loss."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn

from scripts.common_flow_state_encoder_factorial.model import PooledStateDynamicsFlow
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.state_dynamics_shared_flow.model import flow
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed
from scripts.cd_mamba_v5_gate import common as vc
from scripts.cd_mamba_v5_gate import phase_b_data as pbd

PHASE_B_ARMS: Tuple[str, ...] = (
    "Clean-Base",
    "Static-Align-Abs",
    "Static-Align-ETC",
    "Static-Align-CTE",
)
ALIGN_ARMS: Tuple[str, ...] = (
    "Static-Align-Abs",
    "Static-Align-ETC",
    "Static-Align-CTE",
)
RES_GATE_MAX = 0.25


class StaticGridEncoder(nn.Module):
    """Parameter-matched 1D Conv + 4-band masked pool over fixed physical grid [B, 4, 64]."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(8, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.GELU(),
        )

    def forward(self, x_std: torch.Tensor, m_common: torch.Tensor) -> torch.Tensor:
        """Encode [B, 4, 64] masked grid into [B, 16] cleanly with zero outside-mask values."""
        m_f = m_common.to(x_std.dtype)
        x_safe = torch.where(m_common, x_std, 0.0)
        inp = torch.cat((x_safe, m_f), dim=1)  # [B, 8, 64]
        h = self.conv(inp)                      # [B, 16, 64]
        band_m = m_f.any(dim=1, keepdim=True)   # [B, 1, 64] bool-float across 4 grid channels
        # Pool over 4 fixed physical bands [0:16, 16:32, 32:48, 48:64]
        bands = []
        for b in range(4):
            sl = slice(b * 16, (b + 1) * 16)
            bm = band_m[:, :, sl]
            hb = (h[:, :, sl] * bm).sum(dim=-1) / bm.sum(dim=-1).clamp_min(1.0)
            bands.append(hb)
        feat = torch.cat(bands, dim=-1)         # [B, 64]
        any_valid = m_common.flatten(1).any(dim=1, keepdim=True).to(x_std.dtype)
        return self.proj(feat) * any_valid


class CDMambaV5StaticModel(PooledStateDynamicsFlow):
    """Streamlined Phase B model: B1 path-length-removed Clean-Base + strict matched Static-Align arms."""

    def __init__(self, arm: str, seed: int = 2024) -> None:
        if arm not in PHASE_B_ARMS:
            raise ValueError(f"Unknown Phase B arm {arm!r}; expected {PHASE_B_ARMS}")
        super().__init__(backbone="M", seed=int(seed), require_canonical=False)
        self.arm = arm
        self.seed_id = int(seed)

        # B1: Remove L1 path lengths -> cycle_projection takes 130 inputs [h_chg(64), h_dis(64), phase_valid(2)]
        with isolated_cpu_seed(_seed(int(seed), "cd_v5_clean_proj")):
            self.cycle_projection = nn.Linear(130, 64)

        if arm in ALIGN_ARMS:
            with isolated_cpu_seed(_seed(int(seed), "cd_v5_static_align")):
                self.grid_encoder = StaticGridEncoder(hidden=16)
                self.res_state_head = nn.Linear(16, 16)
                self.res_cond_head = nn.Linear(16, 16)
                with torch.no_grad():
                    nn.init.normal_(self.res_state_head.weight, std=0.01)
                    nn.init.zeros_(self.res_state_head.bias)
                    nn.init.normal_(self.res_cond_head.weight, std=0.01)
                    nn.init.zeros_(self.res_cond_head.bias)

    def local_encode(self, raw: torch.Tensor, point_mask: torch.Tensor, cutoff: int):
        if raw.shape[1:] != (100, 2, 150, 3) or point_mask.dtype != torch.bool:
            raise ValueError("FIXED_INPUT_GEOMETRY_REQUIRED")
        allowed = torch.arange(100, device=raw.device)[None, :, None, None] < cutoff
        mask = point_mask & allowed
        raw = torch.where(mask[..., None], raw, 0.0)
        tokens, valid = self.frontend(raw, mask, None, None)
        shape = tokens.shape
        tokens = self.local(tokens.reshape(-1, 15, 64), valid.reshape(-1, 15)).reshape(shape)
        pooled = (tokens * valid[..., None]).sum(-2) / valid.sum(-1).clamp_min(1)[..., None]
        phase_valid = mask.any(-1)
        # B1: Omit path lengths completely!
        e = self.cycle_projection(torch.cat((pooled.flatten(2), phase_valid.to(raw.dtype)), dim=-1))
        v = phase_valid.any(-1)
        e = torch.where(v[..., None], e, 0.0)
        return e[:, :cutoff], v[:, :cutoff], mask[:, :cutoff].float().mean(-1)

    def encode_static_diff(
        self,
        x_obs: torch.Tensor,
        x_ref: torch.Tensor,
        m_common: torch.Tensor,
        mu_obs: torch.Tensor,
        std_obs: torch.Tensor,
        zero_static_ablation: bool = False,
    ) -> torch.Tensor:
        """Compute [B, 16] static alignment representation matching Abs / ETC / CTE strictly."""
        if zero_static_ablation or self.arm == "Clean-Base":
            return x_obs.new_zeros(x_obs.shape[0], 16)

        mu = mu_obs.view(1, 4, 1).to(dtype=x_obs.dtype, device=x_obs.device)
        sd = std_obs.view(1, 4, 1).to(dtype=x_obs.dtype, device=x_obs.device)
        x_obs_safe = torch.where(m_common, x_obs, 0.0)
        x_ref_safe = torch.where(m_common, x_ref, 0.0)

        if self.arm == "Static-Align-Abs":
            x_obs_std = torch.where(m_common, (x_obs_safe - mu) / sd, 0.0)
            return self.grid_encoder(x_obs_std, m_common)

        if self.arm == "Static-Align-ETC":
            x_obs_std = torch.where(m_common, (x_obs_safe - mu) / sd, 0.0)
            x_ref_std = torch.where(m_common, (x_ref_safe - mu) / sd, 0.0)
            return self.grid_encoder(x_obs_std, m_common) - self.grid_encoder(x_ref_std, m_common)

        if self.arm == "Static-Align-CTE":
            # Same standardized space difference (no double mean subtraction)
            delta_std = torch.where(m_common, (x_obs_safe - x_ref_safe) / sd, 0.0)
            zeros = torch.zeros_like(delta_std)
            return self.grid_encoder(delta_std, m_common) - self.grid_encoder(zeros, m_common)

        raise RuntimeError(f"Unhandled arm {self.arm!r}")

    def forward(
        self,
        raw: torch.Tensor,
        point_mask: torch.Tensor,
        query_records: Optional[torch.Tensor] = None,
        cutoff: int = 100,
        *,
        x_obs: Optional[torch.Tensor] = None,
        x_ref: Optional[torch.Tensor] = None,
        m_common: Optional[torch.Tensor] = None,
        mu_obs: Optional[torch.Tensor] = None,
        std_obs: Optional[torch.Tensor] = None,
        zero_static_ablation: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if cutoff not in pbd.CUTOFFS:
            raise ValueError(f"UNREGISTERED_CUTOFF {cutoff}")
        e, valid, _ = self.local_encode(raw, point_mask, cutoff)
        x = torch.where(valid[..., None], e + self.record_position[None, :cutoff], 0.0)
        for block in self.condition_blocks:
            x = block(x, valid)
        x = torch.where(valid[..., None], self.condition_norm(x), 0.0)
        mean = x.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        indices = torch.where(valid, torch.arange(cutoff, device=x.device)[None], -1).max(-1).values
        last = x[torch.arange(len(x), device=x.device), indices.clamp_min(0)]
        last = torch.where((indices >= 0)[:, None], last, 0.0)
        summary = torch.cat((mean, last), dim=-1)

        cond_base = self.condition_pool(summary)
        state_raw = self.state_projection(summary)
        state_anchor = state_raw.tanh()

        # Anchor path: 100% pure Clean-Base (zero static differential influence on Anchor)
        anchor = self.anchor_head(torch.cat((state_anchor, cond_base), dim=-1)).squeeze(-1)

        if self.arm == "Clean-Base":
            d_static = raw.new_zeros(raw.shape[0], 16)
            state_chg = state_anchor
            cond_chg = cond_base
        else:
            if x_obs is None or x_ref is None or m_common is None or mu_obs is None or std_obs is None:
                raise ValueError(f"{self.arm} requires static grid tensors x_obs, x_ref, m_common, mu_obs, std_obs")
            d_static = self.encode_static_diff(
                x_obs, x_ref, m_common, mu_obs, std_obs, zero_static_ablation=zero_static_ablation
            )
            res_state = RES_GATE_MAX * torch.tanh(self.res_state_head(d_static))
            res_cond = RES_GATE_MAX * torch.tanh(self.res_cond_head(d_static))
            state_chg = (state_raw + res_state).tanh()
            cond_chg = cond_base + res_cond

        future_theta = self.generator_f(cond_chg)
        q = self.query_records if query_records is None else torch.as_tensor(query_records, device=raw.device)
        if q.ndim != 1 or not bool(torch.isfinite(q).all()) or not bool((q >= cutoff).all()):
            raise ValueError("KNOWN_FUTURE_QUERY_REQUIRED")
        tau = (q.to(raw.dtype) - cutoff) / 1000.0
        future = flow(state_chg[:, None], tau[None, :, None], (future_theta[0][:, None], future_theta[1][:, None]))
        change_hat = self.decoder(future).squeeze(-1) - self.decoder(state_chg).squeeze(-1)[:, None]
        change_hat = torch.where((q == cutoff)[None], 0.0, change_hat)
        queries = anchor[:, None] + change_hat

        return {
            "queries": queries,
            "anchor": anchor,
            "change": change_hat,
            "d_static": d_static,
        }


def build_phase_b_model(arm: str, seed: int) -> Tuple[CDMambaV5StaticModel, Dict[str, Any]]:
    model = CDMambaV5StaticModel(arm=arm, seed=int(seed))
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {
        "arm": arm,
        "seed": int(seed),
        "parameters": int(n_params),
        "trainable_parameters": int(n_train),
        "initial_state_sha256": parameter_hash(model),
    }


def extract_phase_b_inputs(
    pack: Mapping[str, np.ndarray],
    static_cache: Optional[Mapping[str, np.ndarray]],
    scales: Optional[Mapping[str, Any]],
    sl: Any,
    cutoff: int,
    device: torch.device,
    *,
    arm: str,
) -> Dict[str, Any]:
    raw_b = np.asarray(pack["raw"][sl], dtype=np.float32)
    pm_b = np.asarray(pack["point_mask"][sl], dtype=bool)
    out: Dict[str, Any] = {
        "raw": torch.as_tensor(raw_b, device=device),
        "point_mask": torch.as_tensor(pm_b, device=device),
    }
    if arm != "Clean-Base":
        assert static_cache is not None and scales is not None
        c_idx = pbd.CUTOFFS.index(int(cutoff))
        out["x_obs"] = torch.as_tensor(np.asarray(static_cache["x_obs"][sl, c_idx], dtype=np.float32), device=device)
        out["x_ref"] = torch.as_tensor(np.asarray(static_cache["x_ref"][sl], dtype=np.float32), device=device)
        out["m_common"] = torch.as_tensor(np.asarray(static_cache["m_common"][sl, c_idx], dtype=bool), device=device)
        out["mu_obs"] = torch.as_tensor(scales["mu_obs"], dtype=torch.float32, device=device)
        out["std_obs"] = torch.as_tensor(scales["std_obs"], dtype=torch.float32, device=device)
    return out


def compute_b2_loss(
    model: CDMambaV5StaticModel,
    train_pack: Mapping[str, np.ndarray],
    static_cache: Optional[Mapping[str, np.ndarray]],
    scales: Optional[Mapping[str, Any]],
    mb_idx: np.ndarray,
    aux_cutoff: int,
    q_den: int,
    a_den: int,
    b_den: int,
    aux_q_den: int,
    aux_a_den: int,
    aux_b_den: int,
    device: torch.device,
    *,
    alpha: float = 1.0,
    beta: float = 0.25,
    aux_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Unified B2 supervision: L_full + alpha*L_A + beta*L_B on main K=100 + aux_weight * aux_cutoff."""
    qidx = np.asarray(train_pack["query_records"], dtype=np.int64) - 1
    qr = torch.as_tensor(train_pack["query_records"], device=device)

    ft_np = np.asarray(train_pack["target_encoded"][mb_idx][:, qidx], dtype=np.float32)
    fm_np = np.asarray(train_pack["loss_mask"][mb_idx][:, qidx], dtype=bool)
    ft = torch.as_tensor(np.where(fm_np, ft_np, 0.0), device=device)
    fm = torch.as_tensor(fm_np, device=device)

    # Main cutoff = 100
    at_np = np.asarray(train_pack["anchor_label_encoded"][mb_idx], dtype=np.float32)
    am_np = np.asarray(train_pack["anchor_capacity_state"][mb_idx] == 1, dtype=bool)
    at = torch.as_tensor(np.where(am_np, at_np, 0.0), device=device)
    am = torch.as_tensor(am_np, device=device)
    bm = fm & am[:, None]
    bt = ft - at[:, None]

    inp_main = extract_phase_b_inputs(train_pack, static_cache, scales, mb_idx, 100, device, arm=model.arm)
    out_main = model(**inp_main, query_records=qr, cutoff=100)
    l_full = ((torch.where(fm, out_main["queries"].float(), 0.0) - ft) ** 2).sum() / max(int(q_den), 1)
    l_A = ((torch.where(am, out_main["anchor"].float(), 0.0) - at) ** 2).sum() / max(int(a_den), 1)
    l_B = ((torch.where(bm, out_main["change"].float(), 0.0) - torch.where(bm, bt, 0.0)) ** 2).sum() / max(int(b_den), 1)
    main_loss = l_full + alpha * l_A + beta * l_B

    # Aux cutoff in (40, 60, 80)
    aux_at_np = np.asarray(train_pack["target_encoded"][mb_idx, aux_cutoff - 1], dtype=np.float32)
    aux_am_np = np.asarray(train_pack["capacity_state"][mb_idx, aux_cutoff - 1] == 1, dtype=bool)
    aux_at = torch.as_tensor(np.where(aux_am_np, aux_at_np, 0.0), device=device)
    aux_am = torch.as_tensor(aux_am_np, device=device)
    aux_bm = fm & aux_am[:, None]
    aux_bt = ft - aux_at[:, None]

    inp_aux = extract_phase_b_inputs(train_pack, static_cache, scales, mb_idx, aux_cutoff, device, arm=model.arm)
    out_aux = model(**inp_aux, query_records=qr, cutoff=aux_cutoff)
    aux_l_full = ((torch.where(fm, out_aux["queries"].float(), 0.0) - ft) ** 2).sum() / max(int(aux_q_den), 1)
    aux_l_A = ((torch.where(aux_am, out_aux["anchor"].float(), 0.0) - aux_at) ** 2).sum() / max(int(aux_a_den), 1)
    aux_l_B = ((torch.where(aux_bm, out_aux["change"].float(), 0.0) - torch.where(aux_bm, aux_bt, 0.0)) ** 2).sum() / max(int(aux_b_den), 1)
    aux_loss = aux_weight * (aux_l_full + alpha * aux_l_A + beta * aux_l_B)

    tot = main_loss + aux_loss
    return tot, {
        "main_loss": float(main_loss.detach().item()),
        "l_full": float(l_full.detach().item()),
        "l_A": float(l_A.detach().item()),
        "l_B": float(l_B.detach().item()),
        "aux_loss": float(aux_loss.detach().item()),
    }
