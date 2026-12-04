"""OC-Mamba V3 full model with completely frozen Route-10 Anchor pathway and shared Change Head."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import torch
from torch import nn

from scripts.eo_ddssm_p1b import router as p1b_router
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from . import common as c
from .ssm import OCMambaChangeSSM


class OCChangeReadoutHead(nn.Module):
    """Shared Change Readout Head reusing Route-10's 6 time basis functions."""

    SUMMARY_DIM = m_r3.FutureReadoutHead.SUMMARY_DIM  # 128
    POOLED_STATE_DIM = c.STATE_TOTAL_DIM * 2  # 36 = concat(mean_valid(x_seq), last_valid(x_seq))

    def __init__(self, *, init_seed: int = 2024) -> None:
        super().__init__()
        self.init_seed = int(init_seed)
        self.state_proj = nn.Sequential(
            nn.Linear(self.POOLED_STATE_DIM, self.SUMMARY_DIM),
            nn.SiLU(),
        )
        self.query_mlp = nn.Sequential(
            nn.Linear(self.SUMMARY_DIM + 1 + 6, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1, bias=False),
        )
        self.register_buffer("query_records", torch.tensor(m_r3.QUERY_RECORDS_NP, dtype=torch.float32), persistent=True)
        m_r3._init_sequential(self.state_proj, self.init_seed, "oc_v3_head.state_proj")
        m_r3._init_sequential(self.query_mlp, self.init_seed, "oc_v3_head.query_mlp")

    @staticmethod
    def pool_state_sequence(x_seq: torch.Tensor, record_valid: torch.Tensor) -> torch.Tensor:
        b, k, dim = x_seq.shape
        dtype = x_seq.dtype
        device = x_seq.device
        clean_x = torch.where(record_valid.unsqueeze(-1), x_seq, torch.zeros_like(x_seq))
        cnt = record_valid.sum(dim=1)
        any_valid = cnt > 0
        mean_x = clean_x.sum(dim=1) / cnt.clamp_min(1).to(dtype=dtype).unsqueeze(-1)
        mean_x = torch.where(any_valid.unsqueeze(-1), mean_x, torch.zeros_like(mean_x))

        pos = torch.arange(k, device=device, dtype=torch.long).view(1, k)
        last_idx = torch.where(record_valid, pos, torch.full_like(pos, -1)).amax(dim=1).clamp_min(0)
        last_x = clean_x.gather(1, last_idx.view(b, 1, 1).expand(b, 1, dim)).squeeze(1)
        last_x = torch.where(any_valid.unsqueeze(-1), last_x, torch.zeros_like(last_x))
        return torch.cat((mean_x, last_x), dim=-1)

    @staticmethod
    def apply_state_intervention(
        S_x: torch.Tensor,
        *,
        replace_dr_mean: torch.Tensor | None = None,
        replace_z_mean: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if replace_dr_mean is None and replace_z_mean is None:
            return S_x
        out = S_x.clone()
        b = out.shape[0]
        if replace_dr_mean is not None:
            dr = replace_dr_mean.to(device=out.device, dtype=out.dtype).view(1, 4).expand(b, 4)
            out[:, [0, 1, 18, 19]] = dr
        if replace_z_mean is not None:
            zm = replace_z_mean.to(device=out.device, dtype=out.dtype).view(1, 32).expand(b, 32)
            out[:, 2:18] = zm[:, :16]
            out[:, 20:36] = zm[:, 16:]
        return out

    def forward(
        self,
        x_seq: torch.Tensor,
        record_valid: torch.Tensor,
        a0_encoded: torch.Tensor,
        cutoff: int,
        *,
        replace_dr_mean: torch.Tensor | None = None,
        replace_z_mean: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        if cutoff not in c.CUTOFFS:
            raise ValueError(f"cutoff must be one of {c.CUTOFFS}, got {cutoff}")
        S_x = self.pool_state_sequence(x_seq, record_valid)
        S_x_eff = self.apply_state_intervention(
            S_x,
            replace_dr_mean=replace_dr_mean,
            replace_z_mean=replace_z_mean,
        )
        summary = self.state_proj(S_x_eff)  # [B, 128]
        t_vals = (self.query_records.to(dtype=summary.dtype) - float(cutoff)) / 1000.0
        t_b = t_vals.unsqueeze(0).expand(summary.shape[0], -1)
        tf = m_r3.FutureReadoutHead.build_time_features(t_b)
        n_q = t_b.shape[1]
        inp = torch.cat(
            (
                summary[:, None, :].expand(-1, n_q, -1),
                a0_encoded[:, None, None].expand(-1, n_q, -1),
                tf,
            ),
            dim=-1,
        )
        f_t = self.query_mlp(inp).squeeze(-1)

        t0 = torch.zeros((summary.shape[0], 1), device=summary.device, dtype=summary.dtype)
        tf0 = m_r3.FutureReadoutHead.build_time_features(t0)
        inp0 = torch.cat((summary.unsqueeze(1), a0_encoded.view(-1, 1, 1), tf0), dim=-1)
        f_0 = self.query_mlp(inp0).squeeze(-1)
        delta = f_t - f_0
        return {
            "delta": delta,
            "S_x": S_x,
            "S_x_eff": S_x_eff,
            "H_change": summary,
        }


class OCMambaV3Model(nn.Module):
    """Frozen Route-10 Anchor backbone + trainable Change SSM/Head for V3-A1 and V3-A2."""

    def __init__(
        self,
        arm: str,
        calibration: Mapping[str, Any],
        r10_ckpt_path: Path | str,
        *,
        seed: int = 2024,
    ) -> None:
        super().__init__()
        if arm not in c.NEW_ARMS:
            raise ValueError(f"Unsupported trainable arm {arm!r}; expected {c.NEW_ARMS}")
        self.arm = str(arm)
        self.seed = int(seed)
        self.ssm_mode = "input_driven" if self.arm == "V3-A1" else "innovation_constrained"

        # 1. Completely frozen historical Route-10 backbone
        r10 = p1b_router.P1BAsymmetricModel("Route-10", calibration, seed=self.seed)
        ckpt = torch.load(r10_ckpt_path, map_location="cpu", weights_only=False)
        r10.core.load_state_dict(ckpt["model"], strict=True)
        r10.eval()
        for p in r10.parameters():
            p.requires_grad_(False)
        self.frozen_anchor_model = r10

        # 2. Trainable Change pathway (strictly symmetric between V3-A1 and V3-A2)
        self.change_ssm = OCMambaChangeSSM(mode=self.ssm_mode, init_seed=self.seed)
        self.change_head = OCChangeReadoutHead(init_seed=self.seed)

    def train(self, mode: bool = True) -> "OCMambaV3Model":
        super().train(mode)
        # Hard guard: frozen Route-10 Anchor pathway remains strictly in eval() always
        self.frozen_anchor_model.eval()
        return self

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        for name, p in self.named_parameters():
            if not name.startswith("frozen_anchor_model.") and p.requires_grad:
                yield p

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("frozen_anchor_model.")}

    def load_trainable_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad_missing = [k for k in missing if not k.startswith("frozen_anchor_model.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Trainable state mismatch: missing={bad_missing}, unexpected={unexpected}")

    def parameter_breakdown(self) -> Dict[str, Any]:
        frozen_total = int(sum(p.numel() for p in self.frozen_anchor_model.parameters()))
        frozen_req = int(sum(p.numel() for p in self.frozen_anchor_model.parameters() if p.requires_grad))
        tr_ssm = int(sum(p.numel() for p in self.change_ssm.parameters() if p.requires_grad))
        tr_head = int(sum(p.numel() for p in self.change_head.parameters() if p.requires_grad))
        tr_total = int(sum(p.numel() for p in self.trainable_parameters()))
        return {
            "arm": self.arm,
            "ssm_mode": self.ssm_mode,
            "frozen_anchor_params": frozen_total,
            "frozen_requires_grad_params": frozen_req,
            "trainable_ssm_params": tr_ssm,
            "trainable_head_params": tr_head,
            "trainable_total_params": tr_total,
            "total_params": frozen_total + tr_total,
        }

    @staticmethod
    def slice_prefix_inputs(forward_inputs: Mapping[str, torch.Tensor], cutoff: int) -> Dict[str, torch.Tensor]:
        return {
            k: (v[:, :cutoff] if v.ndim >= 2 and v.shape[1] >= cutoff and k in m_r3.obs_r2.RECORD_AXIS_KEYS else v)
            for k, v in forward_inputs.items()
        }

    @torch.no_grad()
    def extract_frozen_anchor_bundle(
        self,
        forward_inputs: Mapping[str, torch.Tensor],
        cutoffs: tuple[int, ...] | list[int] = c.CUTOFFS,
    ) -> Dict[str, Any]:
        """Execute frozen Route-10 strictly under eval() + no_grad() to obtain tokens_h0, rv, a0[K], a1[K]."""
        self.frozen_anchor_model.eval()
        enc = self.frozen_anchor_model.encode_views(forward_inputs)
        a0_by_k: Dict[int, torch.Tensor] = {}
        a1_by_k: Dict[int, torch.Tensor] = {}
        head = self.frozen_anchor_model.core.head
        mod2 = self.frozen_anchor_model.core.module2
        for k in cutoffs:
            rv_k = enc["record_valid"][:, :k]
            m2_0 = mod2(enc["tokens_h0"][:, :k], rv_k)
            m2_1 = mod2(enc["tokens_h1"][:, :k], rv_k)
            h0 = head.summarize(m2_0["y1"], rv_k)
            h1 = head.summarize(m2_1["y1"], rv_k)
            a0_by_k[int(k)] = head.anchor_mlp(h0).squeeze(-1)
            a1_by_k[int(k)] = head.anchor_mlp(h1).squeeze(-1)
        return {
            "tokens_h0": enc["tokens_h0"],
            "record_valid": enc["record_valid"],
            "a0_by_k": a0_by_k,
            "a1_by_k": a1_by_k,
        }

    def forecast_from_frozen_bundle(
        self,
        bundle: Mapping[str, Any],
        forward_inputs: Mapping[str, torch.Tensor],
        cutoff: int,
        *,
        override_obs_mask: torch.Tensor | None = None,
        override_innov_mask: torch.Tensor | None = None,
        use_sequential_scan: bool = False,
        replace_dr_mean: torch.Tensor | None = None,
        replace_z_mean: torch.Tensor | None = None,
    ) -> Dict[str, Any]:
        k = int(cutoff)
        tok_h0 = bundle["tokens_h0"][:, :k]
        rv = bundle["record_valid"][:, :k]
        a0 = bundle["a0_by_k"][k]
        a1 = bundle["a1_by_k"][k]
        prefix_in = self.slice_prefix_inputs(forward_inputs, k)
        obs_m = override_obs_mask[:, :k] if override_obs_mask is not None else None
        inn_m = override_innov_mask[:, :k] if override_innov_mask is not None else None

        ssm_out = self.change_ssm(
            tok_h0,
            rv,
            prefix_in,
            override_obs_mask=obs_m,
            override_innov_mask=inn_m,
            use_sequential_scan=use_sequential_scan,
        )
        head_out = self.change_head(
            ssm_out["x_seq"],
            rv,
            a0,
            k,
            replace_dr_mean=replace_dr_mean,
            replace_z_mean=replace_z_mean,
        )
        queries = a1.unsqueeze(-1) + head_out["delta"]
        return {
            "anchor": a1,
            "a0": a0,
            "a1": a1,
            "delta": head_out["delta"],
            "queries": queries,
            "S_x": head_out["S_x"],
            "S_x_eff": head_out["S_x_eff"],
            "H_change": head_out["H_change"],
            "ssm_out": ssm_out,
        }

    def forward(
        self,
        forward_inputs: Mapping[str, torch.Tensor],
        cutoff: int | None = None,
        *,
        override_obs_mask: torch.Tensor | None = None,
        override_innov_mask: torch.Tensor | None = None,
        use_sequential_scan: bool = False,
        replace_dr_mean: torch.Tensor | None = None,
        replace_z_mean: torch.Tensor | None = None,
    ) -> Dict[str, Any]:
        k_in = int(forward_inputs["q"].shape[1])
        k = k_in if cutoff is None else int(cutoff)
        if k > k_in:
            raise ValueError(f"Requested cutoff {k} > input length {k_in}")
        prefix_in = self.slice_prefix_inputs(forward_inputs, k) if k != k_in else forward_inputs
        bundle = self.extract_frozen_anchor_bundle(prefix_in, cutoffs=(k,))
        return self.forecast_from_frozen_bundle(
            bundle,
            prefix_in,
            k,
            override_obs_mask=override_obs_mask,
            override_innov_mask=override_innov_mask,
            use_sequential_scan=use_sequential_scan,
            replace_dr_mean=replace_dr_mean,
            replace_z_mean=replace_z_mean,
        )
