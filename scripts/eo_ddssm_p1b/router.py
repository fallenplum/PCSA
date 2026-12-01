"""P1-B asymmetric electrochemical feedback router with single-pass Module 1 observer reuse."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.shared_degradation_state_v1.data import ROOT

P1B_SPEC_VERSION = "eo_ddssm_p1b_preflight_v1"
P1B_RESEARCH_DIR = ROOT / "research" / "eo_ddssm_p1b"
P1B_EXPECTED_PARAMS = 101459
P1B_LAMBDA_V = 0.0

P1B_ARMS: Tuple[Dict[str, Any], ...] = (
    {
        "arm": "Route-11",
        "anchor_view": 1,
        "change_view": 1,
        "needs_h0": False,
        "needs_h1": True,
        "degenerate_p1a_arm": "M10-NoVoltageLoss",
        "description": "a1 + D1 (single-view H1, strictly degenerates to M10-NoVoltageLoss with lambda_V=0).",
    },
    {
        "arm": "Route-00",
        "anchor_view": 0,
        "change_view": 0,
        "needs_h0": True,
        "needs_h1": False,
        "degenerate_p1a_arm": "M10-DoubleOff",
        "description": "a0 + D0 (single-view H0, strictly degenerates to M10-DoubleOff with lambda_V=0).",
    },
    {
        "arm": "Route-10",
        "anchor_view": 1,
        "change_view": 0,
        "needs_h0": True,
        "needs_h1": True,
        "degenerate_p1a_arm": None,
        "description": "a1 + D0 (Anchor from feedback-ON H1, Change D0=f(H0,a0,t)-f(H0,a0,0) from feedback-OFF H0).",
    },
    {
        "arm": "Route-01",
        "anchor_view": 0,
        "change_view": 1,
        "needs_h0": True,
        "needs_h1": True,
        "degenerate_p1a_arm": None,
        "description": "a0 + D1 (Anchor from feedback-OFF H0, Change D1=f(H1,a1,t)-f(H1,a1,0) from feedback-ON H1).",
    },
)
P1B_ARM_BY_NAME: Dict[str, Dict[str, Any]] = {a["arm"]: a for a in P1B_ARMS}
P1B_ARM_NAMES: Tuple[str, ...] = tuple(a["arm"] for a in P1B_ARMS)


def head_delta_at_t(
    head: m_r3.FutureReadoutHead,
    summary: torch.Tensor,
    anchor: torch.Tensor,
    t_vals: torch.Tensor,
    *,
    time_mode: str = "original",
) -> torch.Tensor:
    """Evaluate exact ``D(H, a, t) = f(H, a, t) - f(H, a, 0)`` preserving full autograd through ``H`` and ``a``."""
    if t_vals.ndim == 1:
        t_b = t_vals.unsqueeze(0).expand(summary.shape[0], -1)
    elif t_vals.ndim == 2:
        t_b = t_vals
    else:
        raise ValueError(f"t_vals must be 1D or 2D, got {tuple(t_vals.shape)}")
    tf = head.build_time_features(t_b)
    if time_mode == "no_sin":
        tf = tf.clone()
        tf[..., 2] = 0.0
    elif time_mode != "original":
        raise ValueError(f"unknown time_mode={time_mode!r}")
    n_q = t_b.shape[1]
    inp = torch.cat(
        (
            summary[:, None, :].expand(-1, n_q, -1),
            anchor[:, None, None].expand(-1, n_q, -1),
            tf,
        ),
        dim=-1,
    )
    f_t = head.query_mlp(inp).squeeze(-1)

    t0 = torch.zeros((summary.shape[0], 1), device=summary.device, dtype=summary.dtype)
    tf0 = head.build_time_features(t0)
    inp0 = torch.cat((summary.unsqueeze(1), anchor.view(-1, 1, 1), tf0), dim=-1)
    f_0 = head.query_mlp(inp0).squeeze(-1)
    return f_t - f_0


class KRHNoKneeDynamics(nn.Module):
    """Native-SOH kinetic readout without a free knee term.

    The controller reads the feedback-off H0 and endogenous encoded a0.  Its
    output is interpreted in native SOH units, then converted to encoded
    query deltas before being added to the encoded anchor.  The transition is
    D_native(0)=0 by construction.  r_d and r_l are non-negative through
    softplus, while b is signed.
    """

    def __init__(self, *, init_seed: int = 2024) -> None:
        super().__init__()
        self.controller = nn.Sequential(
            nn.Linear(m_r3.FutureReadoutHead.SUMMARY_DIM + 1, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )
        m_r3._init_sequential(self.controller, init_seed, "krh_no_knee_controller")
        self.register_buffer("tau_r", torch.tensor(0.15, dtype=torch.float32), persistent=True)
        self.register_buffer("tau_d", torch.tensor(0.5, dtype=torch.float32), persistent=True)

    NATIVE_OFFSET = 0.8
    NATIVE_SCALE = 0.2

    def raw_parameters(self, h0: torch.Tensor, a0_encoded: torch.Tensor) -> torch.Tensor:
        return self.controller(torch.cat((h0, a0_encoded.unsqueeze(-1)), dim=-1))

    def native_parameters(self, h0: torch.Tensor, a0_encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.raw_parameters(h0, a0_encoded)
        b = raw[..., 0]
        r_d = F.softplus(raw[..., 1])
        r_l = F.softplus(raw[..., 2])
        return b, r_d, r_l

    def native_delta(self, h0: torch.Tensor, a0_encoded: torch.Tensor, t_vals: torch.Tensor) -> torch.Tensor:
        if t_vals.ndim == 1:
            tb = t_vals.unsqueeze(0).expand(h0.shape[0], -1)
        elif t_vals.ndim == 2:
            tb = t_vals
        else:
            raise ValueError("t_vals must be 1D or 2D")
        b, r_d, r_l = self.native_parameters(h0, a0_encoded)
        tau_r = self.tau_r.to(dtype=h0.dtype, device=h0.device)
        tau_d = self.tau_d.to(dtype=h0.dtype, device=h0.device)
        tr = (1.0 - (1.0 - (tb / tau_r).clamp(min=0.0, max=1.0)).square())
        td = -2.0 * r_d.unsqueeze(-1) * tau_d * (torch.sqrt(1.0 + tb / tau_d) - 1.0)
        tl = -r_l.unsqueeze(-1) * tb
        return b.unsqueeze(-1) * tr + td + tl

    def encoded_delta(self, h0: torch.Tensor, a0_encoded: torch.Tensor, t_vals: torch.Tensor) -> torch.Tensor:
        return self.native_delta(h0, a0_encoded, t_vals) / torch.tensor(self.NATIVE_SCALE, dtype=h0.dtype, device=h0.device)

    def native_derivative(self, h0: torch.Tensor, a0_encoded: torch.Tensor, t_vals: torch.Tensor) -> torch.Tensor:
        """Analytic dD_native/dt in the registered thousand-cycle coordinate."""
        if t_vals.ndim == 1:
            tb = t_vals.unsqueeze(0).expand(h0.shape[0], -1)
        elif t_vals.ndim == 2:
            tb = t_vals
        else:
            raise ValueError("t_vals must be 1D or 2D")
        b, r_d, r_l = self.native_parameters(h0, a0_encoded)
        tau_r = self.tau_r.to(dtype=h0.dtype, device=h0.device)
        tau_d = self.tau_d.to(dtype=h0.dtype, device=h0.device)
        u = (tb / tau_r).clamp(min=0.0, max=1.0)
        r_prime = 2.0 * (1.0 - u) / tau_r
        # Once t >= tau_r, R(t) is constant and its derivative is exactly zero.
        r_prime = torch.where((tb <= 0.0) | (tb >= tau_r), torch.zeros_like(r_prime), r_prime)
        return b.unsqueeze(-1) * r_prime - r_d.unsqueeze(-1) / torch.sqrt(1.0 + tb / tau_d) - r_l.unsqueeze(-1)

    def encoded_derivative(self, h0: torch.Tensor, a0_encoded: torch.Tensor, t_vals: torch.Tensor) -> torch.Tensor:
        return self.native_derivative(h0, a0_encoded, t_vals) / torch.tensor(self.NATIVE_SCALE, dtype=h0.dtype, device=h0.device)

    def forward(self, h0: torch.Tensor, a0_encoded: torch.Tensor, t_vals: torch.Tensor) -> torch.Tensor:
        return self.encoded_delta(h0, a0_encoded, t_vals)


def query_time_grid(head: m_r3.FutureReadoutHead, cutoff: int, dtype: torch.dtype) -> torch.Tensor:
    if cutoff not in m_r3.VALID_CUTOFFS:
        raise ValueError(f"cutoff must be one of {m_r3.VALID_CUTOFFS}, got {cutoff}")
    return (head.query_records.to(dtype=dtype) - float(cutoff)) / 1000.0


class P1BAsymmetricModel(nn.Module):
    """Asymmetric feedback router.

    The historical Route-* modes contain exactly 101,459 trainable core
    parameters.  B4-C2 adds the explicit KRH-NoKnee controller (8,515
    parameters) while retaining the same core and lambda_V=0 protocol.
    """

    def __init__(
        self,
        arm_name: str,
        calibration: Mapping[str, Any],
        *,
        seed: int = 2024,
        time_mode: str = "original",
        dynamics_mode: str = "query",
        learnable_spectrum: bool = False,
    ) -> None:
        super().__init__()
        if arm_name not in P1B_ARM_BY_NAME:
            raise ValueError(f"Unknown P1-B arm {arm_name!r}; expected one of {P1B_ARM_NAMES}")
        spec = P1B_ARM_BY_NAME[arm_name]
        self.route_arm = str(arm_name)
        self.anchor_view = int(spec["anchor_view"])
        self.change_view = int(spec["change_view"])
        self.needs_h0 = bool(spec["needs_h0"])
        self.needs_h1 = bool(spec["needs_h1"])
        self.is_dual_view = self.needs_h0 and self.needs_h1
        self.use_voltage_loss = False  # Hard-locked lambda_V = 0
        self.seed = int(seed)
        self.learnable_spectrum = bool(learnable_spectrum)
        if time_mode not in ("original", "no_sin"):
            raise ValueError(f"unknown time_mode={time_mode!r}")
        if dynamics_mode not in ("query", "krh_no_knee"):
            raise ValueError(f"unknown dynamics_mode={dynamics_mode!r}")
        if (time_mode != "original" or dynamics_mode != "query") and self.route_arm != "Route-10":
            raise ValueError("B4 variants are defined only for Route-10")
        self.time_mode = time_mode
        self.dynamics_mode = dynamics_mode
        self.core = m_r3.EODDSSMModel(
            "M10",
            calibration,
            seed=self.seed,
            learnable_spectrum=self.learnable_spectrum,
        )
        self.krh = KRHNoKneeDynamics(init_seed=self.seed) if dynamics_mode == "krh_no_knee" else None

        self._p1b_counters: Dict[str, int] = {}
        self._register_fine_hooks()
        self.reset_call_counters()

    def _register_fine_hooks(self) -> None:
        self.core.intra_encoder.point_encoder.register_forward_hook(
            lambda _m, _in, _out: self._inc("point_encoder_calls")
        )
        self.core.record_proj.register_forward_hook(
            lambda _m, _in, _out: self._inc("record_proj_calls")
        )
        self.core.head.anchor_mlp.register_forward_hook(
            lambda _m, _in, _out: self._inc("head_anchor_calls")
        )
        self.core.head.query_mlp.register_forward_hook(
            lambda _m, _in, _out: self._inc("head_query_calls")
        )

    def _inc(self, key: str) -> None:
        self._p1b_counters[key] = self._p1b_counters.get(key, 0) + 1

    def reset_call_counters(self) -> None:
        self.core.reset_call_counters()
        self._p1b_counters = {
            "point_encoder_calls": 0,
            "record_proj_calls": 0,
            "head_anchor_calls": 0,
            "head_query_calls": 0,
        }

    def get_call_counters(self) -> Dict[str, int]:
        out = self.core.get_call_counters()
        out.update(self._p1b_counters)
        return out

    @property
    def arm(self) -> str:
        return self.core.arm

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def parameter_breakdown(self) -> Dict[str, Any]:
        bd = self.core.parameter_breakdown()
        bd["route_arm"] = self.route_arm
        bd["anchor_view"] = self.anchor_view
        bd["change_view"] = self.change_view
        bd["learnable_spectrum"] = self.learnable_spectrum
        bd["spectrum_delta"] = int(
            sum(
                p.numel()
                for name, p in self.named_parameters()
                if name.endswith("observer.spectrum_delta") and p.requires_grad
            )
        )
        if self.krh is not None:
            krh_count = sum(p.numel() for p in self.krh.parameters() if p.requires_grad)
            bd["krh_no_knee"] = int(krh_count)
            bd["by_module"] = dict(bd["by_module"], krh_no_knee=int(krh_count))
            bd["head_total"] = int(bd["head_total"] + krh_count)
            bd["total"] = int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        return bd

    def _encode_from_shared_observer(
        self,
        forward_inputs: Mapping[str, torch.Tensor],
    ) -> Dict[str, Any]:
        """Run Module 1 observer ONCE on K100, then encode both H0 (zeroed 16 fb slots) and H1 (retained fb)."""
        intra = self.core.intra_encoder
        obs_out = intra.observer(forward_inputs)

        iq_valid = forward_inputs["iq_valid"]
        edge_valid = forward_inputs["edge_valid"]
        segment_start = forward_inputs["segment_start"]
        visible_v_mask = forward_inputs["visible_v_mask"]
        lookup_mask = forward_inputs["lookup_mask"]
        feedback_mask = forward_inputs["feedback_mask"]
        init_fb_mask = obs_out["init_feedback_mask"]
        dyn_fb_mask = obs_out["dynamic_feedback_mask"]

        dtype = obs_out["z_open"].dtype
        device = obs_out["z_open"].device
        b, k = int(iq_valid.shape[0]), int(iq_valid.shape[1])

        z_open = torch.where(iq_valid.unsqueeze(-1), obs_out["z_open"], torch.zeros_like(obs_out["z_open"]))
        delta_z_read_h1 = torch.where(
            (edge_valid & iq_valid).unsqueeze(-1), obs_out["delta_z"], torch.zeros_like(obs_out["delta_z"])
        )
        inn_dyn_norm_h1 = obs_out["innovation_dynamic"] / intra.observer.sV.to(dtype=dtype).view(1, 1, m_r3.PHASES, 1)
        inn_dyn_norm_h1 = torch.where(iq_valid, inn_dyn_norm_h1, torch.zeros_like(inn_dyn_norm_h1))
        e_total_log1p_h1 = torch.where(
            obs_out["E_valid"].unsqueeze(-1),
            torch.log1p(obs_out["E_total"].clamp_min(0.0)),
            torch.zeros_like(obs_out["E_total"]),
        )  # [B, K, 2, 5]

        # Fresh detached zero tensors for exact 16 feedback slots in H0 (no autograd path to R/G/gamma/mode!)
        delta_z_read_h0 = torch.zeros_like(delta_z_read_h1)
        inn_dyn_norm_h0 = torch.zeros_like(inn_dyn_norm_h1)
        e_total_log1p_h0 = torch.zeros_like(e_total_log1p_h1)

        phase_sign_val = torch.tensor([1.0, -1.0], device=device, dtype=dtype).view(1, 1, m_r3.PHASES, 1)
        phase_sign = torch.where(iq_valid, phase_sign_val.expand(b, k, m_r3.PHASES, m_r3.POINTS), torch.zeros_like(inn_dyn_norm_h1))

        mask_tail = (
            iq_valid.to(dtype=dtype).unsqueeze(-1),
            (edge_valid & iq_valid).to(dtype=dtype).unsqueeze(-1),
            (segment_start & iq_valid).to(dtype=dtype).unsqueeze(-1),
            (visible_v_mask & iq_valid).to(dtype=dtype).unsqueeze(-1),
            (lookup_mask & iq_valid).to(dtype=dtype).unsqueeze(-1),
            (feedback_mask & iq_valid).to(dtype=dtype).unsqueeze(-1),
            (init_fb_mask & iq_valid).to(dtype=dtype).unsqueeze(-1),
            (dyn_fb_mask & iq_valid).to(dtype=dtype).unsqueeze(-1),
            phase_sign.unsqueeze(-1),
        )

        record_valid = iq_valid.any(dim=(-1, -2))  # [B, K]
        shared20 = m_r3._compute_shared_record_stats(forward_inputs)  # [B, K, 20]

        def _view_tokens(dz: torch.Tensor, inn: torch.Tensor, e_log: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            feat20 = torch.cat((z_open, dz, inn.unsqueeze(-1), *mask_tail), dim=-1)
            pt_out = intra.point_encoder(feat20, iq_valid)
            pooled = m_r3._ordered_phase_pooling(pt_out, iq_valid)
            e_flat = e_log.reshape(b, k, 10)
            rec_raw = torch.cat((pooled, shared20, e_flat), dim=-1)
            rec_raw = torch.where(record_valid.unsqueeze(-1), rec_raw, torch.zeros_like(rec_raw))
            toks = torch.where(record_valid.unsqueeze(-1), self.core.record_proj(rec_raw), torch.zeros_like(rec_raw[..., :64]))
            return toks, feat20

        tokens_h0, feat20_h0 = _view_tokens(delta_z_read_h0, inn_dyn_norm_h0, e_total_log1p_h0)
        tokens_h1, feat20_h1 = _view_tokens(delta_z_read_h1, inn_dyn_norm_h1, e_total_log1p_h1)
        return {
            "tokens_h0": tokens_h0,
            "tokens_h1": tokens_h1,
            "record_valid": record_valid,
            "V_prior": obs_out["V_prior"],
            "obs_out": obs_out,
            "features20_h0": feat20_h0,
            "features20_h1": feat20_h1,
        }

    def encode_views(self, forward_inputs: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
        """Encode only required views: exact single-view historical path for Route-11/00, shared observer for Route-10/01."""
        if not self.is_dual_view:
            zero_fb = self.needs_h0 and (not self.needs_h1)
            enc = self.core.encode_records(forward_inputs, zero_feedback_channels=zero_fb)
            return {
                "tokens_h0": enc["tokens"] if zero_fb else None,
                "tokens_h1": None if zero_fb else enc["tokens"],
                "record_valid": enc["record_valid"],
                "V_prior": enc["V_prior"],
                "obs_out": enc["intra_out"]["obs_out"],
                "single_enc": enc,
            }
        return self._encode_from_shared_observer(forward_inputs)

    def forecast_from_views(
        self,
        enc: Mapping[str, Any],
        cutoff: int,
        *,
        return_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        """Forecast at prefix ``cutoff`` (40/60/80/100) using exact single-view or asymmetric dual-view routing."""
        rv = enc["record_valid"][:, :cutoff]
        if not self.is_dual_view:
            toks = enc["tokens_h1"][:, :cutoff] if self.needs_h1 else enc["tokens_h0"][:, :cutoff]
            fc = self.core.forecast_from_tokens(toks, rv, cutoff=cutoff)
            out: Dict[str, Any] = {
                "anchor": fc["anchor"],
                "queries": fc["queries"],
                "summary": fc["summary"],
            }
            if return_diagnostics:
                out["a0"] = fc["anchor"] if self.needs_h0 else None
                out["a1"] = fc["anchor"] if self.needs_h1 else None
                out["H0"] = fc["summary"] if self.needs_h0 else None
                out["H1"] = fc["summary"] if self.needs_h1 else None
                out["delta"] = fc["queries"] - fc["anchor"].unsqueeze(-1)
            return out

        # Dual-view asymmetric routing (Route-10 or Route-01):
        # Both views run shared Module 2 + Head.summarize + Head.anchor_mlp.
        # Change D_j(t) uses endogenous anchor a_j (NOT detached!) in f(H_j, a_j, t) - f(H_j, a_j, 0).
        head = self.core.head
        t0 = enc["tokens_h0"][:, :cutoff]
        t1 = enc["tokens_h1"][:, :cutoff]

        m2_0 = self.core.module2(t0, rv)
        m2_1 = self.core.module2(t1, rv)
        h0 = head.summarize(m2_0["y1"], rv)
        h1 = head.summarize(m2_1["y1"], rv)

        a0 = head.anchor_mlp(h0).squeeze(-1)
        a1 = head.anchor_mlp(h1).squeeze(-1)
        t_grid = query_time_grid(head, cutoff, h0.dtype)

        if self.anchor_view == 1 and self.change_view == 0:
            # Route-10: y_10(t) = a1 + D0(t), where D0(t) = f(H0, a0, t) - f(H0, a0, 0)
            if self.dynamics_mode == "krh_no_knee":
                assert self.krh is not None
                delta = self.krh(h0, a0, t_grid)
            else:
                delta = head_delta_at_t(head, h0, a0, t_grid, time_mode=self.time_mode)
            anchor = a1
            queries = a1.unsqueeze(-1) + delta
        elif self.anchor_view == 0 and self.change_view == 1:
            # Route-01: y_01(t) = a0 + D1(t), where D1(t) = f(H1, a1, t) - f(H1, a1, 0)
            delta = head_delta_at_t(head, h1, a1, t_grid)
            anchor = a0
            queries = a0.unsqueeze(-1) + delta
        else:
            raise RuntimeError(f"Unexpected dual-view config: anchor={self.anchor_view}, change={self.change_view}")

        out = {
            "anchor": anchor,
            "queries": queries,
            "delta": delta,
            "a0": a0,
            "a1": a1,
        }
        if return_diagnostics:
            out["H0"] = h0
            out["H1"] = h1
        return out

    def forward(
        self,
        forward_inputs: Mapping[str, torch.Tensor],
        cutoff: int | None = None,
        *,
        return_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        k = int(forward_inputs["q"].shape[1])
        if cutoff is not None and int(cutoff) != k:
            raise ValueError(
                f"Direct forward expects forward_inputs length ({k}) == cutoff ({cutoff}); "
                "for training prefix reuse call encode_views(K100) then forecast_from_views(enc, cutoff=K)"
            )
        enc = self.encode_views(forward_inputs)
        fc = self.forecast_from_views(enc, cutoff=k, return_diagnostics=return_diagnostics)
        fc["V_prior"] = enc["V_prior"]
        fc["obs_out"] = enc["obs_out"]
        fc["record_valid"] = enc["record_valid"]
        return fc


def compute_p1b_microbatch_losses(
    main_out: Mapping[str, torch.Tensor],
    aux_out: Mapping[str, torch.Tensor],
    v_prior: torch.Tensor,
    targets_mb: Mapping[str, torch.Tensor],
    denoms: Mapping[str, int],
) -> Dict[str, torch.Tensor]:
    """Hard-locked lambda_V = 0 loss reusing P1-A exact microbatch loss semantics."""
    return p1a_c.compute_p1_microbatch_losses(
        main_out, aux_out, v_prior, targets_mb, denoms, use_voltage_loss=False
    )


def train_step_p1b(
    model: P1BAsymmetricModel,
    optimizer: torch.optim.AdamW,
    role_pack: Mapping[str, Any],
    masked_cache: Mapping[str, Any],
    batch_indices: Any,
    aux_cutoff: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Single full effective-batch=32 (microbatch=8) training step with K100 + rotating K40/60/80, lambda_V=0."""
    import numpy as np

    t_r3.configure_fp32_precision(device)
    idx = np.asarray(batch_indices, dtype=np.int64)
    denoms = t_r3.compute_effective_batch_denominators(role_pack, masked_cache, idx, aux_cutoff)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    model.reset_call_counters()

    totals = {k: 0.0 for k in ("L_Q100", "L_A100", "L_QK", "L_AK", "L_SOH", "L_V_unweighted", "L_aux_V", "L_total")}
    micro_slices = [idx[s : s + t_r3.MICROBATCH] for s in range(0, len(idx), t_r3.MICROBATCH)]

    for mb_idx in micro_slices:
        fwd_in = m_r3.extract_arm_forward_inputs(masked_cache, "M10", mb_idx, cutoff=100, device=device)
        targets_mb = t_r3.extract_microbatch_targets(role_pack, masked_cache, mb_idx, aux_cutoff, device)
        enc = model.encode_views(fwd_in)
        main_out = model.forecast_from_views(enc, cutoff=100)
        aux_out = model.forecast_from_views(enc, cutoff=aux_cutoff)
        losses = compute_p1b_microbatch_losses(main_out, aux_out, enc["V_prior"], targets_mb, denoms)
        losses["L_total"].backward()
        for k in totals:
            totals[k] += float(losses[k].detach().item())

    grad_norm_pre_clip = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), t_r3.GRAD_CLIP, error_if_nonfinite=True).item()
    )
    optimizer.step()
    return {
        "losses": totals,
        "denoms": denoms,
        "grad_norm_pre_clip": grad_norm_pre_clip,
        "call_counters": model.get_call_counters(),
    }
