"""Module 1: Self-Referenced 1st-Order Lumped Polarization Observer and Ordered Record Encoder."""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Tuple

import torch
from torch import nn

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1.median_ops import supported_median_curve_axis

PHASES = obs_r2.PHASES
POINTS = obs_r2.POINTS
REF_KNOTS = obs_r2.REF_KNOTS
PARAM_GEN_DIM = obs_r2.PARAM_GEN_DIM
VALID_CUTOFFS = obs_r2.VALID_CUTOFFS

POINT_FEAT_DIM = 16
POINT_OUT_DIM = 32
POOLED_DIM = 458
SHARED_STAT_DIM = 20
OBS_SUMMARY_DIM = 12
RECORD_RAW_DIM = POOLED_DIM + SHARED_STAT_DIM + OBS_SUMMARY_DIM  # 490
TOKEN_DIM = 64


class SelfRefLumpedObserver(nn.Module):
    """Self-referenced 1st-order equivalent polarization observer replacing 5D Fick diffusion.

    Sign convention (verified against ISU_ILCC & MATR static caches):
      - Phase 0 (charge): u > 0; Phase 1 (discharge): u < 0.
      - Self-referenced deviation: delta_V = V_obs - U_ref(q), delta_u = u_obs - u_ref(q).
      - Polarization recurrence: p_{j+1} = a_j * p_j + (1 - a_j) * R_p * delta_u_bar_j,
        with a_j = exp(-dt_j / tau_p), tau_p > 0, R_p >= 0.
      - Response residual: e_V = delta_V - R_ohm * delta_u - p.
        (Matches observer_r2 V_prior = U_lookup + R * u + sum C*z, e_V = V - V_prior.)
    Note: u = I / Q_ref (h^-1), so R_p and R_ohm are effective voltage-to-(I/Q_ref) response
    gains in V*h rather than raw ohmic resistance in Ohms.
    """

    def __init__(self, calibration: Mapping[str, Any], *, init_seed: int = 2024) -> None:
        super().__init__()
        tau_min = float(calibration["tau_min_h"])
        tau_max = float(calibration["tau_max_h"])
        if not (math.isfinite(tau_min) and math.isfinite(tau_max) and 0.0 < tau_min < tau_max):
            raise ValueError(f"Invalid tau calibration bounds: [{tau_min}, {tau_max}]")
        p0, p1 = calibration["phases"]["phase0"], calibration["phases"]["phase1"]
        r_max = [float(p0["R_max_Vh"]), float(p1["R_max_Vh"])]
        s_v = [float(p0["sV_V"]), float(p1["sV_V"])]
        v_mean = [float(calibration["calib_V_mean"][0]), float(calibration["calib_V_mean"][1])]
        v_std = [float(calibration["calib_V_std"][0]), float(calibration["calib_V_std"][1])]
        for vals in (r_max, s_v, v_std):
            if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
                raise ValueError(f"Invalid positive calibration values: {vals}")

        self.register_buffer("tau_min", torch.tensor(tau_min, dtype=torch.float32))
        self.register_buffer("tau_max", torch.tensor(tau_max, dtype=torch.float32))
        self.register_buffer("R_max", torch.tensor(r_max, dtype=torch.float32))
        self.register_buffer("sV", torch.tensor(s_v, dtype=torch.float32))
        self.register_buffer("calib_V_mean", torch.tensor(v_mean, dtype=torch.float32))
        self.register_buffer("calib_V_std", torch.tensor(v_std, dtype=torch.float32))

        self.init_seed = int(init_seed)
        self.param_fc1 = nn.Linear(PARAM_GEN_DIM, 32)
        self.param_act = nn.SiLU()
        # Predict [tau_p(2), R_p(2), R_ohm(2)] -> 6 parameters per cell (2 phases)
        self.param_fc2 = nn.Linear(32, 6)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        m_r3._init_linear(self.param_fc1, m_r3._derive_seed(self.init_seed, "v2_obs.param_fc1"))
        gen = torch.Generator(device="cpu").manual_seed(m_r3._derive_seed(self.init_seed, "v2_obs.param_fc2"))
        with torch.no_grad():
            nn.init.normal_(self.param_fc2.weight, mean=0.0, std=1e-3, generator=gen)
            logit_01 = math.log(0.1 / 0.9)
            self.param_fc2.bias.copy_(torch.tensor([0.0, 0.0, logit_01, logit_01, logit_01, logit_01]))

    @staticmethod
    def _validate_inputs(batch_inputs: Mapping[str, torch.Tensor]) -> Tuple[int, int, torch.dtype, torch.device]:
        keys = set(batch_inputs.keys())
        expected = set(obs_r2.FORWARD_ALLOWLIST)
        if keys != expected:
            extra = sorted(keys - expected)
            missing = sorted(expected - keys)
            raise ValueError(f"Forward input allowlist mismatch: extra={extra}, missing={missing}")
        q = batch_inputs["q"]
        if q.ndim != 4 or q.shape[2:] != (PHASES, POINTS):
            raise ValueError(f"q must have shape [B,K,2,150], got {tuple(q.shape)}")
        b, k = int(q.shape[0]), int(q.shape[1])
        if k not in VALID_CUTOFFS:
            raise ValueError(f"Record axis length K must be one of {VALID_CUTOFFS}, got {k}")
        dtype = q.dtype
        device = q.device
        for key in obs_r2.FORWARD_ALLOWLIST:
            val = batch_inputs[key]
            if val.is_floating_point() and not torch.isfinite(val).all():
                raise ValueError(f"Nonfinite input in {key}")
        return b, k, dtype, device

    def predict_parameters(self, gen_input: torch.Tensor) -> Dict[str, torch.Tensor]:
        raw = self.param_fc2(self.param_act(self.param_fc1(gen_input)))
        log_min = torch.log(self.tau_min)
        log_max = torch.log(self.tau_max)
        tau_p = torch.exp(log_min + torch.sigmoid(raw[:, 0:2]) * (log_max - log_min))  # [B, 2]
        R_p = self.R_max.unsqueeze(0) * torch.sigmoid(raw[:, 2:4])  # [B, 2]
        R_ohm = self.R_max.unsqueeze(0) * torch.sigmoid(raw[:, 4:6])  # [B, 2]
        lambda_p = 1.0 / tau_p
        return {"tau_p": tau_p, "lambda_p": lambda_p, "R_p": R_p, "R_ohm": R_ohm}

    def forward(self, batch_inputs: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        b, k, dtype, device = self._validate_inputs(batch_inputs)

        # 1. Self-referenced parameters from first-20 static summary [B, 100]
        gen_input = m_r3.build_early20_static_summary(batch_inputs)
        params = self.predict_parameters(gen_input)
        tau_p = params["tau_p"]
        R_p = params["R_p"]
        R_ohm = params["R_ohm"]

        # 2. Construct individual self-reference voltage & current curves (first-20 records only)
        ref_curve_V = batch_inputs["ref_curve_V"]
        ref_curve_u = batch_inputs["ref_curve_u"]
        ref_curve_mask = batch_inputs["ref_curve_mask"]
        U_ref, u_sup = supported_median_curve_axis(ref_curve_V, ref_curve_mask)
        u_ref, u_ref_sup = supported_median_curve_axis(ref_curve_u, ref_curve_mask)
        if not (torch.equal(u_sup, batch_inputs["ref_common_mask"]) and torch.equal(u_ref_sup, batch_inputs["ref_common_mask"])):
            raise RuntimeError("Self-reference support mismatch against R1 ref_common_mask")

        lookup_idx = batch_inputs["lookup_idx"]
        lookup_weight = batch_inputs["lookup_weight"]
        lookup_mask = batch_inputs["lookup_mask"]
        feedback_mask = batch_inputs["feedback_mask"]
        iq_valid = batch_inputs["iq_valid"]
        edge_valid = batch_inputs["edge_valid"]
        segment_start = batch_inputs["segment_start"]
        dt_h = batch_inputs["dt_h"]
        u = batch_inputs["u"]
        v_visible = batch_inputs["V_visible"]

        U_ref_exp = U_ref[:, None, :, :].expand(b, k, PHASES, REF_KNOTS)
        u_ref_exp = u_ref[:, None, :, :].expand(b, k, PHASES, REF_KNOTS)
        U_lookup = torch.where(
            lookup_mask,
            U_ref_exp.gather(3, lookup_idx[..., 0]) * lookup_weight[..., 0]
            + U_ref_exp.gather(3, lookup_idx[..., 1]) * lookup_weight[..., 1],
            torch.zeros_like(u),
        )
        u_lookup = torch.where(
            lookup_mask,
            u_ref_exp.gather(3, lookup_idx[..., 0]) * lookup_weight[..., 0]
            + u_ref_exp.gather(3, lookup_idx[..., 1]) * lookup_weight[..., 1],
            torch.zeros_like(u),
        )

        # 3. Self-referenced observables
        delta_V = torch.where(feedback_mask, v_visible - U_lookup, torch.zeros_like(v_visible))
        du_mask = iq_valid & lookup_mask
        delta_u = torch.where(du_mask, u - u_lookup, torch.zeros_like(u))

        prev_du_mask = torch.cat((torch.zeros_like(du_mask[..., :1]), du_mask[..., :-1]), dim=-1)
        prev_du = torch.cat((torch.zeros_like(delta_u[..., :1]), delta_u[..., :-1]), dim=-1)
        edge_du_mask = edge_valid & du_mask & prev_du_mask
        delta_u_bar = torch.where(edge_du_mask, 0.5 * (delta_u + prev_du), torch.zeros_like(delta_u))

        # 4. Vectorized 1st-order polarization relaxation across N = B * K * 2
        n = b * k * PHASES
        tau_n = tau_p[:, None, :].expand(b, k, PHASES).reshape(n, 1, 1)
        Rp_n = R_p[:, None, :].expand(b, k, PHASES).reshape(n, 1, 1)
        dt_n = dt_h.reshape(n, POINTS, 1)
        ev_n = edge_valid.reshape(n, POINTS, 1)
        dubar_n = delta_u_bar.reshape(n, POINTS, 1)

        arg = torch.where(ev_n, -dt_n / tau_n, torch.zeros_like(dt_n))
        a_j = torch.where(ev_n, torch.exp(arg), torch.zeros_like(arg))
        b_j = torch.where(ev_n, (-torch.expm1(arg)) * Rp_n * dubar_n, torch.zeros_like(arg))
        p_pol = obs_r2._diagonal_affine_scan(a_j, b_j).view(b, k, PHASES, POINTS)
        p_pol = torch.where(iq_valid, p_pol, torch.zeros_like(p_pol))

        # Instantaneous ohmic-like step & response residual
        r_ohm_term = torch.where(du_mask, R_ohm[:, None, :, None] * delta_u, torch.zeros_like(delta_u))
        e_V = torch.where(feedback_mask, delta_V - r_ohm_term - p_pol, torch.zeros_like(delta_V))

        # Summary stats per [B, K, 12] on feedback_mask
        sV = self.sV.to(dtype=dtype, device=device).view(1, 1, PHASES, 1)
        e_norm = torch.where(feedback_mask, e_V / sV, torch.zeros_like(e_V))
        p_norm = torch.where(iq_valid, p_pol / sV, torch.zeros_like(p_pol))
        p_fb_norm = torch.where(feedback_mask, p_norm, torch.zeros_like(p_norm))

        fb_cnt = feedback_mask.sum(dim=-1).to(dtype=dtype)  # [B, K, 2]
        has_fb = fb_cnt > 0.0
        fb_den = fb_cnt.clamp_min(1.0)
        e_mean = e_norm.sum(dim=-1) / fb_den
        e_var = (torch.where(feedback_mask, (e_norm - e_mean.unsqueeze(-1)).square(), torch.zeros_like(e_norm))).sum(dim=-1) / fb_den
        e_std = torch.where(has_fb, torch.sqrt(e_var.clamp_min(0.0) + 1e-8), torch.zeros_like(e_mean))
        e_maxabs = torch.where(feedback_mask, e_norm.abs(), torch.zeros_like(e_norm)).amax(dim=-1)

        p_mean = p_fb_norm.sum(dim=-1) / fb_den
        p_var = (torch.where(feedback_mask, (p_fb_norm - p_mean.unsqueeze(-1)).square(), torch.zeros_like(p_fb_norm))).sum(dim=-1) / fb_den
        p_std = torch.where(has_fb, torch.sqrt(p_var.clamp_min(0.0) + 1e-8), torch.zeros_like(p_mean))
        p_maxabs = torch.where(feedback_mask, p_fb_norm.abs(), torch.zeros_like(p_fb_norm)).amax(dim=-1)

        obs_summary12 = torch.cat((e_mean, e_std, e_maxabs, p_mean, p_std, p_maxabs), dim=-1)  # [B, K, 12]

        # V_prior diagnostic reconstruction (no loss applied during training since lambda_V = 0)
        V_prior = torch.where(lookup_mask, U_lookup + r_ohm_term + p_pol, torch.zeros_like(p_pol))

        return {
            "tau_p": tau_p,
            "lambda_p": params["lambda_p"],
            "R_p": R_p,
            "R_ohm": R_ohm,
            "U_ref": U_ref,
            "u_ref": u_ref,
            "U_lookup": U_lookup,
            "u_lookup": u_lookup,
            "delta_V": delta_V,
            "delta_u": delta_u,
            "delta_u_bar": delta_u_bar,
            "p_pol": p_pol,
            "e_V": e_V,
            "e_norm": e_norm,
            "p_norm": p_norm,
            "obs_summary12": obs_summary12,
            "V_prior": V_prior,
        }


class V2IntraRecordEncoder(nn.Module):
    """Module 1 complete intra-record encoder: SelfRefLumpedObserver + 16-dim point MLP + record proj."""

    def __init__(self, calibration: Mapping[str, Any], *, init_seed: int = 2024) -> None:
        super().__init__()
        self.init_seed = int(init_seed)
        self.observer = SelfRefLumpedObserver(calibration, init_seed=self.init_seed)
        self.point_mlp = nn.Sequential(
            nn.Linear(POINT_FEAT_DIM, POINT_OUT_DIM),
            nn.SiLU(),
            nn.Linear(POINT_OUT_DIM, POINT_OUT_DIM),
        )
        m_r3._init_sequential(self.point_mlp, self.init_seed, "v2_point_mlp")
        self.record_proj = nn.Sequential(
            nn.Linear(RECORD_RAW_DIM, TOKEN_DIM),
            nn.SiLU(),
            nn.Linear(TOKEN_DIM, TOKEN_DIM),
        )
        m_r3._init_sequential(self.record_proj, self.init_seed, "v2_record_proj")

    def forward(self, batch_inputs: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
        obs_out = self.observer(batch_inputs)
        iq_valid = batch_inputs["iq_valid"]
        edge_valid = batch_inputs["edge_valid"]
        segment_start = batch_inputs["segment_start"]
        visible_v_mask = batch_inputs["visible_v_mask"]
        lookup_mask = batch_inputs["lookup_mask"]
        feedback_mask = batch_inputs["feedback_mask"]
        v_visible = batch_inputs["V_visible"]
        q = batch_inputs["q"]
        u = batch_inputs["u"]
        dt_h = batch_inputs["dt_h"]

        dtype = q.dtype
        device = q.device
        b, k = int(q.shape[0]), int(q.shape[1])

        sV = self.observer.sV.to(dtype=dtype, device=device).view(1, 1, PHASES, 1)
        v_mean = self.observer.calib_V_mean.to(dtype=dtype, device=device).view(1, 1, PHASES, 1)
        v_std = self.observer.calib_V_std.to(dtype=dtype, device=device).view(1, 1, PHASES, 1)

        dV_norm = torch.where(feedback_mask, obs_out["delta_V"] / sV, torch.zeros_like(q))
        rohm_norm = torch.where(
            iq_valid & lookup_mask,
            (obs_out["R_ohm"][:, None, :, None] * obs_out["delta_u"]) / sV,
            torch.zeros_like(q),
        )
        v_abs_norm = torch.where(visible_v_mask, (v_visible - v_mean) / v_std, torch.zeros_like(q))
        u_clean = torch.where(iq_valid, u, torch.zeros_like(u))
        q_clean = torch.where(iq_valid, q, torch.zeros_like(q))
        dt_feat = torch.where(iq_valid & edge_valid, torch.log1p(dt_h.clamp_min(0.0)), torch.zeros_like(dt_h))
        phase_sign_val = torch.tensor([1.0, -1.0], device=device, dtype=dtype).view(1, 1, PHASES, 1)
        phase_sign = torch.where(iq_valid, phase_sign_val.expand(b, k, PHASES, POINTS), torch.zeros_like(q))

        feats16 = torch.stack(
            (
                obs_out["p_norm"],
                obs_out["e_norm"],
                dV_norm,
                rohm_norm,
                obs_out["delta_u"],
                v_abs_norm,
                u_clean,
                q_clean,
                dt_feat,
                iq_valid.to(dtype=dtype),
                (edge_valid & iq_valid).to(dtype=dtype),
                (segment_start & iq_valid).to(dtype=dtype),
                (visible_v_mask & iq_valid).to(dtype=dtype),
                (lookup_mask & iq_valid).to(dtype=dtype),
                (feedback_mask & iq_valid).to(dtype=dtype),
                phase_sign,
            ),
            dim=-1,
        )  # [B, K, 2, 150, 16]

        clean_in = torch.where(iq_valid.unsqueeze(-1), feats16, torch.zeros_like(feats16))
        p_raw = self.point_mlp(clean_in)
        point_out = torch.where(iq_valid.unsqueeze(-1), p_raw, torch.zeros_like(p_raw))

        record_valid = iq_valid.any(dim=(-1, -2))  # [B, K]
        pooled458 = m_r3._ordered_phase_pooling(point_out, iq_valid)  # [B, K, 458]
        shared20 = m_r3._compute_shared_record_stats(batch_inputs)  # [B, K, 20]
        rec_raw = torch.cat((pooled458, shared20, obs_out["obs_summary12"]), dim=-1)  # [B, K, 490]
        rec_raw = torch.where(record_valid.unsqueeze(-1), rec_raw, torch.zeros_like(rec_raw))
        tokens = torch.where(record_valid.unsqueeze(-1), self.record_proj(rec_raw), torch.zeros_like(rec_raw[..., :TOKEN_DIM]))

        return {
            "tokens": tokens,
            "record_valid": record_valid,
            "V_prior": obs_out["V_prior"],
            "obs_summary12": obs_out["obs_summary12"],
            "obs_out": obs_out,
        }
