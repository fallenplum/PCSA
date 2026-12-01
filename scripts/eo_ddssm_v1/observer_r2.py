"""R2 rev3 differentiable intra-record electrochemical observer (no training loop)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .median_ops import supported_median_curve_axis

R2_SPEC_VERSION = "eo_ddssm_v1_r2_rev3"
R2_EXPOSURE_RULE = "edge_valid & previous_edge_valid (zero-padded at j=0 within each record/phase)"

RECORDS = 100
PHASES = 2
POINTS = 150
REF_KNOTS = 64
CALIB_KNOTS = 16
MAX_REF_CURVES = 5
VALID_CUTOFFS = (40, 60, 80, 100)
FICK_MU = (4.493409, 7.725252, 10.904122, 14.066194, 17.220755)
SPECTRUM_EPS = 1e-6
PARAM_GEN_DIM = 100

FORWARD_ALLOWLIST: Tuple[str, ...] = (
    "calib_V_norm",
    "calib_u",
    "calib_mask",
    "ref_available",
    "ref_common_mask",
    "ref_record_idx",
    "ref_record_valid",
    "ref_interp_idx",
    "ref_interp_weight",
    "ref_curve_V",
    "ref_curve_u",
    "ref_curve_mask",
    "lookup_idx",
    "lookup_weight",
    "lookup_mask",
    "feedback_mask",
    "q",
    "u",
    "w",
    "u_bar",
    "dq",
    "dt_h",
    "edge_valid",
    "segment_start",
    "iq_valid",
    "visible_v_mask",
    "V_visible",
    "S_chg",
    "S_dis",
    "S_chg_valid",
    "S_dis_valid",
    "integrated_dq",
    "integrated_dq_valid",
)

RECORD_AXIS_KEYS: Tuple[str, ...] = (
    "lookup_idx",
    "lookup_weight",
    "lookup_mask",
    "feedback_mask",
    "q",
    "u",
    "w",
    "u_bar",
    "dq",
    "dt_h",
    "edge_valid",
    "segment_start",
    "iq_valid",
    "visible_v_mask",
    "V_visible",
    "S_chg",
    "S_dis",
    "S_chg_valid",
    "S_dis_valid",
    "integrated_dq",
    "integrated_dq_valid",
)

_DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def load_fold_calibration(fold: str, calibration_path: Path | None = None) -> Dict[str, Any]:
    """Load frozen R1 source-train calibration dictionary for one fold."""
    path = calibration_path or (_DEFAULT_ROOT / "research/eo_ddssm_v1_repair/R1_SOURCE_CALIBRATION.json")
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if fold not in doc["folds"]:
        raise KeyError(f"Fold {fold!r} not found in {path}")
    return doc["folds"][fold]


def extract_forward_inputs(
    cache: Mapping[str, np.ndarray],
    indices: Sequence[int] | np.ndarray | slice | None = None,
    *,
    cutoff: int = 100,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Extract strictly allowlisted deployable forward inputs from an R1 cache."""
    if cutoff not in VALID_CUTOFFS:
        raise ValueError(f"cutoff must be one of {VALID_CUTOFFS}, got {cutoff}")
    record_keys = set(RECORD_AXIS_KEYS)
    out: Dict[str, torch.Tensor] = {}
    for key in FORWARD_ALLOWLIST:
        if key not in cache:
            raise KeyError(f"Missing required R1 forward key {key!r}")
        arr = cache[key]
        if indices is not None:
            arr = arr[indices]
        if key in record_keys:
            arr = arr[:, :cutoff]
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if t.is_floating_point():
            t = t.to(dtype=dtype)
        if device is not None:
            t = t.to(device=device)
        out[key] = t
    return out


def compute_exposure_rev3(
    delta_z: torch.Tensor,
    dq: torch.Tensor,
    edge_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute rev3 cumulative response exposure strictly on consecutive legal I/Q edges.

    ``exposure_edge = edge_valid & previous_edge_valid`` where ``previous_edge_valid``
    is zero-padded at ``j=0`` within each record and phase. Voltage visibility,
    reference lookup, and feedback masks never enter the integration domain.
    """
    if delta_z.ndim != 5 or delta_z.shape[2:] != (PHASES, POINTS, 5):
        raise ValueError(f"delta_z must have shape [B,K,2,150,5], got {tuple(delta_z.shape)}")
    if dq.shape != delta_z.shape[:-1] or edge_valid.shape != delta_z.shape[:-1]:
        raise ValueError("dq and edge_valid shapes must match delta_z[..., 0]")
    if edge_valid.dtype != torch.bool:
        raise ValueError("edge_valid must be bool")

    previous_edge_valid = torch.cat(
        (torch.zeros_like(edge_valid[..., :1]), edge_valid[..., :-1]), dim=-1
    )
    exposure_edge = edge_valid & previous_edge_valid
    previous_delta_z = torch.cat(
        (torch.zeros_like(delta_z[..., :1, :]), delta_z[..., :-1, :]), dim=-2
    )
    term = 0.5 * (delta_z.square() + previous_delta_z.square()) * dq.unsqueeze(-1)
    E_total = torch.where(exposure_edge.unsqueeze(-1), term, torch.zeros_like(term)).sum(dim=-2)
    E_valid = exposure_edge.any(dim=-1)
    return E_total, E_valid, exposure_edge


def _diagonal_affine_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Inclusive differentiable scan for ``z[t] = a[t] * z[t-1] + b[t]`` on ``[N,T,5]``."""
    steps = a.shape[1]
    stride = 1
    while stride < steps:
        a_next = a[:, stride:] * a[:, :-stride]
        b_next = b[:, stride:] + a[:, stride:] * b[:, :-stride]
        a = torch.cat((a[:, :stride], a_next), dim=1)
        b = torch.cat((b[:, :stride], b_next), dim=1)
        stride *= 2
    return b


class ElectrochemicalObserver(nn.Module):
    """Differentiable Fick-spectrum closed-loop observer and dynamic U_ref module."""

    def __init__(
        self,
        calibration: Mapping[str, Any],
        *,
        init_seed: int = 2024,
        learnable_spectrum: bool = False,
    ) -> None:
        super().__init__()
        tau_min = float(calibration["tau_min_h"])
        tau_max = float(calibration["tau_max_h"])
        if not (math.isfinite(tau_min) and math.isfinite(tau_max) and 0.0 < tau_min < tau_max):
            raise ValueError(f"Invalid tau calibration bounds: [{tau_min}, {tau_max}]")
        p0, p1 = calibration["phases"]["phase0"], calibration["phases"]["phase1"]
        r_max = [float(p0["R_max_Vh"]), float(p1["R_max_Vh"])]
        g_max = [float(p0["G_max_V"]), float(p1["G_max_V"])]
        s_v = [float(p0["sV_V"]), float(p1["sV_V"])]
        eps = [float(p0["eps_V2"]), float(p1["eps_V2"])]
        for vals in (r_max, g_max, s_v, eps):
            if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
                raise ValueError(f"Invalid positive phase calibration values: {vals}")

        r_spec = [(mu / FICK_MU[0]) ** 2 for mu in FICK_MU]
        self.register_buffer("tau_min", torch.tensor(tau_min, dtype=torch.float32))
        self.register_buffer("tau_max", torch.tensor(tau_max, dtype=torch.float32))
        self.register_buffer("R_max", torch.tensor(r_max, dtype=torch.float32))
        self.register_buffer("G_max", torch.tensor(g_max, dtype=torch.float32))
        self.register_buffer("sV", torch.tensor(s_v, dtype=torch.float32))
        self.register_buffer("eps", torch.tensor(eps, dtype=torch.float32))
        self.register_buffer("fick_r", torch.tensor(r_spec, dtype=torch.float32))
        self.learnable_spectrum = bool(learnable_spectrum)
        if self.learnable_spectrum:
            # Keep the fixed buffer for checkpoint compatibility.  The four
            # deltas are shared by both phases and initialized to the exact
            # ordered Fick spectrum within SPECTRUM_EPS.
            gaps = [
                float(FICK_MU[i] - FICK_MU[i - 1] - SPECTRUM_EPS)
                for i in range(1, len(FICK_MU))
            ]
            init_delta = [math.log(math.expm1(gap)) for gap in gaps]
            self.spectrum_delta = nn.Parameter(torch.tensor(init_delta, dtype=torch.float32))

        self.init_seed = int(init_seed)
        self.param_fc1 = nn.Linear(PARAM_GEN_DIM, 32)
        self.param_act = nn.SiLU()
        self.param_fc2 = nn.Linear(32, 5)
        self.mode_logits = nn.Parameter(torch.zeros(PHASES, 5, dtype=torch.float32))
        self.gamma_logit = nn.Parameter(torch.full((PHASES,), math.log(0.25 / 0.75), dtype=torch.float32))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(self.init_seed)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.param_fc1.weight, a=math.sqrt(5), generator=gen)
            bound = 1.0 / math.sqrt(self.param_fc1.in_features)
            self.param_fc1.bias.uniform_(-bound, bound, generator=gen)
            nn.init.normal_(self.param_fc2.weight, mean=0.0, std=1e-3, generator=gen)
            logit_01 = math.log(0.1 / 0.9)
            self.param_fc2.bias.copy_(torch.tensor([0.0, logit_01, logit_01, logit_01, logit_01]))
            self.mode_logits.zero_()
            self.gamma_logit.fill_(math.log(0.25 / 0.75))

    def _validate_inputs(self, batch_inputs: Mapping[str, torch.Tensor]) -> Tuple[int, int, torch.dtype, torch.device]:
        keys = set(batch_inputs.keys())
        expected = set(FORWARD_ALLOWLIST)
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

        for key in FORWARD_ALLOWLIST:
            val = batch_inputs[key]
            if not isinstance(val, torch.Tensor):
                raise TypeError(f"Input {key} must be a torch.Tensor")
            if val.device != device:
                raise ValueError(f"Input {key} device mismatch")
            if val.is_floating_point():
                if val.dtype != dtype:
                    raise ValueError(f"Input {key} dtype {val.dtype} != {dtype}")
                if not torch.isfinite(val).all():
                    raise ValueError(f"Nonfinite input in {key}")

        if (batch_inputs["ref_record_idx"] < 0).any() or (batch_inputs["ref_record_idx"] >= 20).any():
            raise ValueError("ref_record_idx out of bounds [0, 20)")
        if (batch_inputs["ref_interp_idx"] < 0).any() or (batch_inputs["ref_interp_idx"] >= POINTS).any():
            raise ValueError("ref_interp_idx out of bounds [0, 150)")
        if (batch_inputs["lookup_idx"] < 0).any() or (batch_inputs["lookup_idx"] >= REF_KNOTS).any():
            raise ValueError("lookup_idx out of bounds [0, 64)")
        return b, k, dtype, device

    def build_param_generator_input(self, batch_inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Assemble fixed 100-dim early-20 static input ``[B,100]`` (50 per phase)."""
        calib_v_norm = batch_inputs["calib_V_norm"]
        calib_u = batch_inputs["calib_u"]
        calib_mask = batch_inputs["calib_mask"]
        ref_common_mask = batch_inputs["ref_common_mask"]
        ref_available = batch_inputs["ref_available"]
        dtype = calib_v_norm.dtype

        phase_parts = []
        for s in range(PHASES):
            cm = calib_mask[:, s]
            cv = torch.where(cm, calib_v_norm[:, s], torch.zeros_like(calib_v_norm[:, s]))
            cu = torch.where(cm, calib_u[:, s], torch.zeros_like(calib_u[:, s]))
            cm_f = cm.to(dtype=dtype)
            cov64 = ref_common_mask[:, s].to(dtype=dtype).mean(dim=-1, keepdim=True)
            avail_f = ref_available[:, s].to(dtype=dtype).unsqueeze(-1)
            phase_parts.append(torch.cat((cv, cu, cm_f, cov64, avail_f), dim=-1))
        return torch.cat(phase_parts, dim=-1)

    def predict_parameters(self, gen_input: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Map 100-dim static reference summary to bounded per-cell parameters."""
        raw = self.param_fc2(self.param_act(self.param_fc1(gen_input)))
        log_min = torch.log(self.tau_min)
        log_max = torch.log(self.tau_max)
        tau = torch.exp(log_min + torch.sigmoid(raw[:, 0]) * (log_max - log_min))
        R = self.R_max.unsqueeze(0) * torch.sigmoid(raw[:, 1:3])
        G = self.G_max.unsqueeze(0) * torch.sigmoid(raw[:, 3:5])
        mode_weights = torch.softmax(self.mode_logits, dim=-1)  # [2, 5]
        C = G.unsqueeze(-1) * mode_weights.unsqueeze(0)         # [B, 2, 5]
        gamma = torch.sigmoid(self.gamma_logit)                 # [2]
        denom = C.square().sum(dim=-1, keepdim=True) + self.eps.view(1, PHASES, 1)
        L = gamma.view(1, PHASES, 1) * C / denom                # [B, 2, 5]
        return {"tau": tau, "R": R, "G": G, "C": C, "gamma": gamma, "L": L}

    def spectrum_mu_and_r(self, *, dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the positive ordered spectrum used by the open-loop rollout."""
        if not self.learnable_spectrum:
            r = self.fick_r.to(dtype=dtype, device=device)
            mu = torch.as_tensor(FICK_MU, dtype=dtype, device=device)
            return mu, r
        gaps = F.softplus(self.spectrum_delta.to(dtype=dtype, device=device)) + SPECTRUM_EPS
        mu0 = torch.as_tensor(FICK_MU[0], dtype=dtype, device=device)
        mu = torch.cat((mu0.view(1), mu0 + torch.cumsum(gaps, dim=0)), dim=0)
        r = (mu / mu[0]).square()
        return mu, r

    def forward(self, batch_inputs: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        b, k, dtype, device = self._validate_inputs(batch_inputs)

        # 1. Static 100-dim parameter generator (computed once per forward).
        gen_input = self.build_param_generator_input(batch_inputs)
        params = self.predict_parameters(gen_input)
        tau, R, G, C, gamma, L = (
            params["tau"],
            params["R"],
            params["G"],
            params["C"],
            params["gamma"],
            params["L"],
        )

        # 2. Vectorized open-loop rollout across merged N = B * K * 2.
        n = b * k * PHASES
        edge_valid = batch_inputs["edge_valid"]
        dt_h = batch_inputs["dt_h"]
        u_bar = batch_inputs["u_bar"]
        u = batch_inputs["u"]
        dq = batch_inputs["dq"]
        iq_valid = batch_inputs["iq_valid"]
        segment_start = batch_inputs["segment_start"]
        lookup_mask = batch_inputs["lookup_mask"]
        feedback_mask = batch_inputs["feedback_mask"]
        v_visible = batch_inputs["V_visible"]

        tau_n = tau[:, None, None].expand(b, k, PHASES).reshape(n, 1, 1)
        dt_n = dt_h.reshape(n, POINTS, 1)
        ev_n = edge_valid.reshape(n, POINTS, 1)
        ubar_n = u_bar.reshape(n, POINTS, 1)
        _, r_spectrum = self.spectrum_mu_and_r(dtype=dtype, device=device)
        r_vec = r_spectrum.view(1, 1, 5)

        exp_arg = torch.where(ev_n, -dt_n * r_vec / tau_n, torch.zeros_like(dt_n))
        D = torch.where(ev_n, torch.exp(exp_arg), torch.zeros_like(exp_arg))
        b_force = torch.where(ev_n, -torch.expm1(exp_arg) * ubar_n, torch.zeros_like(exp_arg))

        z_open_n = _diagonal_affine_scan(D, b_force)
        z_open = z_open_n.view(b, k, PHASES, POINTS, 5)

        # 3. Dynamic U_ref: gather open states for ref records, subtract per-curve polarization, then supported median.
        ref_record_idx = batch_inputs["ref_record_idx"]
        ref_record_valid = batch_inputs["ref_record_valid"]
        ref_interp_idx = batch_inputs["ref_interp_idx"]
        ref_interp_weight = batch_inputs["ref_interp_weight"]
        ref_curve_V = batch_inputs["ref_curve_V"]
        ref_curve_u = batch_inputs["ref_curve_u"]
        ref_curve_mask = batch_inputs["ref_curve_mask"]

        b_ix = torch.arange(b, device=device)[:, None, None]
        s_ix = torch.arange(PHASES, device=device)[None, :, None]
        z_ref_rec = z_open[b_ix, ref_record_idx, s_ix]  # [B, 2, 5, 150, 5]
        z_ref_rec = torch.where(ref_record_valid[..., None, None], z_ref_rec, torch.zeros_like(z_ref_rec))

        jl = ref_interp_idx[..., 0].unsqueeze(-1).expand(-1, -1, -1, -1, 5)
        jr = ref_interp_idx[..., 1].unsqueeze(-1).expand(-1, -1, -1, -1, 5)
        zl = z_ref_rec.gather(3, jl)
        zr = z_ref_rec.gather(3, jr)
        z_ref_interp = zl * ref_interp_weight[..., 0:1] + zr * ref_interp_weight[..., 1:2]
        z_ref_interp = torch.where(ref_curve_mask.unsqueeze(-1), z_ref_interp, torch.zeros_like(z_ref_interp))

        corrected = ref_curve_V - R[:, :, None, None] * ref_curve_u - (z_ref_interp * C[:, :, None, None, :]).sum(dim=-1)
        corrected = torch.where(ref_curve_mask, corrected, torch.zeros_like(corrected))
        if not torch.isfinite(corrected).all():
            raise ValueError("Nonfinite corrected reference curve values")

        U_ref, u_ref_sup = supported_median_curve_axis(corrected, ref_curve_mask)
        if not torch.equal(u_ref_sup, batch_inputs["ref_common_mask"]):
            raise RuntimeError("Dynamic U_ref support mismatch against R1 ref_common_mask")

        lookup_idx = batch_inputs["lookup_idx"]
        lookup_weight = batch_inputs["lookup_weight"]
        u_ref_exp = U_ref[:, None, :, :].expand(b, k, PHASES, REF_KNOTS)
        u_l = u_ref_exp.gather(3, lookup_idx[..., 0])
        u_r = u_ref_exp.gather(3, lookup_idx[..., 1])
        U_lookup = torch.where(
            lookup_mask,
            u_l * lookup_weight[..., 0] + u_r * lookup_weight[..., 1],
            torch.zeros_like(u_l),
        )

        # 4. Vectorized rank-1 closed-loop rollout (no 5x5 matrix, no B*K*2 loop).
        C_n = C[:, None, :, :].expand(b, k, PHASES, 5).reshape(n, 5)
        L_n = L[:, None, :, :].expand(b, k, PHASES, 5).reshape(n, 5)
        V_base_n = (U_lookup + R[:, None, :, None] * u).reshape(n, POINTS)

        D_steps = D.unbind(1)
        b_steps = b_force.unbind(1)
        ev_steps = ev_n.squeeze(-1).unbind(1)
        lm_steps = lookup_mask.reshape(n, POINTS).unbind(1)
        fb_steps = feedback_mask.reshape(n, POINTS).unbind(1)
        iq_steps = iq_valid.reshape(n, POINTS).unbind(1)
        vb_steps = V_base_n.unbind(1)
        vv_steps = v_visible.reshape(n, POINTS).unbind(1)

        z_prev = D.new_zeros((n, 5))
        z_prior_steps = []
        z_closed_steps = []
        v_prior_steps = []
        e_steps = []
        for j in range(POINTS):
            z_prior_j = torch.where(ev_steps[j].unsqueeze(-1), D_steps[j] * z_prev + b_steps[j], torch.zeros_like(z_prev))
            v_prior_j = torch.where(lm_steps[j], vb_steps[j] + (C_n * z_prior_j).sum(dim=-1), torch.zeros_like(vb_steps[j]))
            e_j = torch.where(fb_steps[j], vv_steps[j] - v_prior_j, torch.zeros_like(v_prior_j))
            z_closed_j = torch.where(iq_steps[j].unsqueeze(-1), z_prior_j + L_n * e_j.unsqueeze(-1), torch.zeros_like(z_prior_j))
            z_prev = z_closed_j
            z_prior_steps.append(z_prior_j)
            z_closed_steps.append(z_closed_j)
            v_prior_steps.append(v_prior_j)
            e_steps.append(e_j)

        z_prior = torch.stack(z_prior_steps, dim=1).view(b, k, PHASES, POINTS, 5)
        z_closed = torch.stack(z_closed_steps, dim=1).view(b, k, PHASES, POINTS, 5)
        V_prior = torch.stack(v_prior_steps, dim=1).view(b, k, PHASES, POINTS)
        innovation = torch.stack(e_steps, dim=1).view(b, k, PHASES, POINTS)

        delta_z = z_closed - z_open
        innovation_norm = innovation / self.sV.view(1, 1, PHASES, 1)

        init_feedback_mask = feedback_mask & segment_start
        dynamic_feedback_mask = feedback_mask & edge_valid
        innovation_dynamic = torch.where(dynamic_feedback_mask, innovation, torch.zeros_like(innovation))

        # 5. rev3 cumulative exposure strictly on edge_valid & previous_edge_valid.
        E_total, E_valid, exposure_edge = compute_exposure_rev3(delta_z, dq, edge_valid)
        exposure_dq = torch.where(exposure_edge, dq, torch.zeros_like(dq)).sum(dim=-1)

        iq_count = iq_valid.sum(dim=-1)
        ref_lookup_count = lookup_mask.sum(dim=-1)
        ref_lookup_ratio_valid = iq_count > 0
        ref_lookup_ratio = torch.where(
            ref_lookup_ratio_valid,
            ref_lookup_count.to(dtype=dtype) / iq_count.clamp_min(1).to(dtype=dtype),
            torch.zeros_like(iq_count, dtype=dtype),
        )

        outputs = {
            "param_gen_input": gen_input,
            "tau": tau,
            "R": R,
            "G": G,
            "C": C,
            "L": L,
            "gamma": gamma,
            "z_open": z_open,
            "z_ref_interp": z_ref_interp,
            "U_ref": U_ref,
            "U_ref_support": u_ref_sup,
            "U_lookup": U_lookup,
            "lookup_mask": lookup_mask,
            "feedback_mask": feedback_mask,
            "init_feedback_mask": init_feedback_mask,
            "dynamic_feedback_mask": dynamic_feedback_mask,
            "z_prior": z_prior,
            "z_closed": z_closed,
            "delta_z": delta_z,
            "V_prior": V_prior,
            "innovation": innovation,
            "innovation_norm": innovation_norm,
            "innovation_dynamic": innovation_dynamic,
            "E_total": E_total,
            "E_valid": E_valid,
            "exposure_edge": exposure_edge,
            "exposure_dq": exposure_dq,
            "ref_lookup_count": ref_lookup_count,
            "ref_lookup_ratio": ref_lookup_ratio,
            "ref_lookup_ratio_valid": ref_lookup_ratio_valid,
            "feedback_count": feedback_mask.sum(dim=-1),
            "init_feedback_count": init_feedback_mask.sum(dim=-1),
            "dynamic_feedback_count": dynamic_feedback_mask.sum(dim=-1),
            "S_chg": batch_inputs["S_chg"],
            "S_dis": batch_inputs["S_dis"],
            "S_chg_valid": batch_inputs["S_chg_valid"],
            "S_dis_valid": batch_inputs["S_dis_valid"],
            "integrated_dq": batch_inputs["integrated_dq"],
            "integrated_dq_valid": batch_inputs["integrated_dq_valid"],
        }

        for name, val in outputs.items():
            if val.is_floating_point() and not torch.isfinite(val).all():
                raise ValueError(f"Nonfinite dynamic observer output in {name}")
        return outputs
