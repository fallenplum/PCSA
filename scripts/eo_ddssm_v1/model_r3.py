"""EO-DDSSM V1 R3 four-arm model family, unified pooling, cross-record SSM, and future readout head."""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import observer_r2 as obs_r2

R3_SPEC_VERSION = "eo_ddssm_v1_r3_rev2"
ARMS: Tuple[str, ...] = ("M00", "M10", "M01", "M11")
PHYSICAL_ARMS: Tuple[str, ...] = ("M10", "M11")
ORDINARY_ARMS: Tuple[str, ...] = ("M00", "M01")
DUAL_DYNAMICS_ARMS: Tuple[str, ...] = ("M01", "M11")

RECORDS = obs_r2.RECORDS
PHASES = obs_r2.PHASES
POINTS = obs_r2.POINTS
VALID_CUTOFFS = obs_r2.VALID_CUTOFFS
BLOCK_SLICES: Tuple[Tuple[int, int], ...] = ((0, 37), (37, 75), (75, 112), (112, 150))
QUERY_RECORDS_NP = np.linspace(101, 5000, 128).round().astype(np.int64)

ORDINARY_FORWARD_ALLOWLIST: Tuple[str, ...] = (
    "calib_V_norm",
    "calib_u",
    "calib_mask",
    "ref_available",
    "ref_common_mask",
    "V_ref_raw",
    "u_ref_raw",
    "lookup_idx",
    "lookup_weight",
    "lookup_mask",
    "feedback_mask",
    "q",
    "u",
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

ORDINARY_RECORD_AXIS_KEYS: Tuple[str, ...] = (
    "lookup_idx",
    "lookup_weight",
    "lookup_mask",
    "feedback_mask",
    "q",
    "u",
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

PHYSICAL_POINT_CHANNELS: Tuple[Dict[str, Any], ...] = (
    {"name": "z_open", "dims": 5, "source": "observer.z_open"},
    {"name": "delta_z_read", "dims": 5, "source": "where(edge_valid, observer.delta_z, 0)"},
    {"name": "innovation_dynamic_norm", "dims": 1, "source": "observer.innovation_dynamic / sV"},
    {"name": "iq_valid", "dims": 1, "source": "forward_inputs.iq_valid"},
    {"name": "edge_valid", "dims": 1, "source": "forward_inputs.edge_valid"},
    {"name": "segment_start", "dims": 1, "source": "forward_inputs.segment_start"},
    {"name": "visible_v_mask", "dims": 1, "source": "forward_inputs.visible_v_mask"},
    {"name": "lookup_mask", "dims": 1, "source": "forward_inputs.lookup_mask"},
    {"name": "feedback_mask", "dims": 1, "source": "forward_inputs.feedback_mask"},
    {"name": "init_feedback_mask", "dims": 1, "source": "observer.init_feedback_mask"},
    {"name": "dynamic_feedback_mask", "dims": 1, "source": "observer.dynamic_feedback_mask"},
    {"name": "phase_sign", "dims": 1, "source": "where(iq_valid, [+1, -1], 0)"},
)

SHARED_RECORD_FIELDS: Tuple[Dict[str, Any], ...] = (
    {"name": "S_chg", "dims": 1},
    {"name": "S_dis", "dims": 1},
    {"name": "S_chg_valid", "dims": 1},
    {"name": "S_dis_valid", "dims": 1},
    {"name": "integrated_dq", "dims": 2},
    {"name": "integrated_dq_valid", "dims": 2},
    {"name": "exposure_dq", "dims": 2},
    {"name": "E_valid", "dims": 2},
    {"name": "ref_lookup_ratio", "dims": 2},
    {"name": "ref_lookup_ratio_valid", "dims": 2},
    {"name": "feedback_ratio", "dims": 2},
    {"name": "feedback_ratio_valid", "dims": 2},
)


def _derive_seed(base_seed: int, tag: str) -> int:
    """Derive a deterministic 63-bit integer seed from base_seed and a semantic tag."""
    digest = hashlib.sha256(f"eo_ddssm_v1_r3:{int(base_seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def _init_linear(layer: nn.Linear, seed: int) -> None:
    """Deterministically initialize a Linear layer on CPU matching PyTorch defaults."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5.0), generator=gen)
        if layer.bias is not None:
            fan_in = layer.weight.shape[1]
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            layer.bias.uniform_(-bound, bound, generator=gen)


def _init_sequential(seq: nn.Sequential, base_seed: int, prefix_tag: str) -> None:
    linear_idx = 0
    for mod in seq:
        if isinstance(mod, nn.Linear):
            _init_linear(mod, _derive_seed(base_seed, f"{prefix_tag}.linear{linear_idx}"))
            linear_idx += 1


def _inv_softplus(val: float) -> float:
    return math.log(math.expm1(float(val)))


def get_arm_forward_allowlist(arm: str) -> Tuple[str, ...]:
    if arm in PHYSICAL_ARMS:
        return obs_r2.FORWARD_ALLOWLIST
    if arm in ORDINARY_ARMS:
        return ORDINARY_FORWARD_ALLOWLIST
    raise ValueError(f"Unknown arm {arm!r}")


def extract_arm_forward_inputs(
    cache: Mapping[str, np.ndarray],
    arm: str,
    indices: Sequence[int] | np.ndarray | slice | None = None,
    *,
    cutoff: int = 100,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Extract strictly allowlisted deployable forward inputs for one arm from an R1 cache."""
    if arm in PHYSICAL_ARMS:
        return obs_r2.extract_forward_inputs(cache, indices, cutoff=cutoff, device=device, dtype=dtype)
    if arm not in ORDINARY_ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    if cutoff not in VALID_CUTOFFS:
        raise ValueError(f"cutoff must be one of {VALID_CUTOFFS}, got {cutoff}")
    record_keys = set(ORDINARY_RECORD_AXIS_KEYS)
    out: Dict[str, torch.Tensor] = {}
    for key in ORDINARY_FORWARD_ALLOWLIST:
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


def build_early20_static_summary(batch_inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Assemble fixed 100-dim early-20 static input ``[B,100]`` (exact R2 layout, no params)."""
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


def _compute_shared_record_stats(batch_inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Compute the unified 20-dim record-level geometric/coverage fields ``[B, K, 20]``."""
    dq = batch_inputs["dq"]
    edge_valid = batch_inputs["edge_valid"]
    iq_valid = batch_inputs["iq_valid"]
    lookup_mask = batch_inputs["lookup_mask"]
    feedback_mask = batch_inputs["feedback_mask"]
    dtype = dq.dtype

    previous_edge_valid = torch.cat(
        (torch.zeros_like(edge_valid[..., :1]), edge_valid[..., :-1]), dim=-1
    )
    exposure_edge = edge_valid & previous_edge_valid
    exposure_dq = torch.where(exposure_edge, dq, torch.zeros_like(dq)).sum(dim=-1)  # [B, K, 2]
    e_valid = exposure_edge.any(dim=-1)  # [B, K, 2]

    iq_count = iq_valid.sum(dim=-1)
    ratio_valid = iq_count > 0
    denom = iq_count.clamp_min(1).to(dtype=dtype)
    ref_lookup_ratio = torch.where(
        ratio_valid,
        lookup_mask.sum(dim=-1).to(dtype=dtype) / denom,
        torch.zeros_like(denom),
    )
    feedback_ratio = torch.where(
        ratio_valid,
        feedback_mask.sum(dim=-1).to(dtype=dtype) / denom,
        torch.zeros_like(denom),
    )

    s_chg = torch.where(
        batch_inputs["S_chg_valid"],
        batch_inputs["S_chg"],
        torch.zeros_like(batch_inputs["S_chg"]),
    )
    s_dis = torch.where(
        batch_inputs["S_dis_valid"],
        batch_inputs["S_dis"],
        torch.zeros_like(batch_inputs["S_dis"]),
    )
    int_dq = torch.where(
        batch_inputs["integrated_dq_valid"],
        batch_inputs["integrated_dq"],
        torch.zeros_like(batch_inputs["integrated_dq"]),
    )
    exp_dq = torch.where(e_valid, exposure_dq, torch.zeros_like(exposure_dq))

    return torch.cat(
        (
            s_chg.unsqueeze(-1),
            s_dis.unsqueeze(-1),
            batch_inputs["S_chg_valid"].to(dtype=dtype).unsqueeze(-1),
            batch_inputs["S_dis_valid"].to(dtype=dtype).unsqueeze(-1),
            int_dq,
            batch_inputs["integrated_dq_valid"].to(dtype=dtype),
            exp_dq,
            e_valid.to(dtype=dtype),
            ref_lookup_ratio,
            ratio_valid.to(dtype=dtype),
            feedback_ratio,
            ratio_valid.to(dtype=dtype),
        ),
        dim=-1,
    )


def _ordered_phase_pooling(point_out: torch.Tensor, iq_valid: torch.Tensor) -> torch.Tensor:
    """Unified ordered pooling over ``[B, K, 2, 150, 32]`` -> ``[B, K, 458]``."""
    b, k, phases, pts, dim = point_out.shape
    if phases != PHASES or pts != POINTS or dim != 32:
        raise ValueError(f"Expected [B,K,2,150,32], got {tuple(point_out.shape)}")
    dtype = point_out.dtype
    device = point_out.device

    clean_pts = torch.where(iq_valid.unsqueeze(-1), point_out, torch.zeros_like(point_out))
    phase_count = iq_valid.sum(dim=-1)  # [B, K, 2]
    phase_valid = phase_count > 0  # [B, K, 2]
    mean_all = clean_pts.sum(dim=-2) / phase_count.clamp_min(1).to(dtype=dtype).unsqueeze(-1)
    mean_all = torch.where(phase_valid.unsqueeze(-1), mean_all, torch.zeros_like(mean_all))

    pos = torch.arange(pts, device=device, dtype=torch.long).view(1, 1, 1, pts)
    first_idx = torch.where(iq_valid, pos, torch.full_like(pos, pts)).amin(dim=-1).clamp_max(pts - 1)
    last_idx = torch.where(iq_valid, pos, torch.full_like(pos, -1)).amax(dim=-1).clamp_min(0)
    first_feat = clean_pts.gather(3, first_idx[..., None, None].expand(-1, -1, -1, 1, dim)).squeeze(3)
    last_feat = clean_pts.gather(3, last_idx[..., None, None].expand(-1, -1, -1, 1, dim)).squeeze(3)
    first_feat = torch.where(phase_valid.unsqueeze(-1), first_feat, torch.zeros_like(first_feat))
    last_feat = torch.where(phase_valid.unsqueeze(-1), last_feat, torch.zeros_like(last_feat))

    block_means = []
    block_valids = []
    for start, stop in BLOCK_SLICES:
        bm = iq_valid[..., start:stop]
        bc = bm.sum(dim=-1)
        bv = bc > 0
        bmean = clean_pts[..., start:stop, :].sum(dim=-2) / bc.clamp_min(1).to(dtype=dtype).unsqueeze(-1)
        bmean = torch.where(bv.unsqueeze(-1), bmean, torch.zeros_like(bmean))
        block_means.append(bmean)
        block_valids.append(bv.to(dtype=dtype))

    per_phase = torch.cat(
        (
            mean_all,
            first_feat,
            last_feat,
            *block_means,
            phase_valid.to(dtype=dtype).unsqueeze(-1),
            torch.stack(block_valids, dim=-1),
        ),
        dim=-1,
    )  # [B, K, 2, 229]
    return per_phase.reshape(b, k, PHASES * 229)


class OrdinaryIntraRecordEncoder(nn.Module):
    """Ordinary point-by-point 32-dim selective ZOH SSM baseline encoder (M00/M01)."""

    STATE_DIM = 32
    CTX_DIM = 16
    POINT_GEOM_DIM = 14
    VIS_V_DIM = 2

    def __init__(self, calibration: Mapping[str, Any], *, init_seed: int = 2024) -> None:
        super().__init__()
        calib_v_mean = [float(x) for x in calibration["calib_V_mean"]]
        p0, p1 = calibration["phases"]["phase0"], calibration["phases"]["phase1"]
        s_v = [float(p0["sV_V"]), float(p1["sV_V"])]
        if len(calib_v_mean) != 2 or any((not math.isfinite(v)) or v <= 0.0 for v in s_v):
            raise ValueError("Invalid fold calibration for OrdinaryIntraRecordEncoder")

        self.register_buffer("calib_V_mean", torch.tensor(calib_v_mean, dtype=torch.float32))
        self.register_buffer("sV", torch.tensor(s_v, dtype=torch.float32))

        self.ctx_fc = nn.Linear(obs_r2.PARAM_GEN_DIM, self.CTX_DIM)
        self.ctx_act = nn.SiLU()
        self.in_proj = nn.Linear(self.POINT_GEOM_DIM + self.VIS_V_DIM + self.CTX_DIM, self.STATE_DIM)
        self.in_act = nn.SiLU()
        self.W_delta = nn.Linear(self.STATE_DIM, self.STATE_DIM)
        self.W_B = nn.Linear(self.STATE_DIM, self.STATE_DIM)
        self.W_C = nn.Linear(self.STATE_DIM, self.STATE_DIM)
        self.W_out = nn.Linear(self.STATE_DIM, self.STATE_DIM)
        self.lambda_raw = nn.Parameter(torch.full((self.STATE_DIM,), _inv_softplus(1.0), dtype=torch.float32))
        self.v_head = nn.Sequential(
            nn.Linear(self.STATE_DIM + self.POINT_GEOM_DIM + self.CTX_DIM, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self._reset_parameters(init_seed)

    def _reset_parameters(self, init_seed: int) -> None:
        _init_linear(self.ctx_fc, _derive_seed(init_seed, "ordinary_intra_ctx.fc"))
        _init_linear(self.in_proj, _derive_seed(init_seed, "ordinary_intra_ssm.in_proj"))
        _init_linear(self.W_delta, _derive_seed(init_seed, "ordinary_intra_ssm.W_delta"))
        _init_linear(self.W_B, _derive_seed(init_seed, "ordinary_intra_ssm.W_B"))
        _init_linear(self.W_C, _derive_seed(init_seed, "ordinary_intra_ssm.W_C"))
        _init_linear(self.W_out, _derive_seed(init_seed, "ordinary_intra_ssm.W_out"))
        with torch.no_grad():
            self.lambda_raw.fill_(_inv_softplus(1.0))
        _init_sequential(self.v_head, init_seed, "ordinary_intra_vhead")

    def _validate_inputs(self, batch_inputs: Mapping[str, torch.Tensor]) -> Tuple[int, int, torch.dtype, torch.device]:
        keys = set(batch_inputs.keys())
        expected = set(ORDINARY_FORWARD_ALLOWLIST)
        if keys != expected:
            extra = sorted(keys - expected)
            missing = sorted(expected - keys)
            raise ValueError(f"Ordinary forward allowlist mismatch: extra={extra}, missing={missing}")
        q = batch_inputs["q"]
        if q.ndim != 4 or q.shape[2:] != (PHASES, POINTS):
            raise ValueError(f"q must have shape [B,K,2,150], got {tuple(q.shape)}")
        b, k = int(q.shape[0]), int(q.shape[1])
        if k not in VALID_CUTOFFS:
            raise ValueError(f"Record axis length K must be one of {VALID_CUTOFFS}, got {k}")
        dtype, device = q.dtype, q.device
        for key in ORDINARY_FORWARD_ALLOWLIST:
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
        if (batch_inputs["lookup_idx"] < 0).any() or (batch_inputs["lookup_idx"] >= obs_r2.REF_KNOTS).any():
            raise ValueError("lookup_idx out of bounds [0, 64)")
        return b, k, dtype, device

    def forward(self, batch_inputs: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        b, k, dtype, device = self._validate_inputs(batch_inputs)

        iq_valid = batch_inputs["iq_valid"]
        edge_valid = batch_inputs["edge_valid"]
        segment_start = batch_inputs["segment_start"]
        lookup_mask = batch_inputs["lookup_mask"]
        visible_v_mask = batch_inputs["visible_v_mask"]
        feedback_mask = batch_inputs["feedback_mask"]

        # 1. Lookup static V_ref_raw and u_ref_raw on 64-knot grid.
        lookup_idx = batch_inputs["lookup_idx"]
        lookup_weight = batch_inputs["lookup_weight"]
        v_ref_exp = batch_inputs["V_ref_raw"][:, None, :, :].expand(b, k, PHASES, obs_r2.REF_KNOTS)
        u_ref_exp = batch_inputs["u_ref_raw"][:, None, :, :].expand(b, k, PHASES, obs_r2.REF_KNOTS)
        v_ref_l = v_ref_exp.gather(3, lookup_idx[..., 0])
        v_ref_r = v_ref_exp.gather(3, lookup_idx[..., 1])
        u_ref_l = u_ref_exp.gather(3, lookup_idx[..., 0])
        u_ref_r = u_ref_exp.gather(3, lookup_idx[..., 1])
        v_ref_lookup = torch.where(
            lookup_mask, v_ref_l * lookup_weight[..., 0] + v_ref_r * lookup_weight[..., 1], torch.zeros_like(v_ref_l)
        )
        u_ref_lookup = torch.where(
            lookup_mask, u_ref_l * lookup_weight[..., 0] + u_ref_r * lookup_weight[..., 1], torch.zeros_like(u_ref_l)
        )

        # 2. Construct fixed 14-dim g_j, 2-dim visible V features, and 16-dim static battery context.
        v_mean = self.calib_V_mean.to(dtype=dtype).view(1, 1, PHASES, 1)
        s_v = self.sV.to(dtype=dtype).view(1, 1, PHASES, 1)

        q_clean = torch.where(iq_valid, batch_inputs["q"], torch.zeros_like(batch_inputs["q"]))
        u_clean = torch.where(iq_valid, batch_inputs["u"], torch.zeros_like(batch_inputs["u"]))
        dq_clean = torch.where(iq_valid, batch_inputs["dq"], torch.zeros_like(batch_inputs["dq"]))
        dt_clean = torch.where(iq_valid, batch_inputs["dt_h"], torch.zeros_like(batch_inputs["dt_h"]))
        ubar_clean = torch.where(iq_valid, batch_inputs["u_bar"], torch.zeros_like(batch_inputs["u_bar"]))

        valid_lookup = iq_valid & lookup_mask
        v_ref_norm = torch.where(valid_lookup, (v_ref_lookup - v_mean) / s_v, torch.zeros_like(v_ref_lookup))
        u_ref_feat = torch.where(valid_lookup, u_ref_lookup, torch.zeros_like(u_ref_lookup))

        phase_sign_val = torch.tensor([1.0, -1.0], device=device, dtype=dtype).view(1, 1, PHASES, 1)
        phase_sign = torch.where(iq_valid, phase_sign_val.expand(b, k, PHASES, POINTS), torch.zeros_like(q_clean))

        g_j = torch.stack(
            (
                q_clean,
                u_clean,
                dq_clean,
                dt_clean,
                ubar_clean,
                v_ref_norm,
                u_ref_feat,
                iq_valid.to(dtype=dtype),
                (edge_valid & iq_valid).to(dtype=dtype),
                (segment_start & iq_valid).to(dtype=dtype),
                valid_lookup.to(dtype=dtype),
                (visible_v_mask & iq_valid).to(dtype=dtype),
                (feedback_mask & iq_valid).to(dtype=dtype),
                phase_sign,
            ),
            dim=-1,
        )  # [B, K, 2, 150, 14]

        vis_valid = iq_valid & visible_v_mask
        v_vis_clean = torch.where(vis_valid, (batch_inputs["V_visible"] - v_mean) / s_v, torch.zeros_like(q_clean))
        v_vis_rel = torch.where(
            vis_valid & lookup_mask, (batch_inputs["V_visible"] - v_ref_lookup) / s_v, torch.zeros_like(q_clean)
        )
        vis_feats = torch.stack((v_vis_clean, v_vis_rel), dim=-1)  # [B, K, 2, 150, 2]

        summary100 = build_early20_static_summary(batch_inputs)
        ctx = self.ctx_act(self.ctx_fc(summary100))  # [B, 16]
        ctx_exp = ctx[:, None, None, None, :].expand(b, k, PHASES, POINTS, self.CTX_DIM)
        ctx_clean = torch.where(iq_valid.unsqueeze(-1), ctx_exp, torch.zeros_like(ctx_exp))

        # 3. 32-dim selective ZOH intra-record SSM across merged N = B * K * 2.
        raw_in = torch.cat((g_j, vis_feats, ctx_clean), dim=-1)  # [B, K, 2, 150, 32]
        x_j = torch.where(iq_valid.unsqueeze(-1), self.in_act(self.in_proj(raw_in)), torch.zeros_like(raw_in))

        delta = F.softplus(self.W_delta(x_j)) + 1e-4
        lam = (F.softplus(self.lambda_raw) + 1e-4).to(dtype=dtype).view(1, 1, 1, 1, self.STATE_DIM)
        v_in = torch.tanh(self.W_B(x_j))
        c_gate = torch.sigmoid(self.W_C(x_j))

        arg = -lam * delta
        a = torch.exp(arg)
        b_force = (-torch.expm1(arg) / lam) * v_in

        a_scan = torch.where((iq_valid & edge_valid).unsqueeze(-1), a, torch.zeros_like(a))
        b_scan = torch.where(iq_valid.unsqueeze(-1), b_force, torch.zeros_like(b_force))

        n = b * k * PHASES
        h = obs_r2._diagonal_affine_scan(
            a_scan.reshape(n, POINTS, self.STATE_DIM),
            b_scan.reshape(n, POINTS, self.STATE_DIM),
        ).view(b, k, PHASES, POINTS, self.STATE_DIM)

        p_j = torch.where(iq_valid.unsqueeze(-1), self.W_out(c_gate * h), torch.zeros_like(h))

        # 4. Ordinary causal auxiliary V_prior strictly from reset_h_prev, g_j, and ctx (never current h_j).
        h_prev = torch.cat((torch.zeros_like(h[:, :, :, :1, :]), h[:, :, :, :-1, :]), dim=3)
        reset_h_prev = torch.where(edge_valid.unsqueeze(-1), h_prev, torch.zeros_like(h_prev))
        v_head_in = torch.cat((reset_h_prev, g_j, ctx_clean), dim=-1)  # [B, K, 2, 150, 62]
        v_head_in = torch.where(lookup_mask.unsqueeze(-1), v_head_in, torch.zeros_like(v_head_in))
        v_norm_pred = self.v_head(v_head_in).squeeze(-1)
        v_prior = torch.where(lookup_mask, v_ref_lookup + s_v * v_norm_pred, torch.zeros_like(v_ref_lookup))

        return {
            "point_out": p_j,
            "h_intra": h,
            "V_prior": v_prior,
            "V_ref_lookup": v_ref_lookup,
            "u_ref_lookup": u_ref_lookup,
            "ctx": ctx,
            "g_j": g_j,
        }


class PhysicalPointEncoder(nn.Module):
    """Standalone point encoder strictly accepting only the registered 20-dim tensor."""

    INPUT_DIM = 20
    OUTPUT_DIM = 32

    def __init__(self, *, init_seed: int = 2024) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(self.INPUT_DIM, self.OUTPUT_DIM),
            nn.SiLU(),
            nn.Linear(self.OUTPUT_DIM, self.OUTPUT_DIM),
        )
        _init_sequential(self.net, init_seed, "physical_point_encoder")

    def forward(self, features20: torch.Tensor, iq_valid: torch.Tensor) -> torch.Tensor:
        if features20.shape[-1] != self.INPUT_DIM:
            raise ValueError(f"PhysicalPointEncoder strictly requires 20-dim input, got {features20.shape[-1]}")
        clean_in = torch.where(iq_valid.unsqueeze(-1), features20, torch.zeros_like(features20))
        out = self.net(clean_in)
        return torch.where(iq_valid.unsqueeze(-1), out, torch.zeros_like(out))


class PhysicalIntraRecordEncoder(nn.Module):
    """Physical intra-record module wrapping R2 ElectrochemicalObserver + strict 20-dim readout."""

    def __init__(
        self,
        calibration: Mapping[str, Any],
        *,
        init_seed: int = 2024,
        learnable_spectrum: bool = False,
    ) -> None:
        super().__init__()
        self.observer = obs_r2.ElectrochemicalObserver(
            calibration,
            init_seed=init_seed,
            learnable_spectrum=learnable_spectrum,
        )
        self.point_encoder = PhysicalPointEncoder(init_seed=init_seed)

    def forward(
        self,
        batch_inputs: Mapping[str, torch.Tensor],
        *,
        zero_feedback_channels: bool = False,
    ) -> Dict[str, torch.Tensor]:
        obs_out = self.observer(batch_inputs)

        iq_valid = batch_inputs["iq_valid"]
        edge_valid = batch_inputs["edge_valid"]
        segment_start = batch_inputs["segment_start"]
        visible_v_mask = batch_inputs["visible_v_mask"]
        lookup_mask = batch_inputs["lookup_mask"]
        feedback_mask = batch_inputs["feedback_mask"]
        init_fb_mask = obs_out["init_feedback_mask"]
        dyn_fb_mask = obs_out["dynamic_feedback_mask"]

        dtype = obs_out["z_open"].dtype
        device = obs_out["z_open"].device
        b, k = int(iq_valid.shape[0]), int(iq_valid.shape[1])

        z_open = torch.where(iq_valid.unsqueeze(-1), obs_out["z_open"], torch.zeros_like(obs_out["z_open"]))
        # Only mask delta_z at point-encoder readout without mutating obs_out['delta_z'] or E_total.
        delta_z_read = torch.where((edge_valid & iq_valid).unsqueeze(-1), obs_out["delta_z"], torch.zeros_like(obs_out["delta_z"]))
        inn_dyn_norm = obs_out["innovation_dynamic"] / self.observer.sV.to(dtype=dtype).view(1, 1, PHASES, 1)
        inn_dyn_norm = torch.where(iq_valid, inn_dyn_norm, torch.zeros_like(inn_dyn_norm))

        e_total_log1p = torch.where(
            obs_out["E_valid"].unsqueeze(-1),
            torch.log1p(obs_out["E_total"].clamp_min(0.0)),
            torch.zeros_like(obs_out["E_total"]),
        )  # [B, K, 2, 5]

        if zero_feedback_channels:
            delta_z_read = torch.zeros_like(delta_z_read)
            inn_dyn_norm = torch.zeros_like(inn_dyn_norm)
            e_total_log1p = torch.zeros_like(e_total_log1p)

        phase_sign_val = torch.tensor([1.0, -1.0], device=device, dtype=dtype).view(1, 1, PHASES, 1)
        phase_sign = torch.where(iq_valid, phase_sign_val.expand(b, k, PHASES, POINTS), torch.zeros_like(inn_dyn_norm))

        features20 = torch.cat(
            (
                z_open,
                delta_z_read,
                inn_dyn_norm.unsqueeze(-1),
                iq_valid.to(dtype=dtype).unsqueeze(-1),
                (edge_valid & iq_valid).to(dtype=dtype).unsqueeze(-1),
                (segment_start & iq_valid).to(dtype=dtype).unsqueeze(-1),
                (visible_v_mask & iq_valid).to(dtype=dtype).unsqueeze(-1),
                (lookup_mask & iq_valid).to(dtype=dtype).unsqueeze(-1),
                (feedback_mask & iq_valid).to(dtype=dtype).unsqueeze(-1),
                (init_fb_mask & iq_valid).to(dtype=dtype).unsqueeze(-1),
                (dyn_fb_mask & iq_valid).to(dtype=dtype).unsqueeze(-1),
                phase_sign.unsqueeze(-1),
            ),
            dim=-1,
        )  # [B, K, 2, 150, 20]

        point_out = self.point_encoder(features20, iq_valid)

        return {
            "point_out": point_out,
            "V_prior": obs_out["V_prior"],
            "obs_out": obs_out,
            "e_total_log1p": e_total_log1p.reshape(b, k, 10),
            "features20": features20,
        }


class CrossRecordSSMLayer(nn.Module):
    """Single 64-dim selective cross-record SSM layer (ordinary dissipative or 32+32 dual-dynamics)."""

    DIM = 64
    HALF_DIM = 32

    def __init__(self, *, dual_dynamics: bool, layer_idx: int, init_seed: int = 2024) -> None:
        super().__init__()
        self.dual_dynamics = bool(dual_dynamics)
        self.layer_idx = int(layer_idx)

        self.W_in = nn.Linear(self.DIM, self.DIM)
        self.act = nn.SiLU()
        self.W_delta = nn.Linear(self.DIM, self.DIM)
        self.W_B = nn.Linear(self.DIM, self.DIM)
        self.W_C = nn.Linear(self.DIM, self.DIM)
        self.W_out = nn.Linear(self.DIM, self.DIM)

        lambda_dim = self.HALF_DIM if self.dual_dynamics else self.DIM
        self.lambda_raw = nn.Parameter(torch.full((lambda_dim,), _inv_softplus(1.0), dtype=torch.float32))
        if self.dual_dynamics:
            self.age_gain_raw = nn.Parameter(torch.full((self.HALF_DIM,), _inv_softplus(1.0), dtype=torch.float32))
        else:
            self.register_parameter("age_gain_raw", None)

        self._reset_parameters(init_seed)

    def _reset_parameters(self, init_seed: int) -> None:
        prefix = f"cross_layer_{self.layer_idx}_common"
        _init_linear(self.W_in, _derive_seed(init_seed, f"{prefix}.W_in"))
        _init_linear(self.W_delta, _derive_seed(init_seed, f"{prefix}.W_delta"))
        _init_linear(self.W_B, _derive_seed(init_seed, f"{prefix}.W_B"))
        _init_linear(self.W_C, _derive_seed(init_seed, f"{prefix}.W_C"))
        _init_linear(self.W_out, _derive_seed(init_seed, f"{prefix}.W_out"))
        with torch.no_grad():
            self.lambda_raw.fill_(_inv_softplus(1.0))
            if self.age_gain_raw is not None:
                self.age_gain_raw.fill_(_inv_softplus(1.0))

    def forward(self, x: torch.Tensor, record_valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        rv = record_valid.unsqueeze(-1)
        x_clean = torch.where(rv, x, torch.zeros_like(x))
        p = self.act(self.W_in(x_clean))
        raw_delta = self.W_delta(p)
        raw_B = self.W_B(p)
        raw_C = self.W_C(p)
        dtype = x.dtype

        if not self.dual_dynamics:
            delta = F.softplus(raw_delta) + 1e-4
            lam = (F.softplus(self.lambda_raw) + 1e-4).to(dtype=dtype).view(1, 1, self.DIM)
            arg = -lam * delta
            a_raw = torch.exp(arg)
            b_raw = (-torch.expm1(arg) / lam) * torch.tanh(raw_B)
        else:
            delta_rec = F.softplus(raw_delta[..., : self.HALF_DIM]) + 1e-4
            lam_rec = (F.softplus(self.lambda_raw) + 1e-4).to(dtype=dtype).view(1, 1, self.HALF_DIM)
            arg_rec = -lam_rec * delta_rec
            a_rec = torch.exp(arg_rec)
            b_rec = (-torch.expm1(arg_rec) / lam_rec) * torch.tanh(raw_B[..., : self.HALF_DIM])

            pos_gain = F.softplus(self.age_gain_raw).to(dtype=dtype).view(1, 1, self.HALF_DIM)
            a_age = torch.ones_like(a_rec)
            b_age = (
                F.softplus(raw_B[..., self.HALF_DIM :])
                * torch.sigmoid(raw_delta[..., self.HALF_DIM :])
                * pos_gain
                / 100.0
            )
            a_raw = torch.cat((a_rec, a_age), dim=-1)
            b_raw = torch.cat((b_rec, b_age), dim=-1)

        # Carry true hidden state across missing records by setting (a=1, b=0) BEFORE recurrence.
        a = torch.where(rv, a_raw, torch.ones_like(a_raw))
        b = torch.where(rv, b_raw, torch.zeros_like(b_raw))
        h = obs_r2._diagonal_affine_scan(a, b)
        read = torch.sigmoid(raw_C) * h
        y = torch.where(rv, self.W_out(read), torch.zeros_like(h))
        return y, h


class CrossRecordSSM(nn.Module):
    """Two-layer 64-dim cross-record selective SSM (Module 2)."""

    def __init__(self, *, dual_dynamics: bool, init_seed: int = 2024) -> None:
        super().__init__()
        self.dual_dynamics = bool(dual_dynamics)
        self.layer0 = CrossRecordSSMLayer(dual_dynamics=self.dual_dynamics, layer_idx=0, init_seed=init_seed)
        self.layer1 = CrossRecordSSMLayer(dual_dynamics=self.dual_dynamics, layer_idx=1, init_seed=init_seed)

    def forward(self, tokens: torch.Tensor, record_valid: torch.Tensor) -> Dict[str, Any]:
        y0, h0 = self.layer0(tokens, record_valid)
        y1, h1 = self.layer1(y0, record_valid)
        return {"y0": y0, "y1": y1, "h0": h0, "h1": h1}


class FutureReadoutHead(nn.Module):
    """Unified FQ-style future anchor + delta query head shared identically across all 4 arms."""

    TOKEN_DIM = 64
    SUMMARY_DIM = 128

    def __init__(self, *, init_seed: int = 2024) -> None:
        super().__init__()
        self.anchor_mlp = nn.Sequential(
            nn.Linear(self.SUMMARY_DIM, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.query_mlp = nn.Sequential(
            nn.Linear(self.SUMMARY_DIM + 1 + 6, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.register_buffer("query_records", torch.tensor(QUERY_RECORDS_NP, dtype=torch.float32), persistent=True)
        _init_sequential(self.anchor_mlp, init_seed, "future_readout_anchor")
        _init_sequential(self.query_mlp, init_seed, "future_readout_query")

    @staticmethod
    def build_time_features(t: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            (
                t / 5.0,
                torch.log1p(t),
                torch.sin(t),
                -torch.expm1(-t / 0.15),
                -torch.expm1(-t / 0.5),
                -torch.expm1(-t / 2.0),
            ),
            dim=-1,
        )

    @staticmethod
    def summarize(layer2_out: torch.Tensor, record_valid: torch.Tensor) -> torch.Tensor:
        b, k, dim = layer2_out.shape
        dtype = layer2_out.dtype
        device = layer2_out.device
        clean_y = torch.where(record_valid.unsqueeze(-1), layer2_out, torch.zeros_like(layer2_out))
        cnt = record_valid.sum(dim=1)
        any_valid = cnt > 0
        mean_y = clean_y.sum(dim=1) / cnt.clamp_min(1).to(dtype=dtype).unsqueeze(-1)
        mean_y = torch.where(any_valid.unsqueeze(-1), mean_y, torch.zeros_like(mean_y))

        pos = torch.arange(k, device=device, dtype=torch.long).view(1, k)
        last_idx = torch.where(record_valid, pos, torch.full_like(pos, -1)).amax(dim=1).clamp_min(0)
        last_y = clean_y.gather(1, last_idx.view(b, 1, 1).expand(b, 1, dim)).squeeze(1)
        last_y = torch.where(any_valid.unsqueeze(-1), last_y, torch.zeros_like(last_y))
        return torch.cat((mean_y, last_y), dim=-1)  # [B, 128]

    def evaluate_at_t(self, summary: torch.Tensor, anchor: torch.Tensor, t_vals: torch.Tensor) -> torch.Tensor:
        """Evaluate ``anchor + f(t) - f(0)`` at arbitrary scalar/vector ``t_vals``."""
        if t_vals.ndim == 1:
            t_b = t_vals.unsqueeze(0).expand(summary.shape[0], -1)
        elif t_vals.ndim == 2:
            t_b = t_vals
        else:
            raise ValueError(f"t_vals must be 1D or 2D, got {tuple(t_vals.shape)}")
        tf = self.build_time_features(t_b)
        n_q = t_b.shape[1]
        inp = torch.cat(
            (
                summary[:, None, :].expand(-1, n_q, -1),
                anchor[:, None, None].expand(-1, n_q, -1),
                tf,
            ),
            dim=-1,
        )
        f_t = self.query_mlp(inp).squeeze(-1)

        t0 = torch.zeros((summary.shape[0], 1), device=summary.device, dtype=summary.dtype)
        tf0 = self.build_time_features(t0)
        inp0 = torch.cat((summary.unsqueeze(1), anchor.view(-1, 1, 1), tf0), dim=-1)
        f_0 = self.query_mlp(inp0).squeeze(-1)  # [B, 1]
        return anchor.unsqueeze(-1) + f_t - f_0

    def forward(self, layer2_out: torch.Tensor, record_valid: torch.Tensor, cutoff: int) -> Dict[str, torch.Tensor]:
        if cutoff not in VALID_CUTOFFS:
            raise ValueError(f"cutoff must be one of {VALID_CUTOFFS}, got {cutoff}")
        summary = self.summarize(layer2_out, record_valid)
        anchor = self.anchor_mlp(summary).squeeze(-1)  # [B]
        t = (self.query_records.to(dtype=layer2_out.dtype) - float(cutoff)) / 1000.0
        queries = self.evaluate_at_t(summary, anchor, t)
        return {"anchor": anchor, "queries": queries, "summary": summary}


class EODDSSMModel(nn.Module):
    """Integrated four-arm EO-DDSSM V1 model with explicit Module 1/Module 2/Head interfaces."""

    def __init__(
        self,
        arm: str,
        calibration: Mapping[str, Any],
        *,
        seed: int = 2024,
        learnable_spectrum: bool = False,
    ) -> None:
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
        self.arm = str(arm)
        self.seed = int(seed)
        self.is_physical = arm in PHYSICAL_ARMS
        self.is_dual_dynamics = arm in DUAL_DYNAMICS_ARMS

        if self.is_physical:
            self.intra_encoder: nn.Module = PhysicalIntraRecordEncoder(
                calibration,
                init_seed=self.seed,
                learnable_spectrum=learnable_spectrum,
            )
            rec_in_dim = 488
            rec_tag = "physical_record_proj"
        else:
            self.intra_encoder = OrdinaryIntraRecordEncoder(calibration, init_seed=self.seed)
            rec_in_dim = 478
            rec_tag = "ordinary_record_proj"

        self.record_proj = nn.Sequential(
            nn.Linear(rec_in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        _init_sequential(self.record_proj, self.seed, rec_tag)

        self.module2 = CrossRecordSSM(dual_dynamics=self.is_dual_dynamics, init_seed=self.seed)
        self.head = FutureReadoutHead(init_seed=self.seed)

        self._call_counters: Dict[str, int] = {}
        self.reset_call_counters()
        self._register_call_hooks()

    def reset_call_counters(self) -> None:
        self._call_counters = {
            "module1_calls": 0,
            "module2_calls": 0,
            "head_calls": 0,
            "observer_calls": 0,
            "param_gen_calls": 0,
        }

    def get_call_counters(self) -> Dict[str, int]:
        return dict(self._call_counters)

    def _register_call_hooks(self) -> None:
        self.intra_encoder.register_forward_hook(lambda _m, _in, _out: self._inc("module1_calls"))
        self.module2.register_forward_hook(lambda _m, _in, _out: self._inc("module2_calls"))
        self.head.register_forward_hook(lambda _m, _in, _out: self._inc("head_calls"))
        if self.is_physical:
            self.intra_encoder.observer.register_forward_hook(lambda _m, _in, _out: self._inc("observer_calls"))
            self.intra_encoder.observer.param_fc2.register_forward_hook(
                lambda _m, _in, _out: self._inc("param_gen_calls")
            )

    def _inc(self, key: str) -> None:
        self._call_counters[key] = self._call_counters.get(key, 0) + 1

    def encode_records(
        self,
        forward_inputs: Mapping[str, torch.Tensor],
        *,
        zero_feedback_channels: bool = False,
    ) -> Dict[str, Any]:
        """Execute Module 1 + unified ordered pooling + shared record projection once."""
        if zero_feedback_channels and not self.is_physical:
            raise ValueError("zero_feedback_channels is only defined for physical arms M10/M11")

        if self.is_physical:
            intra_out = self.intra_encoder(forward_inputs, zero_feedback_channels=zero_feedback_channels)
        else:
            intra_out = self.intra_encoder(forward_inputs)

        iq_valid = forward_inputs["iq_valid"]
        record_valid = iq_valid.any(dim=(-1, -2))  # [B, K]
        pooled = _ordered_phase_pooling(intra_out["point_out"], iq_valid)  # [B, K, 458]
        shared20 = _compute_shared_record_stats(forward_inputs)  # [B, K, 20]

        if self.is_physical:
            rec_raw = torch.cat((pooled, shared20, intra_out["e_total_log1p"]), dim=-1)  # [B, K, 488]
        else:
            rec_raw = torch.cat((pooled, shared20), dim=-1)  # [B, K, 478]

        rec_raw = torch.where(record_valid.unsqueeze(-1), rec_raw, torch.zeros_like(rec_raw))
        tokens = torch.where(record_valid.unsqueeze(-1), self.record_proj(rec_raw), torch.zeros_like(rec_raw[..., :64]))

        return {
            "tokens": tokens,
            "record_valid": record_valid,
            "V_prior": intra_out["V_prior"],
            "pooled458": pooled,
            "shared20": shared20,
            "intra_out": intra_out,
        }

    def forecast_from_tokens(
        self,
        tokens: torch.Tensor,
        record_valid: torch.Tensor,
        cutoff: int,
    ) -> Dict[str, Any]:
        """Run Module 2 + shared future readout head on sliced/full record tokens."""
        m2_out = self.module2(tokens, record_valid)
        head_out = self.head(m2_out["y1"], record_valid, cutoff=cutoff)
        return {
            "anchor": head_out["anchor"],
            "queries": head_out["queries"],
            "summary": head_out["summary"],
            "m2_out": m2_out,
        }

    def forward(
        self,
        forward_inputs: Mapping[str, torch.Tensor],
        cutoff: int | None = None,
        *,
        zero_feedback_channels: bool = False,
    ) -> Dict[str, Any]:
        k = int(forward_inputs["q"].shape[1])
        if cutoff is not None and int(cutoff) != k:
            raise ValueError(
                f"Direct forward expects forward_inputs record length ({k}) == cutoff ({cutoff}); "
                "for training prefix reuse call encode_records(K100) then forecast_from_tokens(tokens[:, :K], ...)"
            )
        enc = self.encode_records(forward_inputs, zero_feedback_channels=zero_feedback_channels)
        fc = self.forecast_from_tokens(enc["tokens"], enc["record_valid"], cutoff=k)
        return {
            "anchor": fc["anchor"],
            "queries": fc["queries"],
            "V_prior": enc["V_prior"],
            "tokens": enc["tokens"],
            "record_valid": enc["record_valid"],
            "summary": fc["summary"],
            "m2_out": fc["m2_out"],
            "intra_out": enc["intra_out"],
            "shared20": enc["shared20"],
        }

    def parameter_breakdown(self) -> Dict[str, Any]:
        """Return exact trainable parameter counts grouped by functional submodule."""
        groups: Dict[str, int] = {}
        if self.is_physical:
            groups["observer"] = sum(p.numel() for p in self.intra_encoder.observer.parameters() if p.requires_grad)
            groups["point_encoder"] = sum(
                p.numel() for p in self.intra_encoder.point_encoder.parameters() if p.requires_grad
            )
        else:
            groups["intra_ctx"] = sum(
                p.numel()
                for n, p in self.intra_encoder.named_parameters()
                if p.requires_grad and n.startswith("ctx_fc.")
            )
            groups["intra_ssm"] = sum(
                p.numel()
                for n, p in self.intra_encoder.named_parameters()
                if p.requires_grad and not n.startswith(("ctx_fc.", "v_head."))
            )
            groups["intra_v_head"] = sum(
                p.numel()
                for n, p in self.intra_encoder.named_parameters()
                if p.requires_grad and n.startswith("v_head.")
            )
        groups["record_proj"] = sum(p.numel() for p in self.record_proj.parameters() if p.requires_grad)
        groups["module2_layer0"] = sum(p.numel() for p in self.module2.layer0.parameters() if p.requires_grad)
        groups["module2_layer1"] = sum(p.numel() for p in self.module2.layer1.parameters() if p.requires_grad)
        groups["head_anchor"] = sum(p.numel() for p in self.head.anchor_mlp.parameters() if p.requires_grad)
        groups["head_query"] = sum(p.numel() for p in self.head.query_mlp.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if sum(groups.values()) != total:
            raise RuntimeError("Parameter group sum mismatch")
        return {
            "arm": self.arm,
            "total": int(total),
            "module1_total": int(total - groups["module2_layer0"] - groups["module2_layer1"] - groups["head_anchor"] - groups["head_query"]),
            "module2_total": int(groups["module2_layer0"] + groups["module2_layer1"]),
            "head_total": int(groups["head_anchor"] + groups["head_query"]),
            "by_module": groups,
        }


def build_four_arms(calibration: Mapping[str, Any], *, seed: int = 2024) -> Dict[str, EODDSSMModel]:
    return {arm: EODDSSMModel(arm, calibration, seed=seed) for arm in ARMS}
