"""B0--B4 strict VIQ-only hierarchical Mamba/Path-Operator controls.

The conventional mixers reuse the repository's restricted official-equation
Mamba2 reference, with explicit masked identity recurrence. Neither that dense
O(L^2) SSD nor the small augmented exponential is an official fused kernel.
No SOH, nominal capacity, dataset identity or future metadata is accepted.
"""
from __future__ import annotations

import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F

from src.models.battery_mamba_prefix_future.model import (
    DenseMamba2, GatedRMSNorm, dense_ssd, isolated_cpu_seed, sinusoid,
)

ARMS = ("B0", "B1", "B2", "B3", "B4")
WIDTH = 64
HEADS = 4
HEAD_DIM = 16
STATE = 4
GENERATOR_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
SIGNAL_PAIRS = ((0, 1), (0, 2), (1, 2))


def _seed(seed, name):
    return int.from_bytes(hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8], "big") % (2**31)


def parameter_hash(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def unit_bounded(value):
    value = value.tanh()
    return value / torch.sqrt(1. + value.square().sum(-1, keepdim=True))


def antisymmetric_generators(parameters):
    """Only the six independent entries per 4x4 generator are trainable."""
    result = parameters.new_zeros(*parameters.shape[:-1], STATE, STATE)
    for k, (r, s) in enumerate(GENERATOR_PAIRS):
        result[..., r, s] = parameters[..., k]
        result[..., s, r] = -parameters[..., k]
    return result


def path_omega(delta, area, generators, include_area=True):
    """Column-vector convention: area_rs multiplies [G_s,G_r]."""
    omega = torch.einsum("...r,hrij->...hij", delta, generators)
    if include_area:
        commutators = torch.stack([
            generators[:, s] @ generators[:, r] - generators[:, r] @ generators[:, s]
            for r, s in SIGNAL_PAIRS
        ], dim=1)
        omega = omega + torch.einsum("...r,hrij->...hij", area, commutators)
    return omega


def coupled_affine_operator(q, omega, b):
    """Exact 5x5 augmented exp; no inverse, FP32 outside FP64 tests.

    q: [...,H], omega: [...,H,4,4], b: [...,H,4].
    The returned T,w satisfy S_new = S_old T^T + x w^T.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        q, omega, b = q.to(dtype), omega.to(dtype), b.to(dtype)
        eye = torch.eye(STATE, dtype=dtype, device=q.device)
        matrix = omega - q[..., None, None] * eye
        augmented = matrix.new_zeros(*matrix.shape[:-2], STATE + 1, STATE + 1)
        augmented[..., :STATE, :STATE] = matrix
        augmented[..., :STATE, STATE] = q[..., None] * b
        exponential = torch.matrix_exp(augmented)
        return exponential[..., :STATE, :STATE], exponential[..., :STATE, STATE]


class MaskedMamba2(DenseMamba2):
    """Same restricted one-group SSD equations with identity invalid updates."""
    def forward(self, u, valid):
        if valid.shape != u.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("BOOLEAN_MAMBA_TOKEN_MASK_REQUIRED")
        u = torch.where(valid[..., None], u, 0.)
        z, xbc, dt = torch.split(self.in_proj(u),
                                 [self.d_inner, self.d_inner + 2*self.d_state, self.nheads], -1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[:, :, :u.shape[1]].transpose(1, 2))
        xbc = torch.where(valid[..., None], xbc, 0.)
        x, b, c = torch.split(xbc, [self.d_inner, self.d_state, self.d_state], -1)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = torch.where(valid[..., None], F.softplus(dt.to(dtype) + self.dt_bias.to(dtype)), 0.)
        y = dense_ssd(x.reshape(*x.shape[:2], self.nheads, self.headdim), delta,
                      -self.A_log.to(dtype).exp(), b, c, self.D)
        y = y.reshape(*x.shape[:2], self.d_inner).to(x.dtype)
        result = self.out_proj(self.norm(y, z))
        return torch.where(valid[..., None], result, 0.)


class StandardBlock(nn.Module):
    def __init__(self, local=False):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        # Local H4/P16/N4 matches the EPO state geometry. Across-cycle SSD
        # keeps the previously defined standard d64/expand2/state16 graph.
        self.mixer = MaskedMamba2(d_model=WIDTH, d_state=STATE if local else 16,
                                  expand=1 if local else 2, headdim=HEAD_DIM)
        self.dropout = nn.Dropout(.1)

    def forward(self, value, valid, descriptors=None):
        value = torch.where(valid[..., None], value, 0.)
        result = value + self.dropout(self.mixer(self.norm(value), valid))
        return torch.where(valid[..., None], result, 0.)


class EPOBlock(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ("B2", "B3", "B4"):
            raise ValueError("EPO_ARM_REQUIRED")
        self.arm = arm
        self.norm = nn.LayerNorm(WIDTH)
        # shared B/C across heads, matching the one-group local SSD geometry
        self.in_proj = nn.Linear(WIDTH, WIDTH + 2*STATE + WIDTH + HEADS, bias=False)
        self.lambda_bias = nn.Parameter(torch.full((HEADS,), -2.))
        # Draw in every arm so later common weights receive the same random
        # stream. B2 does not register or retain a dead compensation parameter.
        generator_entries = torch.empty(HEADS, 3, 6).normal_(std=.02)
        if arm != "B2":
            self.generator_entries = nn.Parameter(generator_entries)
        self.D = nn.Parameter(torch.ones(HEADS))
        self.gated_norm = GatedRMSNorm(WIDTH)
        self.out_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.dropout = nn.Dropout(.1)

    def operators(self, value, valid, descriptors):
        if descriptors.shape != (*value.shape[:2], 16):
            raise ValueError("SIXTEEN_PATH_DESCRIPTORS_REQUIRED")
        projected = self.in_proj(self.norm(torch.where(valid[..., None], value, 0.)))
        x, b, c, gate, raw_lambda = torch.split(projected, [WIDTH, STATE, STATE, WIDTH, HEADS], -1)
        x = unit_bounded(x.reshape(*value.shape[:2], HEADS, HEAD_DIM))
        b, c = unit_bounded(b), unit_bounded(c)
        dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
        # Sanitize before products/projections: multiplying an invalid NaN by
        # a later zero mask can still poison parameter gradients.
        descriptor = torch.where(valid[..., None], descriptors, 0.).to(dtype)
        mu = descriptor[..., 15]
        if bool((mu[valid] < 0).any()) or not bool(torch.isfinite(descriptor[valid]).all()):
            raise ValueError("FINITE_NONNEGATIVE_SUPPORTED_PATH_REQUIRED")
        q = (F.softplus(raw_lambda.to(dtype) + self.lambda_bias.to(dtype)) + 1e-4) * mu[..., None]
        q = torch.where(valid[..., None], q, 0.)
        if self.arm == "B2":
            omega = value.new_zeros(*value.shape[:2], HEADS, STATE, STATE).to(dtype)
        else:
            generators = antisymmetric_generators(self.generator_entries.to(dtype))
            omega = path_omega(descriptor[..., 9:12], descriptor[..., 12:15], generators, self.arm == "B3")
            omega = torch.where(valid[..., None, None, None], omega, 0.)
        transition, write = coupled_affine_operator(q, omega, b.to(dtype)[..., None, :].expand(-1, -1, HEADS, -1))
        return transition, write, x.to(dtype), c.to(dtype), gate, q

    def forward(self, value, valid, descriptors, return_states=False):
        transition, write, x, c, gate, q = self.operators(value, valid, descriptors)
        state = x.new_zeros(len(value), HEADS, HEAD_DIM, STATE)
        outputs, states = [], []
        for j in range(value.shape[1]):
            state = state @ transition[:, j].transpose(-1, -2) + x[:, j, :, :, None] * write[:, j, :, None, :]
            y = (state * c[:, j, None, None, :]).sum(-1) + x[:, j] * self.D[None, :, None]
            outputs.append(y.flatten(1))
            if return_states:
                states.append(state)
        output = torch.stack(outputs, 1).to(value.dtype)
        output = self.out_proj(self.gated_norm(output, gate))
        result = torch.where(valid[..., None], value + self.dropout(output), 0.)
        if return_states:
            return result, torch.stack(states, 1), q
        return result


class Frontend(nn.Module):
    def __init__(self, raw_patch=False):
        super().__init__()
        self.raw_patch = bool(raw_patch)
        self.embedding = nn.Sequential(nn.Linear(40 if raw_patch else 16, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH))
        self.phase_embedding = nn.Parameter(torch.empty(2, WIDTH).normal_(std=.02))
        # Only the raw-index B0 uses storage-patch positions. A path position
        # must not depend on the number of original stored samples or padding.
        if raw_patch:
            self.register_buffer("patch_position", sinusoid(15, WIDTH))

    def forward(self, raw, point_mask, features, path_mask):
        batch = len(raw)
        if self.raw_patch:
            clean = torch.where(point_mask[..., None], raw, 0.)
            signals = clean.reshape(batch, 100, 2, 15, 10, 3).transpose(-1, -2).flatten(-2)
            masks = point_mask.reshape(batch, 100, 2, 15, 10)
            valid = masks.any(-1)
            tokens = self.embedding(torch.cat((signals, masks.to(signals.dtype)), -1))
            tokens = tokens + self.patch_position[None, None, None]
        else:
            if features is None or path_mask is None:
                raise ValueError("PRECOMPUTED_SUPPORTED_PATH_REQUIRED")
            if features.shape[:3] != (batch, 100, 2) or features.shape[-1] != 16 or path_mask.shape != features.shape[:-1]:
                raise ValueError("PATH_B_100_2_T_16_REQUIRED")
            if path_mask.dtype != torch.bool or not bool(torch.isfinite(features[path_mask]).all()):
                raise ValueError("FINITE_SUPPORTED_PATH_AND_BOOLEAN_MASK_REQUIRED")
            if not bool((path_mask.any(-1) == point_mask.any(-1)).all()):
                raise ValueError("PATH_AND_RAW_OBSERVED_PHASE_SUPPORT_MUST_MATCH")
            valid = path_mask
            tokens = self.embedding(torch.where(valid[..., None], features, 0.))
        tokens = tokens + self.phase_embedding[None, None, :, None]
        return torch.where(valid[..., None], tokens, 0.), valid


class LearnedInterceptFlow(nn.Module):
    """The old fixed-per-battery pooled affine Flow plus learned SOH100."""
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 2*WIDTH))
        with torch.no_grad():
            self.context[-1].bias[:WIDTH].fill_(-2.)
            self.context[-1].bias[WIDTH:].zero_()
        self.readout = nn.Sequential(nn.Linear(3*WIDTH + 2, 128), nn.GELU(), nn.Linear(128, 1, bias=False))
        nn.init.zeros_(self.readout[-1].weight)
        self.intercept = nn.Sequential(nn.Linear(WIDTH, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, z0, query_cycles):
        raw_rate, drift = self.context(z0).chunk(2, -1)
        dtype = torch.float64 if z0.dtype == torch.float64 else torch.float32
        rate = -(F.softplus(raw_rate.to(dtype)) + 1e-4)
        drift = drift.to(dtype)
        query = torch.as_tensor(query_cycles, device=z0.device, dtype=dtype)
        if query.ndim != 1 or not bool(torch.isfinite(query).all()) or not bool((query >= 100).all()):
            raise ValueError("FIXED_KNOWN_QUERY_AT_OR_AFTER_100_REQUIRED")
        tau = (query - 100.) / 1000.
        time = torch.stack((tau, torch.log1p(tau)), -1).to(z0.dtype)
        r = rate[:, None]
        t = tau[None, :, None]
        state = (torch.exp(t*r) * z0.to(dtype)[:, None] + torch.expm1(t*r) / r * drift[:, None]).to(z0.dtype)
        common = torch.cat((rate, drift), -1).to(z0.dtype)
        features = torch.cat((state, common[:, None].expand(-1, len(query), -1), time[None].expand(len(z0), -1, -1)), -1)
        at_zero = torch.cat((z0, common, z0.new_zeros(len(z0), 2)), -1)
        correction = self.readout(features).squeeze(-1).to(dtype) - self.readout(at_zero).squeeze(-1).to(dtype)[:, None]
        correction = torch.where((query == 100.)[None], 0., correction)
        anchor = self.intercept(z0).squeeze(-1).to(dtype)
        return anchor[:, None] + correction, anchor, {"z0": z0, "rate": rate, "drift": drift}


class SignalOnlyMamba(nn.Module):
    def __init__(self, arm, seed=42):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("REGISTERED_B0_TO_B4_ARM_REQUIRED")
        self.arm = arm
        with isolated_cpu_seed(_seed(seed, "raw_frontend" if arm == "B0" else "path_frontend")):
            self.frontend = Frontend(raw_patch=arm == "B0")
        with isolated_cpu_seed(_seed(seed, "standard_local" if arm in ("B0", "B1") else "epo_local")):
            self.local = StandardBlock(local=True) if arm in ("B0", "B1") else EPOBlock(arm)
        with isolated_cpu_seed(_seed(seed, "common_phase_fusion")):
            self.cycle_projection = nn.Linear(132, WIDTH)
        with isolated_cpu_seed(_seed(seed, "common_history")):
            self.history = nn.ModuleList([StandardBlock() for _ in range(2)])
            self.history_norm = nn.LayerNorm(WIDTH)
            self.pool_projection = nn.Linear(128, WIDTH)
        with isolated_cpu_seed(_seed(seed, "common_flow_head")):
            self.query_head = LearnedInterceptFlow()
        self.register_buffer("cycle_position", sinusoid(100, WIDTH))
        self.register_buffer("query_cycles", torch.linspace(101., 5000., 128, dtype=torch.float64).round().to(torch.int64))

    @staticmethod
    def _phase_pool(tokens, valid, features, point_mask, raw_control):
        if raw_control:
            # B0 has storage-patch pooling, as in the existing hierarchical
            # control. Its phase path length is still a deterministic VIQ
            # statistic shared with all controls (supplied in path features).
            weights = valid.to(tokens.dtype)
        else:
            lengths = torch.where(valid, features[..., 15], 0.).to(tokens.dtype)
            # Whole-phase zero length: static absolute tokens remain visible.
            weights = torch.where(lengths.sum(-1, keepdim=True) > 0, lengths, valid.to(tokens.dtype))
        denominator = weights.sum(-1, keepdim=True)
        denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
        pooled = (tokens * weights[..., None]).sum(-2) / denominator
        phase_valid = point_mask.any(-1)
        return pooled, phase_valid

    def encode_prefix(self, raw, point_mask, path_features=None, path_mask=None):
        if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
            raise ValueError("NORMALIZED_RAW_B_100_2_150_3_REQUIRED")
        if point_mask.shape != raw.shape[:-1] or point_mask.dtype != torch.bool:
            raise ValueError("BOOLEAN_OBSERVED_POINT_MASK_REQUIRED")
        if not bool(torch.isfinite(raw[point_mask]).all()):
            raise ValueError("FINITE_OBSERVED_VIQ_REQUIRED")
        tokens, valid = self.frontend(raw, point_mask, path_features, path_mask)
        shape = tokens.shape
        flat, flat_valid = tokens.reshape(-1, shape[-2], WIDTH), valid.reshape(-1, shape[-2])
        descriptions = None if self.arm == "B0" else path_features.reshape(-1, shape[-2], 16)
        flat = self.local(flat, flat_valid, descriptions)
        tokens = flat.reshape(shape)
        pooled, phase_valid = self._phase_pool(tokens, valid, path_features, point_mask, self.arm == "B0")
        # The two supported total lengths are computed from the same normalized
        # input in every arm; B0 does not need a path-token cache to obtain them.
        clean_raw = torch.where(point_mask[..., None], raw, 0.)
        supported_edge = point_mask[..., 1:] & point_mask[..., :-1]
        total_length = torch.where(supported_edge,
                                   (clean_raw[..., 1:, :] - clean_raw[..., :-1, :]).abs().sum(-1),
                                   0.).sum(-1)
        fused = torch.cat((pooled.flatten(2), phase_valid.to(tokens.dtype), total_length.to(tokens.dtype)), -1)
        cycle_valid = phase_valid.any(-1)
        value = self.cycle_projection(fused) + self.cycle_position[None]
        value = torch.where(cycle_valid[..., None], value, 0.)
        for block in self.history:
            value = block(value, cycle_valid)
        value = torch.where(cycle_valid[..., None], self.history_norm(value), 0.)
        weights = cycle_valid.to(value.dtype)[..., None]
        mean = (value * weights).sum(1) / weights.sum(1).clamp_min(1.)
        slots = torch.arange(100, device=value.device)[None].expand(len(value), -1)
        last_index = torch.where(cycle_valid, slots, -1).max(-1).values
        last = value[torch.arange(len(value), device=value.device), last_index.clamp_min(0)]
        last = torch.where((last_index >= 0)[:, None], last, 0.)
        z0 = self.pool_projection(torch.cat((mean, last), -1))
        return z0, value, cycle_valid

    def forward(self, raw, point_mask, path_features=None, path_mask=None, query_cycles=None, return_context=False):
        z0, history, cycle_valid = self.encode_prefix(raw, point_mask, path_features, path_mask)
        prediction, anchor, context = self.query_head(z0, self.query_cycles if query_cycles is None else query_cycles)
        output = {"queries": prediction, "anchor": anchor}
        if return_context:
            output["context"] = dict(context, learned_anchor=anchor, history=history, cycle_mask=cycle_valid)
        return output


def build(arm, seed=42, device="cpu"):
    model = SignalOnlyMamba(arm, seed).to(device)
    meta = {
        "arm": arm, "seed": int(seed), "initial_state_sha256": parameter_hash(model),
        "parameters": sum(p.numel() for p in model.parameters()),
        "frontend_initial_sha256": parameter_hash(model.frontend),
        "local_initial_sha256": parameter_hash(model.local),
        "history_initial_sha256": parameter_hash(model.history),
        "head_initial_sha256": parameter_hash(model.query_head),
        "d_model": 64, "local_heads": 4, "local_head_dim": 16, "local_state_dim": 4,
        "local_state_values": 256, "history_layers": 2, "history_state_dim": 16,
        "history_expand": 2, "raw_patch_points_B0": 10, "path_length_bins": 15,
        "phase_fusion": "plain_Linear_132_to_64", "history_pool": "valid_mean_and_last_plain_Linear_128_to_64",
        "history_final_layer_norm": True, "residual_dropout": .1,
        "intercept_mlp": "64_32_1_GELU", "common_flow_readout": "194_128_1_GELU_final_zero_init_no_bias",
        "learned_intercept": True, "observed_SOH_input": False, "metadata_input": False,
        "query_count": 128, "query_min": 101, "query_max": 5000, "time_scale": 1000.,
        "matrix_exponential": "5x5_augmented_FP32" if arm in ("B2", "B3", "B4") else None,
        "mamba_backend": "pure_PyTorch_dense_causal_SSD_reference_O_L_squared",
        "official_fused_kernel": False, "hardware_speedup_claim": False,
    }
    return model, meta
