"""One all-FP64 PyTorch inference rule for the fixed SambaMixer checkpoints.

The Mamba-1 and BiSamba equations follow the pinned upstream sources. The
reference replaces dtype-forcing/fused forward paths on fresh model instances.
Every learned tensor value comes from the original selected checkpoint.
"""
from __future__ import annotations

import hashlib
import json
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


RULE_ID = "SAMBA_ALL30_FULL_FP64_PYTORCH_REFERENCE_V1"
MIXER_NAMES = tuple("backbone.layers." + str(index) + "." + kind + ".mixer"
                    for index in range(8) for kind in ("token_mixer", "channel_mixer"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, label):
    require(value.dtype == torch.float64 and not value.is_complex(), "FP64_REAL_TENSOR_REQUIRED_" + label)
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError("SAMBA_FP64_NONFINITE_" + label)
    return value


def scan_fp64(u, delta, A, B, C, D, z, delta_bias):
    """Real, input-dependent one-group selective scan with a zero initial state."""
    for name, value in (("u", u), ("delta", delta), ("A", A), ("B", B),
                        ("C", C), ("D", D), ("z", z), ("delta_bias", delta_bias)):
        finite(value, name)
    batch, channels, length = u.shape
    states = A.shape[1]
    require(delta.shape == z.shape == u.shape and A.shape[0] == channels
            and B.shape == C.shape == (batch, states, length)
            and D.shape == delta_bias.shape == (channels,), "REGISTERED_SELECTIVE_SCAN_GEOMETRY_REQUIRED")
    delta = finite(F.softplus(delta + delta_bias[None, :, None], beta=1.0, threshold=20.0), "positive_delta")
    # A nonpositive exponent can naturally underflow to a zero transition.
    # No transition, rate, activation or prediction clipping is applied.
    transition = finite(torch.exp(torch.einsum("bdl,dn->bdln", delta, A)), "transition")
    drive = finite(torch.einsum("bdl,bnl,bdl->bdln", delta, B, u), "drive")
    state = torch.zeros((batch, channels, states), dtype=torch.float64, device=u.device)
    values = []
    for index in range(length):
        state = transition[:, :, index] * state + drive[:, :, index]
        values.append(torch.einsum("bdn,bn->bd", state, C[:, :, index]))
    finite(state, "final_state")
    output = finite(torch.stack(values, dim=2), "state_readout")
    output = finite(output + u * D[None, :, None], "skip_readout")
    return finite(output * F.silu(z), "gated_readout")


def inner_fp64(xz, conv_weight, conv_bias, x_proj_weight, dt_proj_weight,
               A_log, D, dt_bias):
    """The upstream no-out-projection operator decomposed in FP64."""
    finite(xz, "xz")
    length = xz.shape[-1]
    channels = xz.shape[1] // 2
    rank = dt_proj_weight.shape[1]
    states = A_log.shape[1]
    require(xz.shape[1] == 2 * channels and conv_weight.shape[:2] == (channels, 1)
            and x_proj_weight.shape == (rank + 2 * states, channels), "REGISTERED_INNER_PROJECTION_GEOMETRY_REQUIRED")
    x, z = xz.chunk(2, dim=1)
    x = F.conv1d(x, conv_weight, conv_bias, padding=conv_weight.shape[-1] - 1, groups=channels)[..., :length]
    x = finite(F.silu(x), "causal_convolution_silu")
    projected = finite(F.linear(x.transpose(1, 2).reshape(-1, channels), x_proj_weight), "input_projection")
    delta = dt_proj_weight @ projected[:, :rank].t()
    delta = finite(delta.reshape(channels, -1, length).permute(1, 0, 2), "delta_projection")
    B = projected[:, rank:rank + states].reshape(-1, length, states).transpose(1, 2).contiguous()
    C = projected[:, -states:].reshape(-1, length, states).transpose(1, 2).contiguous()
    A = finite(-torch.exp(A_log), "negative_A")
    return scan_fp64(x, delta, A, B, C, D, z, dt_bias)


def mixer_forward_fp64(self, hidden_states, inference_params=None):
    """Shared input projection, registered directional operators, one output projection."""
    require(not self.training and not torch.is_grad_enabled(), "FP64_REFERENCE_EVAL_NO_GRAD_REQUIRED")
    require(inference_params is None, "REGISTERED_FULL_PREFIX_ONLY_NO_STREAMING_CACHE")
    finite(hidden_states, "mixer_input")
    batch, length, width = hidden_states.shape
    require(width == self.d_model and self.activation in ("silu", "swish"), "REGISTERED_MAMBA_MODULE_REQUIRED")
    flattened = hidden_states.permute(2, 0, 1).reshape(width, batch * length)
    xz = self.in_proj.weight @ flattened
    xz = xz.reshape(2 * self.d_inner, batch, length).permute(1, 0, 2)
    if self.in_proj.bias is not None:
        xz = xz + self.in_proj.bias[None, :, None]
    output = inner_fp64(xz, self.conv1d.weight, self.conv1d.bias, self.x_proj.weight,
                        self.dt_proj.weight, self.A_log, self.D, self.dt_proj.bias)
    if type(self).__name__ == "BiSamba":
        backward = inner_fp64(xz.flip([-1]), self.conv1d_backward.weight, self.conv1d_backward.bias,
                              self.x_proj_backward.weight, self.dt_proj_backward.weight,
                              self.A_backward_log, self.D_backward, self.dt_proj_backward.bias)
        output = finite(output + backward.flip([-1]), "bidirectional_sum")
    output = output.permute(0, 2, 1)
    return finite(F.linear(output, self.out_proj.weight, self.out_proj.bias), "mixer_output")


def state_value_sha256(model, fp32_floating=False):
    """Canonical value digest, optionally round-tripping floating state to FP32."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        if fp32_floating and value.is_floating_point():
            value = value.to(torch.float32)
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def finite_leaf_hook(name):
    def check(module, inputs, output):
        values = output if isinstance(output, (tuple, list)) else (output,)
        for value in values:
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                finite(value, "module_output_" + name)
    return check


def install_fp64_reference(model):
    """Convert one freshly loaded original model without altering checkpoint files."""
    require(type(model).__name__ == "SambaMixerVIQ"
            and getattr(model, "arm", "SambaMixer-VIQ") == "SambaMixer-VIQ", "SAMBA_MIXER_VIQ_IDENTITY_REQUIRED")
    require(not hasattr(model, "_samba_fp64_reference_rule"), "FP64_REFERENCE_ALREADY_INSTALLED")
    require(all(parameter.dtype == torch.float32 for parameter in model.parameters()), "ORIGINAL_FP32_PARAMETER_VALUES_REQUIRED")
    norms = [module for module in model.modules() if isinstance(module, nn.LayerNorm)]
    require(len(norms) == 17 and all(type(module) is nn.LayerNorm for module in norms),
            "ORIGINAL17_LAYER_NORMS_REQUIRED_WITHOUT_PRIOR_GUARD")
    mixers = {name: model.get_submodule(name) for name in MIXER_NAMES}
    require(all(type(module).__name__ == ("Mamba" if ".token_mixer." in name else "BiSamba")
                and module.d_state == 16 and module.d_conv == 4 and module.expand == 2
                for name, module in mixers.items()), "REGISTERED16_MAMBA_BISAMBA_MODULES_REQUIRED")
    for name, value in model.state_dict().items():
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise FloatingPointError("NONFINITE_ORIGINAL_SELECTED_STATE_" + name)
    original_value_sha = state_value_sha256(model)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    original_keys = tuple(model.state_dict())
    rng_cpu = torch.get_rng_state().clone()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    model.double().eval()
    model.requires_grad_(False)
    for module in mixers.values():
        module.forward = MethodType(mixer_forward_fp64, module)
    handles = []
    for name, module in model.named_modules():
        if not tuple(module.children()):
            handles.append(module.register_forward_hook(finite_leaf_hook(name)))
    require(tuple(model.state_dict()) == original_keys
            and state_value_sha256(model, fp32_floating=True) == original_value_sha
            and sum(parameter.numel() for parameter in model.parameters()) == parameters
            and torch.equal(rng_cpu, torch.get_rng_state()), "FP64_INSTALL_PARAMETER_VALUE_KEYS_OR_RNG_CHANGED")
    if rng_cuda is not None:
        require(all(torch.equal(old, new) for old, new in zip(rng_cuda, torch.cuda.get_rng_state_all())),
                "FP64_INSTALL_CUDA_RNG_CHANGED")
    model._samba_fp64_reference_rule = RULE_ID
    model._samba_fp64_finite_hook_handles = handles
    return {"rule_id": RULE_ID, "parameter_count": parameters, "new_parameter_count": 0,
            "trainable_parameters": 0, "mixer_module_names": list(MIXER_NAMES), "layernorm_count": 17,
            "original_FP32_state_value_sha256": original_value_sha,
            "FP64_roundtrip_to_FP32_state_value_sha256": state_value_sha256(model, fp32_floating=True),
            "parameter_values_preserved_exactly": True, "compute_dtype": "FP64",
            "public_native_output_dtype": "FP32", "optimizer_updates": 0, "rng_unchanged": True}


@torch.inference_mode()
def predict_native_fp64(model, raw, point_mask, query_records=None, cutoff=100):
    """Use only the original VIQ deployment interface and one output FP32 boundary."""
    require(getattr(model, "_samba_fp64_reference_rule", None) == RULE_ID
            and not any(module.training for module in model.modules()), "INSTALLED_FP64_MODEL_IN_EVAL_REQUIRED")
    output = model(raw=raw.to(dtype=torch.float64), point_mask=point_mask,
                   query_records=query_records, cutoff=cutoff)
    require(set(output) == {"queries", "anchor"}, "REGISTERED_NATIVE_OUTPUT_INTERFACE_REQUIRED")
    finite(output["queries"], "native_queries")
    finite(output["anchor"], "native_anchor")
    converted = {name: value.to(torch.float32) for name, value in output.items()}
    require(all(bool(torch.isfinite(value).all()) for value in converted.values()), "NONFINITE_PUBLIC_NATIVE_FP32_BOUNDARY")
    return converted
