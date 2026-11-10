"""Finite CPU and optional CUDA operator checks, without optimizer updates."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .backend import backend_namespace
from .models import build, sambamixer_classes, smamba_classes


def manual_scan(mixer, values, backward=False):
    xz = mixer.in_proj(values).transpose(1, 2)
    if backward:
        xz = xz.flip(-1)
    x, z = xz.chunk(2, dim=1)
    suffix = "_backward" if backward else ""
    conv = getattr(mixer, "conv1d" + suffix)
    x = F.silu(F.conv1d(x, conv.weight, conv.bias,
                       padding=conv.kernel_size[0] - 1, groups=x.shape[1])[..., :x.shape[-1]])
    projected = getattr(mixer, "x_proj" + suffix)(x.transpose(1, 2))
    dt, B, C = projected.split((mixer.dt_rank, mixer.d_state, mixer.d_state), dim=-1)
    dt_layer = getattr(mixer, "dt_proj" + suffix)
    dt = F.softplus(F.linear(dt, dt_layer.weight, dt_layer.bias))
    log_A = mixer.A_backward_log if backward else mixer.A_log
    A = -log_A.float().exp()
    D = getattr(mixer, "D" + suffix)
    state = torch.zeros(len(values), mixer.d_inner, mixer.d_state, dtype=values.dtype)
    output = []
    for index in range(values.shape[1]):
        delta = dt[:, index]
        state = (torch.exp(delta[..., None] * A) * state
                 + delta[..., None] * x[:, :, index, None] * B[:, index, None])
        observed = (state * C[:, index, None]).sum(-1) + D * x[:, :, index]
        output.append(observed * F.silu(z[:, :, index]))
    output = torch.stack(output, dim=1)
    return output.flip(1) if backward else output


def operator_checks():
    rows = []
    for package in ("mamba-v1.2.0", "samba-mixer"):
        torch.manual_seed(71)
        mixer = backend_namespace(package, "official_ref")["Mamba"](
            d_model=8, d_state=3, d_conv=4, expand=2).eval()
        values = torch.randn(2, 7, 8)
        actual = mixer(values)
        expected = mixer.out_proj(manual_scan(mixer, values))
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        rows.append({"operator": package + "/Mamba", "maximum_absolute_difference":
                     float((actual - expected).abs().max()), "status": "PASS"})
    torch.manual_seed(73)
    classes = sambamixer_classes("official_ref")
    mixer = classes["BiSamba"](8, 3, 4, 2).eval()
    values = torch.randn(2, 7, 8)
    actual = mixer(values)
    expected = mixer.out_proj(manual_scan(mixer, values) + manual_scan(mixer, values, backward=True))
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    rows.append({"operator": "official_BiSamba_shared_in_out_independent_scans",
                 "maximum_absolute_difference": float((actual - expected).abs().max()), "status": "PASS"})
    smamba = smamba_classes("official_ref")
    layer = smamba["EncoderLayer"](
        smamba["Mamba"](8, d_state=3, d_conv=2, expand=1),
        smamba["Mamba"](8, d_state=3, d_conv=2, expand=1),
        8, d_ff=16, dropout=0.1, activation="gelu").eval()
    values = torch.randn(2, 7, 8, requires_grad=True)
    actual, _ = layer(values)
    residual = layer.norm1(values + layer.attention(values)
                          + layer.attention_r(values.flip(1)).flip(1))
    hidden = layer.conv2(layer.activation(layer.conv1(residual.transpose(1, 2)))).transpose(1, 2)
    expected = layer.norm2(residual + hidden)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    named = list(layer.named_parameters())
    gradients = torch.autograd.grad(actual.square().mean(), [value for _, value in named], allow_unused=True)
    unused = [name for (name, _), gradient in zip(named, gradients) if gradient is None]
    if not unused or any(not name.startswith(("man.", "man2.", "a.")) for name in unused):
        raise ValueError("UNEXPECTED_S_MAMBA_OFFICIAL_UNUSED_PARAMETER_PATH")
    rows.append({"operator": "official_SMamba_bidirectional_sum_postnorm_conv_FFN",
                 "status": "PASS", "official_registered_unused_parameter_names": unused})
    backbone = classes["SambaMixerBackbone"](
        d_model=8, num_tokens=5, n_layer=2, d_state=3,
        d_conv=4, expand=2, rms_norm=False, drop_path=0.0).eval()
    observed = []
    hooks = []
    for layer_index, block in enumerate(backbone.layers):
        for axis, submodule in (("token", block.token_mixer), ("channel", block.channel_mixer)):
            hooks.append(submodule.mixer.register_forward_pre_hook(
                lambda module, inputs, axis=axis, layer_index=layer_index:
                observed.append({"layer": layer_index, "axis": axis, "shape": list(inputs[0].shape)})))
    output = backbone(torch.randn(2, 5, 8))
    for hook in hooks:
        hook.remove()
    if output.shape != (2, 5, 8):
        raise ValueError("OFFICIAL_SAMBAMIXER_BACKBONE_GEOMETRY")
    for row in observed:
        if row["shape"] != ([2, 5, 8] if row["axis"] == "token" else [2, 8, 5]):
            raise ValueError("OFFICIAL_SAMBAMIXER_AXIS_NOT_PRESERVED")
    rows.append({"operator": "official_SambaMixer_dual_axis_and_cross_layer_aggregation",
                 "status": "PASS", "observed_shapes": observed,
                 "aggregation_parameter_shapes": {name: list(value.shape)
                    for name, value in backbone.named_parameters()
                    if name.endswith((".alphas", ".betas"))}})
    return rows


def full_prefix_check(arm):
    torch.manual_seed(79)
    network = build(arm, "official_ref").eval()
    parameters = sum(value.numel() for value in network.parameters())
    expected_count = {"S-Mamba-VIQ": 7811009, "SambaMixer-VIQ": 4632985}[arm]
    if parameters != expected_count:
        raise ValueError("FIXED_OFFICIAL_ADAPTER_PARAMETER_COUNT_CHANGED")
    raw = torch.randn(1, 100, 2, 150, 3)
    mask = torch.ones(1, 100, 2, 150, dtype=torch.bool)
    mask[:, :80, 0, :3] = False
    raw[~mask] = torch.nan
    started = time.perf_counter()
    with torch.inference_mode():
        expected = network(raw, mask, cutoff=80)
        changed = raw.clone()
        changed[:, 80:] = torch.nan
        actual = network(changed, mask, cutoff=80)
    comparisons = {}
    for name in ("queries", "anchor"):
        if not bool(torch.isfinite(actual[name]).all()) or not torch.equal(actual[name], expected[name]):
            raise ValueError("FULL_PREFIX_OR_INVALID_POINT_NAN_ISOLATION_FAILED_" + arm)
        comparisons[name] = {"shape": list(actual[name].shape), "exact_equal": True,
                             "all_finite": True}
    return {"model": arm, "parameters": parameters, "backend": "official_ref",
            "prefix_after80_and_invalid_nan_isolation": comparisons,
            "cpu_seconds_two_forwards": time.perf_counter() - started,
            "optimizer_updates": 0}


def cuda_equivalence():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_EQUIVALENCE_REQUIRES_CUDA_DEVICE")
    rows = []
    constructors = [
        ("S-Mamba_Mamba1.2", lambda backend:
         backend_namespace("mamba-v1.2.0", backend)["Mamba"](8, d_state=3, d_conv=2, expand=1)),
        ("SambaMixer_Mamba1", lambda backend:
         backend_namespace("samba-mixer", backend)["Mamba"](8, d_state=3, d_conv=4, expand=2)),
        ("SambaMixer_BiSamba", lambda backend:
         sambamixer_classes(backend)["BiSamba"](8, 3, 4, 2)),
    ]
    for label, constructor in constructors:
        torch.manual_seed(83)
        reference = constructor("official_ref").eval()
        candidate = constructor("official_cuda").cuda().eval()
        candidate.load_state_dict(reference.state_dict(), strict=True)
        values = torch.randn(2, 17, 8)
        cpu_input = values.clone().requires_grad_()
        gpu_input = values.cuda().requires_grad_()
        expected = reference(cpu_input)
        actual = candidate(gpu_input)
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-4, atol=2e-5)
        cpu_parameters = list(reference.parameters())
        gpu_parameters = list(candidate.parameters())
        cpu_gradients = torch.autograd.grad(expected.square().sum(), [cpu_input] + cpu_parameters)
        gpu_gradients = torch.autograd.grad(actual.square().sum(), [gpu_input] + gpu_parameters)
        maximum_gradient_error = 0.0
        for cpu_gradient, gpu_gradient in zip(cpu_gradients, gpu_gradients):
            torch.testing.assert_close(gpu_gradient.cpu(), cpu_gradient, rtol=2e-4, atol=2e-5)
            maximum_gradient_error = max(maximum_gradient_error,
                                         float((gpu_gradient.cpu() - cpu_gradient).abs().max()))
        rows.append({"operator": label, "status": "PASS", "rtol": 2e-4, "atol": 2e-5,
                     "maximum_forward_absolute_difference": float((actual.cpu() - expected).abs().max()),
                     "maximum_gradient_absolute_difference": maximum_gradient_error})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--full-prefix-check", action="store_true")
    parser.add_argument("--cuda-equivalence", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    result = {"status": "RUNNING", "optimizer_updates": 0, "future_labels_read": False,
              "torch": str(torch.__version__), "operator_checks": []}
    try:
        result["operator_checks"] = operator_checks()
        if args.full_prefix_check:
            result["full_prefix_checks"] = [full_prefix_check(arm) for arm in
                                             ("S-Mamba-VIQ", "SambaMixer-VIQ")]
        if args.cuda_equivalence:
            result["cuda_equivalence"] = cuda_equivalence()
        result["status"] = "PASS"
    except Exception as error:
        result.update(status="FAILED_RETAINED", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        result["source_manifest_sha256"] = hashlib.sha256(
            (Path(__file__).resolve().parent / "vendor/SOURCE_MANIFEST.json").read_bytes()).hexdigest()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("OFFICIAL_CORE_ACCEPTANCE", result["status"], flush=True)


if __name__ == "__main__":
    main()
