"""Repeatable CPU-only synthetic acceptance of the frozen RUL LayerNorm fallback.

No experiment package is imported. No battery data, checkpoint, GPU tensor,
network connection or optimizer step is used. An optional JSON receipt contains
only synthetic-test evidence and source hashes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import torch
from torch import nn
from torch.nn import functional as F


TASK = Path(__file__).resolve().parents[1]
OPERATOR = TASK / "scripts/viq10lodo_baseline_repair/layernorm_numerical_compat.py"
EXPECTED_OPERATOR_SHA = "d23d46884a7341673d7e376c11c90b52257bb33ccc79f88176bedb25f44de896"
TARGET = "base.dec.0.grn.norm"


def require(value, message):
    if not value:
        raise AssertionError(message)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_sha(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class RULMambaVIQ(nn.Module):
    """Synthetic naming scaffold, containing no RUL model or battery data."""

    def __init__(self, layer):
        super().__init__()
        self.arm = "RUL-Mamba-VIQ"
        self.base = nn.Module()
        self.base.dec = nn.ModuleList([nn.Module()])
        self.base.dec[0].grn = nn.Module()
        self.base.dec[0].grn.norm = layer
        self.untouched = nn.LayerNorm(48)


def install_checked(operator, model):
    before = state_sha(model)
    parameters = {name: id(value) for name, value in model.named_parameters()}
    buffers = {name: id(value) for name, value in model.named_buffers()}
    modes = {name: value.training for name, value in model.named_modules()}
    rng = torch.get_rng_state().clone()
    original_other = model.untouched
    receipt = operator.install_rul_layernorm_compat(model)
    require(receipt["module_names"] == [TARGET], "ONLY_DIAGNOSED_MODULE_INSTALLED")
    require(state_sha(model) == before, "INSTALL_STATE_DICT_HASH_CHANGED")
    require(parameters == {name: id(value) for name, value in model.named_parameters()}, "INSTALL_PARAMETER_OBJECT_CHANGED")
    require(buffers == {name: id(value) for name, value in model.named_buffers()}, "INSTALL_BUFFER_OBJECT_CHANGED")
    require(modes == {name: value.training for name, value in model.named_modules()}, "INSTALL_TRAINING_MODE_CHANGED")
    require(torch.equal(rng, torch.get_rng_state()), "INSTALL_RNG_CHANGED")
    require(model.untouched is original_other and type(model.untouched) is nn.LayerNorm, "UNRELATED_LAYER_CHANGED")
    return before


def normal_case(operator, shape, affine, bias, noncontiguous=False, training=True):
    layer = nn.LayerNorm(shape, eps=1e-5, elementwise_affine=affine, bias=bias)
    with torch.no_grad():
        if layer.weight is not None:
            layer.weight.uniform_(-1.3, 1.3)
        if layer.bias is not None:
            layer.bias.uniform_(-.4, .4)
    model = RULMambaVIQ(layer).train(training)
    reference = copy.deepcopy(layer)
    initial_sha = install_checked(operator, model)
    x = torch.randn(2, 48, 3).transpose(1, 2) if noncontiguous else torch.randn((2, 3) + shape)
    x = x.detach().requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    upstream = torch.randn_like(x)
    operation_rng = torch.get_rng_state().clone()
    parameter_ids = {name: id(value) for name, value in model.named_parameters()}
    actual = model.get_submodule(TARGET)(x)
    expected = reference(ref_x)
    require(torch.equal(actual, expected), "NORMAL_FORWARD_NOT_BITWISE_IDENTICAL")
    (actual * upstream).sum().backward()
    (expected * upstream).sum().backward()
    require(torch.equal(x.grad, ref_x.grad), "NORMAL_INPUT_BACKWARD_NOT_BITWISE_IDENTICAL")
    for actual_parameter, expected_parameter in zip(layer.parameters(), reference.parameters()):
        require(torch.equal(actual_parameter.grad, expected_parameter.grad), "NORMAL_AFFINE_BACKWARD_NOT_BITWISE_IDENTICAL")
    require(bool(torch.isfinite(x.grad).all()), "NORMAL_INPUT_GRADIENT_NONFINITE")
    require(layer.fallback_calls == 0, "NORMAL_PATH_TRIGGERED_FALLBACK")
    require(state_sha(model) == initial_sha, "NORMAL_FORWARD_BACKWARD_CHANGED_STATE_DICT")
    require(torch.equal(operation_rng, torch.get_rng_state()), "NORMAL_FORWARD_BACKWARD_CHANGED_RNG")
    require(parameter_ids == {name: id(value) for name, value in model.named_parameters()}, "NORMAL_FORWARD_BACKWARD_REPLACED_PARAMETERS")
    repeated = operator.install_rul_layernorm_compat(model)
    require(repeated["already_installed_modules"] == [TARGET], "INSTALL_NOT_IDEMPOTENT")
    return dict(normalized_shape=list(shape), affine=affine, bias=bias, training=training,
                noncontiguous=noncontiguous, forward_bitwise=True, backward_bitwise=True,
                initialization_state_sha256=initial_sha, parameter_buffer_and_RNG_identity_preserved=True)


def extreme_case(operator):
    model = RULMambaVIQ(nn.LayerNorm(48))
    layer = model.get_submodule(TARGET)
    reference = copy.deepcopy(layer)
    initial_sha = install_checked(operator, model)
    x = torch.linspace(-1e30, 1e30, 48).reshape(1, 1, 48).requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    require(bool(torch.isfinite(x).all()), "EXTREME_SYNTHETIC_INPUT_MUST_BE_FINITE")
    require(not bool(torch.isfinite(reference(x)).all()), "NATIVE_NONFINITE_OUTPUT_FIXTURE_UNAVAILABLE")
    operation_rng = torch.get_rng_state().clone()
    parameter_ids = {name: id(value) for name, value in model.named_parameters()}
    actual = layer(x)
    expected = F.layer_norm(ref_x.double(), reference.normalized_shape, reference.weight.double(),
                            reference.bias.double(), reference.eps).to(ref_x.dtype)
    require(torch.equal(actual, expected) and bool(torch.isfinite(actual).all()), "EXTREME_FORWARD_DIFFERS_FROM_FP64_REFERENCE")
    upstream = torch.linspace(-1, 1, 48).reshape_as(actual)
    (actual * upstream).sum().backward()
    (expected * upstream).sum().backward()
    require(torch.equal(x.grad, ref_x.grad) and bool(torch.isfinite(x.grad).all()), "EXTREME_INPUT_GRADIENT_DIFFERS_OR_NONFINITE")
    for parameter, ref_parameter in zip(layer.parameters(), reference.parameters()):
        require(torch.equal(parameter.grad, ref_parameter.grad) and bool(torch.isfinite(parameter.grad).all()),
                "EXTREME_AFFINE_GRADIENT_DIFFERS_OR_NONFINITE")
    require(layer.fallback_calls == 1, "EXTREME_FALLBACK_COUNT_CHANGED")
    require(state_sha(model) == initial_sha, "EXTREME_FORWARD_BACKWARD_CHANGED_STATE_DICT")
    require(torch.equal(operation_rng, torch.get_rng_state()), "EXTREME_FORWARD_BACKWARD_CHANGED_RNG")
    require(parameter_ids == {name: id(value) for name, value in model.named_parameters()}, "EXTREME_FORWARD_BACKWARD_REPLACED_PARAMETERS")
    operator.install_rul_layernorm_compat(model)
    require(operator.layernorm_compat_stats(model)["fallback_calls"] == 1, "COUNTER_RESET_BY_IDEMPOTENT_INSTALL")
    return dict(input_scale=1e30, input_finite=True, native_output_nonfinite=True, forward_FP64_reference_bitwise=True,
                input_and_affine_backward_FP64_reference_bitwise=True, all_gradients_finite=True,
                fallback_calls=1, state_dict_hash_unchanged=True, parameter_objects_and_RNG_unchanged=True)


def rejection_cases(operator):
    names = []
    for value, label in ((float("nan"), "NaN_input"), (float("inf"), "positive_Inf_input"),
                         (float("-inf"), "negative_Inf_input")):
        layer = operator.RULLayerNorm(48)
        x = torch.randn(2, 48)
        x[0, 0] = value
        try:
            layer(x)
        except FloatingPointError as error:
            require("NONFINITE_INPUT" in str(error), "WRONG_INPUT_REJECTION_REASON")
        else:
            raise AssertionError("NONFINITE_INPUT_ACCEPTED")
        require(layer.fallback_calls == 0, "REJECTED_INPUT_COUNTED_AS_VALID_FALLBACK")
        names.append(label)
    for field in ("weight", "bias"):
        layer = operator.RULLayerNorm(48)
        with torch.no_grad():
            getattr(layer, field)[0] = float("nan")
        try:
            layer(torch.randn(2, 48))
        except FloatingPointError:
            pass
        else:
            raise AssertionError("NONFINITE_AFFINE_ACCEPTED")
        require(layer.fallback_calls == 0, "REJECTED_AFFINE_COUNTED_AS_VALID_FALLBACK")
        names.append("NaN_" + field)
    unrelated = nn.Sequential(nn.LayerNorm(48))
    try:
        operator.install_rul_layernorm_compat(unrelated, ("0",))
    except ValueError:
        pass
    else:
        raise AssertionError("NON_RUL_MODEL_PATCHED")
    require(type(unrelated[0]) is nn.LayerNorm, "NON_RUL_REJECTION_MUTATED_MODEL")
    names.append("non_RUL_model")
    model = RULMambaVIQ(nn.LayerNorm(48))
    model.bad = nn.Identity()
    before = state_sha(model)
    try:
        operator.install_rul_layernorm_compat(model, (TARGET, "bad"))
    except ValueError:
        pass
    else:
        raise AssertionError("NON_EXACT_LAYER_NORM_ACCEPTED")
    require(type(model.get_submodule(TARGET)) is nn.LayerNorm and state_sha(model) == before,
            "INVALID_TARGET_SET_PARTIALLY_MUTATED_MODEL")
    names.append("invalid_explicit_target_set_without_partial_mutation")
    return names


def run():
    require(file_sha(OPERATOR) == EXPECTED_OPERATOR_SHA, "FROZEN_OPERATOR_SHA_CHANGED")
    spec = importlib.util.spec_from_file_location("synthetic_rul_layernorm_compat", OPERATOR)
    operator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(operator)
    caller_rng = torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(673)
        normal = [normal_case(operator, (48,), True, True),
                  normal_case(operator, (48,), False, False),
                  normal_case(operator, (48,), True, False, training=False),
                  normal_case(operator, (4, 12), True, True),
                  normal_case(operator, (48,), True, True, noncontiguous=True)]
        extreme = extreme_case(operator)
        rejected = rejection_cases(operator)
        finite_zero_probe = nn.LayerNorm(48)(torch.linspace(-1e20, 1e20, 48))
        probe = dict(native_output_finite=bool(torch.isfinite(finite_zero_probe).all()),
                     native_output_all_zero=bool((finite_zero_probe == 0).all()))
    require(torch.equal(caller_rng, torch.get_rng_state()), "TEST_SUITE_CHANGED_CALLER_RNG")
    return dict(status="PASS_SYNTHETIC_CPU_LAYERNORM_COMPAT", torch=str(torch.__version__), device="cpu",
                seed=673, operator_relative_path="scripts/viq10lodo_baseline_repair/layernorm_numerical_compat.py",
                operator_sha256=EXPECTED_OPERATOR_SHA, QA_script_sha256=file_sha(Path(__file__)),
                normal_cases=normal, extreme_case=extreme, rejected_cases=rejected,
                caller_RNG_restored=True, native_1e20_probe=probe,
                real_data_files_opened=0, model_checkpoints_opened=0, optimizer_steps=0,
                CUDA_tensors_created=0, network_connections=0,
                limitations=["Only native nonfinite outputs trigger the exception. Native finite zeros remain unchanged.",
                             "Synthetic CPU acceptance does not replace the separate full-model GPU clone311 acceptance."])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = run()
    except Exception as error:
        result = dict(status="FAIL_SYNTHETIC_CPU_LAYERNORM_COMPAT", error_type=type(error).__name__, message=str(error)[:400],
                      real_data_files_opened=0, optimizer_steps=0)
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=args.output.name + ".", suffix=".tmp", dir=args.output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(args.output)
    print(payload, end="", flush=True)
    raise SystemExit(0 if result["status"].startswith("PASS_") else 1)


if __name__ == "__main__":
    main()
