"""Synthetic equation, layout and full-interface acceptance without training."""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
from pathlib import Path
import sys
from types import MethodType

import torch

from reference_fp64 import (install_fp64_reference, mixer_forward_fp64,
                            predict_native_fp64, scan_fp64)


def compare(actual, expected, name, *, atol=1e-10, rtol=1e-10):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    difference = (actual.double() - expected.double()).abs()
    return {"check": name, "maximum_absolute_difference": float(difference.max()), "atol": atol, "rtol": rtol}


def scalar_scan(u, delta, A, B, C, D, z, bias):
    batch, channels, length = u.shape
    values = torch.zeros_like(u)
    for b in range(batch):
        for d in range(channels):
            state = [0.0] * A.shape[1]
            for t in range(length):
                dt = float(delta[b, d, t] + bias[d])
                dt = math.log1p(math.exp(dt)) if dt <= 20 else dt
                for n in range(A.shape[1]):
                    state[n] = math.exp(dt * float(A[d, n])) * state[n] + dt * float(B[b, n, t]) * float(u[b, d, t])
                value = sum(state[n] * float(C[b, n, t]) for n in range(A.shape[1])) + float(D[d] * u[b, d, t])
                gate = float(z[b, d, t])
                values[b, d, t] = value * gate / (1 + math.exp(-gate))
    return values


@torch.inference_mode()
def run(project, official_module, full_model, device="cpu"):
    sys.path.insert(0, str(project.resolve()))
    official = importlib.import_module(official_module)
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(20261112)
    def random(*shape):
        return (torch.randn(shape, generator=generator, dtype=torch.float64) * .2).to(device)
    u, delta, A = random(2, 3, 7), random(2, 3, 7), -random(3, 2).abs()
    B, C, D, z, bias = random(2, 2, 7), random(2, 2, 7), random(3), random(2, 3, 7), random(3)
    checks = [compare(scan_fp64(u, delta, A, B, C, D, z, bias),
                      scalar_scan(u, delta, A, B, C, D, z, bias), "FP64_scan_against_independent_scalar_equation")]
    classes = importlib.import_module(official.__name__ + ".models").sambamixer_classes("official_ref")
    for class_name in ("Mamba", "BiSamba"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261112)
            original = classes[class_name](d_model=8, d_state=4, d_conv=4, expand=2).eval().to(device)
        reference = copy.deepcopy(original).double().eval().requires_grad_(False)
        reference.forward = MethodType(mixer_forward_fp64, reference)
        for length in (1, 7, 17):
            values = random(2, length, 8)
            expected = original(values.float())
            actual = reference(values)
            checks.append(compare(actual.float(), expected, class_name + "_upstream_FP32_finite_case_L" + str(length),
                                  atol=2e-4, rtol=2e-3))
            separate = torch.cat([reference(row[None]) for row in values])
            checks.append(compare(actual, separate, class_name + "_batch_partition_L" + str(length)))
        if class_name == "Mamba":
            values = random(1, 7, 8)
            changed = values.clone()
            changed[:, 4:] += 100
            checks.append(compare(reference(values)[:, :4], reference(changed)[:, :4], "unidirectional_causality_including_depthwise_convolution"))
    invalid = u.clone()
    invalid[0, 0, 0] = float("nan")
    try:
        scan_fp64(invalid, delta, A, B, C, D, z, bias)
    except FloatingPointError:
        checks.append({"check": "nonfinite_input_fails_without_replacement", "status": "PASS"})
    else:
        raise AssertionError("NONFINITE_INPUT_WAS_ACCEPTED")
    identity = None
    if full_model:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261112)
            model = official.build("SambaMixer-VIQ", backend="official_ref").eval()
        model.to(device)
        identity = install_fp64_reference(model)
        raw = random(1, 100, 2, 150, 3).float()
        mask = torch.ones(raw.shape[:-1], dtype=torch.bool, device=raw.device)
        output = predict_native_fp64(model, raw, mask)
        assert output["queries"].shape == (1, 128) and output["anchor"].shape == (1,)
        assert all(value.dtype == torch.float32 for value in output.values())
        query = model.query_records[[127, 0, 63]]
        selected = predict_native_fp64(model, raw, mask, query_records=query)
        checks.append(compare(selected["queries"], output["queries"][:, [127, 0, 63]], "query_permutation_and_public_FP32_boundary", atol=0, rtol=0))
        prefix = predict_native_fp64(model, raw, mask, cutoff=40)
        changed = raw.clone()
        changed[:, 40:] = float("nan")
        isolated = predict_native_fp64(model, changed, mask, cutoff=40)
        checks.append(compare(prefix["queries"], isolated["queries"], "cutoff_future_NaN_isolation", atol=0, rtol=0))
        masked = raw.clone()
        mask[:, 0, 0, :20] = False
        masked[:, 0, 0, :20] = float("nan")
        cleaned = raw.clone()
        cleaned[:, 0, 0, :20] = 0
        masked_output = predict_native_fp64(model, masked, mask)
        clean_output = predict_native_fp64(model, cleaned, mask)
        checks.append(compare(masked_output["queries"], clean_output["queries"], "masked_NaN_isolation", atol=0, rtol=0))
        assert identity["parameter_values_preserved_exactly"] is True and identity["new_parameter_count"] == 0
    return {"status": "PASS_SYNTHETIC_ONLY", "torch": str(torch.__version__), "device": device, "checks": checks,
            "full_registered_architecture_checked": full_model, "identity": identity,
            "training_jobs": 0, "optimizer_updates": 0, "real_source_inputs_opened": 0,
            "target_inputs_opened": 0, "target_labels_opened": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--official-module", default="official_models")
    parser.add_argument("--full-model", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.project, args.official_module, args.full_model, args.device)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
