"""Diagnose an existing isolated extension, without compilation or training.

The official static-B kernel factors B out of the scan state and multiplies it
into the readout. Its raw last-state API therefore differs from selective_scan_ref
when B is (D,N), in both the original and current official implementations.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def errors(actual, expected, *, atol=2e-4, rtol=2e-3):
    difference = (actual.detach().double() - expected.detach().double()).abs()
    return {
        "shape": list(actual.shape),
        "maximum_absolute": float(difference.max()),
        "relative_l2": float(torch.linalg.vector_norm(difference) / (torch.linalg.vector_norm(expected.detach().double()) + 1e-12)),
        "atol": atol, "rtol": rtol,
        "within_tolerance": bool(torch.allclose(actual.detach().double(), expected.detach().double(), atol=atol, rtol=rtol)),
    }


def serial_state(u, delta, a, b, bias, include_static_b=True):
    u, delta, a, b, bias = [x.detach().double() for x in (u, delta, a, b, bias)]
    delta = F.softplus(delta + bias[None, :, None])
    width = u.shape[1]
    state = torch.zeros(u.shape[0], width, a.shape[1], device=u.device, dtype=torch.float64)
    for position in range(u.shape[-1]):
        if b.ndim == 2:
            write = b[None] if include_static_b else 1.0
        elif b.ndim == 3:
            write = b[:, None, :, position]
        else:
            write = b[:, :, :, position].repeat_interleave(width // b.shape[1], dim=1)
        step = delta[:, :, position, None]
        state = torch.exp(step * a[None]) * state + step * u[:, :, position, None] * write
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension-dir", type=Path, required=True)
    parser.add_argument("--interface-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = list(args.extension_dir.glob("selective_scan_cuda*.so"))
    if len(candidates) != 1:
        raise RuntimeError("EXACTLY_ONE_BUILT_EXTENSION_REQUIRED")
    extension = load_module("selective_scan_cuda", candidates[0])
    operators = load_module("_pcsa_original_scan_layout_diagnostic", args.interface_file)
    torch.manual_seed(20261110)
    torch.cuda.manual_seed_all(20261110)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases = [(15, "static", "static", False), (15, "static", "variable", True),
             (100, "variable", "static", True), (100, "variable", "variable", True),
             (1200, "grouped", "grouped", True)]
    rows = []
    for length, b_kind, c_kind, gated in cases:
        batch, width, state = 2, 32, 16
        shapes = {"static": (width, state), "variable": (batch, state, length),
                  "grouped": (batch, 2, state, length)}
        u = torch.randn(batch, width, length, device="cuda") * 0.2
        delta = torch.randn_like(u) * 0.2 - 2.0
        a = -0.1 - torch.rand(width, state, device="cuda")
        b = torch.randn(shapes[b_kind], device="cuda") * 0.2
        c = torch.randn(shapes[c_kind], device="cuda") * 0.2
        d = torch.randn(width, device="cuda") * 0.2
        z = torch.randn_like(u) if gated else None
        bias = torch.randn(width, device="cuda") * 0.1
        original = [u, delta, a, b, c, d, z, bias]
        actual_args = [x.detach().clone().requires_grad_(True) if x is not None else None for x in original]
        reference_args = [x.detach().clone().requires_grad_(True) if x is not None else None for x in original]
        prediction, last = operators.selective_scan_fn(*actual_args, delta_softplus=True, return_last_state=True)
        reference, last_reference = operators.selective_scan_ref(*reference_args, delta_softplus=True, return_last_state=True)
        raw_b = b[:, None] if b.ndim == 3 else b
        raw_c = c[:, None] if c.ndim == 3 else c
        with torch.no_grad():
            raw_result = extension.fwd(u, delta, a, raw_b, raw_c, d, z, bias, True)
            x_buffer = raw_result[1]
            odd = x_buffer[:, :, -1, 1::2]
            even = x_buffer[:, :, -1, 0::2]
            canonical = odd * b[None] if b.ndim == 2 else odd
            serial = serial_state(u, delta, a, b, bias)
            serial_factored = serial_state(u, delta, a, b, bias, include_static_b=False)
        probe = torch.randn_like(prediction)
        actual_gradients = torch.autograd.grad((prediction * probe).sum(), [x for x in actual_args if x is not None])
        reference_gradients = torch.autograd.grad((reference * probe).sum(), [x for x in reference_args if x is not None])
        names = [name for name, item in zip(("u", "delta", "A", "B", "C", "D", "z", "delta_bias"), original) if item is not None]
        gradient_rows = {name: errors(actual, reference_gradient, atol=5e-4, rtol=3e-3)
                         for name, actual, reference_gradient in zip(names, actual_gradients, reference_gradients)}
        row = {
            "length": length, "B_kind": b_kind, "C_kind": c_kind, "gated": gated,
            "output": errors(prediction, reference),
            "raw_last_vs_reference": errors(last, last_reference),
            "wrapper_last_vs_buffer_odd": errors(last, odd),
            "buffer_odd_vs_serial_physical": errors(odd, serial),
            "buffer_odd_vs_serial_factored": errors(odd, serial_factored),
            "canonicalized_last_vs_serial": errors(canonical, serial),
            "canonicalized_last_vs_reference": errors(canonical, last_reference),
            "even_buffer_range": [float(even.min()), float(even.max())],
            "x_buffer_shape": list(x_buffer.shape),
            "gradient_comparison": gradient_rows,
            "raw_state_semantics": "STATIC_B_FACTORED_OUT_OF_SCAN" if b.ndim == 2 else "B_INCLUDED_IN_SCAN",
        }
        state_accepted = (
            row["wrapper_last_vs_buffer_odd"]["within_tolerance"]
            and row["canonicalized_last_vs_serial"]["within_tolerance"]
            and row["canonicalized_last_vs_reference"]["within_tolerance"]
        )
        if b.ndim != 2:
            state_accepted = state_accepted and row["raw_last_vs_reference"]["within_tolerance"]
        row["equation_acceptance"] = (
            row["output"]["within_tolerance"] and state_accepted
            and all(x["within_tolerance"] for x in gradient_rows.values())
        )
        rows.append(row)
    receipt = {
        "status": "PASS" if all(x["equation_acceptance"] for x in rows) else "FAILED",
        "optimizer_updates": 0, "backend_modified": False, "rows": rows,
        "extension_sha256": hashlib.sha256(candidates[0].read_bytes()).hexdigest(),
        "interface_sha256": hashlib.sha256(args.interface_file.read_bytes()).hexdigest(),
        "interpretation": "Static-B raw last state is a factorized state in both official CUDA kernel versions; canonical state equals raw_state*B. Input-dependent B paths require no conversion.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    if receipt["status"] != "PASS":
        raise RuntimeError("KERNEL_EQUATION_OR_GRADIENT_DIAGNOSTIC_FAILED")


if __name__ == "__main__":
    main()
