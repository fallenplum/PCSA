"""Build only an authenticated official Mamba-1 CUDA operator in a private folder.

No pip install, global package change, original-source edit, model training, or
model-core substitution is performed. Run explicitly on the authorized Linux
host. The pinned v1.2.0 Python interface is validated against its own reference.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


SOURCE_COMMIT = "e9594ce1c732d97440f0332fdc43170a2294dbfa"
OLD_INTERFACE_SHA = "fe606b4c7e81b47bb091cf59dc474aece1112a6ca01eb6f22309090e56030bc4"
SOURCE_HASHES = {
    "csrc/selective_scan/reverse_scan.cuh": "b7ee5369cc6a3cc12b6dda6da7d456249442002901d1c0d35f7cb967244ec316",
    "csrc/selective_scan/selective_scan.cpp": "c9cd8b171580a3440a757238aae597a02682d368bfc86e66012197fb35e8176f",
    "csrc/selective_scan/selective_scan.h": "ac873dba2c17acca77957e938724b7850ee98645c9052c7c897d1eb2e71f2e5c",
    "csrc/selective_scan/selective_scan_bwd_bf16_complex.cu": "d3191c1308b455c4576938a656b26a9434bb35e06746077de0dcad262d92a6c9",
    "csrc/selective_scan/selective_scan_bwd_bf16_real.cu": "6c7c3d8fc74d46103f4cc05d273437f451945db5e92f0aba6c25dd7e8a4a59d1",
    "csrc/selective_scan/selective_scan_bwd_fp16_complex.cu": "cf749e40690f9c2131cfe9b23ac42da4446bc747e6fd8f1aed45124d2cd5b74b",
    "csrc/selective_scan/selective_scan_bwd_fp16_real.cu": "ce5a8f9bb9e485be8ca70fec63b084f908598f6a1cdd47d754290f2057ee2f61",
    "csrc/selective_scan/selective_scan_bwd_fp32_complex.cu": "9462ad461cde1bded09a0ef236ae4b070ccb7aadae61e27b78a3dc6e1a5a033d",
    "csrc/selective_scan/selective_scan_bwd_fp32_real.cu": "142e266e024f53f41c65f8f114fbc21b1d873a262a2e9743f9965ba069eda4e9",
    "csrc/selective_scan/selective_scan_bwd_kernel.cuh": "4aa885e6e06e2263fc995173a3088df85e9be49cfe18ef641d3c795eb191cb11",
    "csrc/selective_scan/selective_scan_common.h": "e3efa8931564a7d724e1b35af877923aa7c348b8ac1aa15715a514130c531ed0",
    "csrc/selective_scan/selective_scan_fwd_bf16.cu": "a3b0256715f39866274d9c9ef7e9791d2b22c71a5efd451c384ad8211ad2d7b6",
    "csrc/selective_scan/selective_scan_fwd_fp16.cu": "f5b32ea6a10c755032e469754adbfbb554fab562eede31d33d99f746f5991a8c",
    "csrc/selective_scan/selective_scan_fwd_fp32.cu": "2ae10cb46816a25caa9711fd8b0aa9252763cda46f7f1765c11ca29bf57944b1",
    "csrc/selective_scan/selective_scan_fwd_kernel.cuh": "43086729c79d56975a482f8d3a0211eef6161a93b099da34a43145701bb72b1c",
    "csrc/selective_scan/static_switch.h": "1eb3ebf9f2f231be1bfad83ad15612031e24980336c0019f2d742bce599f704c",
    "csrc/selective_scan/uninitialized_copy.cuh": "00138cc4f97dfc0bfb9a8956d54560a5627c61ec0893eebb54cf1e59c3b3a3f8",
    "LICENSE": "760939b000194d04548ede6a857bbe735d1695d8422ec85955c8e2bd7f4b95c5",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def authenticate(source_root, interface):
    for relative, expected in SOURCE_HASHES.items():
        if sha256(source_root / relative) != expected:
            raise RuntimeError("OFFICIAL_KERNEL_SOURCE_HASH_MISMATCH_" + relative)
    if sha256(interface) != OLD_INTERFACE_SHA:
        raise RuntimeError("ORIGINAL_MAMBA120_INTERFACE_HASH_MISMATCH")


def comparison(torch, observed, expected):
    difference = (observed.detach() - expected.detach()).abs()
    return {
        "maximum_absolute": float(difference.max()),
        "relative_l2": float(torch.linalg.vector_norm(difference) / (torch.linalg.vector_norm(expected.detach()) + 1e-12)),
    }


def validate_operator(torch, operators):
    """Synthetic FP32 numerical acceptance, with no data labels or updates."""
    torch.manual_seed(20261110)
    torch.cuda.manual_seed_all(20261110)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = []
    # All state widths, sequence layouts, and gating paths here are fixed in
    # advance. Last-state gradients are excluded by the original API definition.
    cases = [(15, "static", False), (100, "variable", True), (1200, "grouped", True)]
    for length, bc_kind, gated in cases:
        batch, width, state = 2, 32, 16
        u = torch.randn(batch, width, length, device="cuda") * 0.2
        delta = torch.randn_like(u) * 0.2 - 2.0
        a = -0.1 - torch.rand(width, state, device="cuda")
        if bc_kind == "static":
            shape = (width, state)
        elif bc_kind == "variable":
            shape = (batch, state, length)
        else:
            shape = (batch, 2, state, length)
        b = torch.randn(shape, device="cuda") * 0.2
        c = torch.randn(shape, device="cuda") * 0.2
        d = torch.randn(width, device="cuda") * 0.2
        z = torch.randn_like(u) if gated else None
        bias = torch.randn(width, device="cuda") * 0.1
        originals = [u, delta, a, b, c, d, z, bias]
        actual_args = [item.detach().clone().requires_grad_(True) if item is not None else None for item in originals]
        reference_args = [item.detach().clone().requires_grad_(True) if item is not None else None for item in originals]
        actual, last = operators.selective_scan_fn(*actual_args, delta_softplus=True, return_last_state=True)
        reference, last_reference = operators.selective_scan_ref(*reference_args, delta_softplus=True, return_last_state=True)
        torch.testing.assert_close(actual, reference, atol=2e-4, rtol=2e-3)
        torch.testing.assert_close(last, last_reference, atol=2e-4, rtol=2e-3)
        probe = torch.randn_like(actual)
        actual_gradients = torch.autograd.grad((actual * probe).sum(), [x for x in actual_args if x is not None])
        reference_gradients = torch.autograd.grad((reference * probe).sum(), [x for x in reference_args if x is not None])
        gradient_errors = []
        for gradient, reference_gradient in zip(actual_gradients, reference_gradients):
            if not bool(torch.isfinite(gradient).all()):
                raise RuntimeError("NONFINITE_CUDA_GRADIENT")
            torch.testing.assert_close(gradient, reference_gradient, atol=5e-4, rtol=3e-3)
            gradient_errors.append(comparison(torch, gradient, reference_gradient))
        results.append({
            "length": length, "BC_layout": bc_kind, "gated": gated,
            "output": comparison(torch, actual, reference),
            "last_state": comparison(torch, last, last_reference),
            "gradient_errors": gradient_errors,
        })
    torch.cuda.synchronize()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--interface-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda-12.8"))
    parser.add_argument("--max-jobs", type=int, default=2)
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    interface = args.interface_file.resolve()
    output = args.output.resolve()
    # Keep every generated file outside the read-only official source checkout.
    if output == source_root or source_root in output.parents or output in source_root.parents:
        raise ValueError("PRIVATE_OUTPUT_MUST_BE_SEPARATE_FROM_SOURCE")
    if platform.system() != "Linux":
        raise RuntimeError("EXPLICIT_LINUX_BUILD_REQUIRED")
    authenticate(source_root, interface)
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "BUILD_AND_ACCEPTANCE.json"
    receipt = {
        "status": "STARTED", "started_utc": datetime.now(timezone.utc).isoformat(),
        "official_kernel_commit": SOURCE_COMMIT, "kernel_source_hashes": SOURCE_HASHES,
        "original_python_interface_sha256": OLD_INTERFACE_SHA,
        "model_core_changes": False, "global_install": False,
        "optimizer_updates": 0, "old_120_cpp_compiled": False,
        "old_120_torch291_compilation_compatibility": "UNTESTED",
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    started = time.perf_counter()
    try:
        os.environ["CUDA_HOME"] = str(args.cuda_home)
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"
        os.environ["MAX_JOBS"] = str(args.max_jobs)
        os.environ["TORCH_EXTENSIONS_DIR"] = str(output / "extensions")
        import torch
        from torch.utils.cpp_extension import load
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA_DEVICE_REQUIRED_FOR_NUMERICAL_ACCEPTANCE")
        if torch.cuda.get_device_capability() != (8, 6):
            raise RuntimeError("REGISTERED_A6000_SM86_DEVICE_REQUIRED")
        receipt["environment"] = {
            "python": sys.version, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "cuda_home": str(args.cuda_home), "gpu": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
            "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
            "nvcc": subprocess.check_output([str(args.cuda_home / "bin/nvcc"), "--version"], text=True),
        }
        build = output / "extension"
        build.mkdir(exist_ok=True)
        source_files = [str(source_root / path) for path in SOURCE_HASHES if path.endswith((".cpp", ".cu"))]
        cuda_flags = [
            "-O3", "-std=c++17", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
            "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math", "-lineinfo", "--threads", "2",
        ]
        extension = load(
            name="selective_scan_cuda", sources=source_files,
            extra_cflags=["-O3", "-std=c++17"], extra_cuda_cflags=cuda_flags,
            extra_include_paths=[str(source_root / "csrc/selective_scan")],
            build_directory=str(build), with_cuda=True, verbose=True,
        )
        sys.modules["selective_scan_cuda"] = extension
        receipt["extension_sha256"] = sha256(extension.__file__)
        receipt["cuda_flags"] = cuda_flags
        site = output / "site"
        package = site / "mamba_ssm"
        operations = package / "ops"
        operations.mkdir(parents=True, exist_ok=True)
        package.joinpath("__init__.py").write_text('"""Private Mamba-1 operator-only namespace. No model implementation."""\n', encoding="utf-8")
        operations.joinpath("__init__.py").write_text("", encoding="utf-8")
        shutil.copy2(interface, operations / "selective_scan_interface.py")
        shutil.copy2(source_root / "LICENSE", site / "MAMBA_LICENSE")
        spec = importlib.util.spec_from_file_location("_pcsa_mamba120_scan", interface)
        operators = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(operators)
        receipt["numerical_acceptance"] = validate_operator(torch, operators)
        # The launcher explicitly uses this path for this one task. Nothing is
        # inserted into the environment's site-packages or shell startup files.
        receipt["runtime_pythonpath"] = [str(site), str(build)]
        output.joinpath("activate_private_backend.sh").write_text(
            "# Source only for authorized task subprocesses.\n"
            + "export PYTHONPATH=" + __import__("shlex").quote(str(site) + ":" + str(build)) + '${PYTHONPATH:+:$PYTHONPATH}\n',
            encoding="utf-8",
        )
        receipt["status"] = "PASS"
    except Exception as error:
        receipt["status"] = "FAILED"
        receipt["error_type"] = type(error).__name__
        receipt["error"] = str(error)
        raise
    finally:
        receipt["elapsed_seconds"] = time.perf_counter() - started
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
