"""Finite real source-only forward/backward acceptance without optimization."""
from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np
import torch

from . import common as c
from .evaluate import math_flags
from .io import inputs
from .model import initialized_model
from .train_native import (source_arrays, source_supervision,
                           batch_denominators, native_batch_objective)
from scripts.signal_only_4lodo_epo.model import parameter_hash


PARTITION_CHECK_CELLS = 2


def accept_one(unit, device="cuda", microbatch=None):
    if unit["arm"] not in c.NATIVE_ARMS:
        raise ValueError("FINITE_ACCEPTANCE_REQUIRES_NATIVE_BASELINE")
    math_flags()
    network, metadata = initialized_model(unit)
    initial = {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}
    before = parameter_hash(network)
    pack = c.load_data(unit["fold"], "train", include_capacity_state=unit["arm"] == "IC2ML-VIQ",
                       include_aux_life=unit["arm"] == "IC2ML-VIQ")
    # Selection is fixed by observed identity hashing, never by labels or loss.
    order = sorted(range(len(pack["ids"])), key=lambda index: hashlib.sha256(
        ("pcsa_viq10lodo_native_accept_v1/" + str(pack["ids"][index])).encode()).hexdigest())
    configuration = c.configurations()[unit["arm"]]
    registered_microbatch = int(configuration["microbatch"])
    if microbatch is not None and microbatch not in (8, 128):
        raise ValueError("FINITE_ACCEPTANCE_MICROBATCH_OVERRIDE_MUST_BE_8_OR_128")
    microbatch = registered_microbatch if microbatch is None else int(microbatch)
    selected = np.asarray(order[:microbatch], dtype=np.int64)
    if len(selected) == 0:
        raise ValueError("FINITE_ACCEPTANCE_SOURCE_COHORT_EMPTY")
    arguments = inputs(pack, selected, device)
    arrays = source_arrays(pack, unit["arm"])
    supervision = source_supervision(arrays, selected, device)
    denominators = batch_denominators(arrays, selected)
    network.to(device).eval()
    began = time.perf_counter()
    gpu = torch.device(device).type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        result = network(**arguments)
        for key, shape in (("queries", (len(selected), 128)), ("anchor", (len(selected),))):
            if result[key].shape != shape or result[key].dtype != torch.float32 or not bool(torch.isfinite(result[key]).all()):
                raise ValueError("FINITE_NATIVE_OUTPUT_GEOMETRY_DTYPE_" + key)
        # No masked value may become an observed signal after normalization.
        corrupted = arguments["raw"].clone()
        corrupted[~arguments["point_mask"]] = torch.nan
        changed = network(raw=corrupted, point_mask=arguments["point_mask"])
        for key in ("queries", "anchor"):
            torch.testing.assert_close(result[key], changed[key], atol=0, rtol=0)
        prefix_mask = arguments["point_mask"].clone()
        prefix_mask[:, 40:] = False
        future_nan = arguments["raw"].clone()
        future_nan[:, 40:] = torch.nan
        prefix_first = network(raw=arguments["raw"], point_mask=prefix_mask)
        prefix_second = network(raw=future_nan, point_mask=prefix_mask)
        for key in ("queries", "anchor"):
            torch.testing.assert_close(prefix_first[key], prefix_second[key], atol=0, rtol=0)
        pieces = [network(raw=arguments["raw"][index:index + 1],
                          point_mask=arguments["point_mask"][index:index + 1])
                  for index in range(min(len(selected), PARTITION_CHECK_CELLS))]
        batch_maximum = {}
        for key in ("queries", "anchor"):
            joined = torch.cat([part[key] for part in pieces])
            first_two = result[key][:len(joined)]
            torch.testing.assert_close(first_two, joined, atol=2e-6, rtol=1e-5)
            batch_maximum[key] = float((first_two - joined).abs().max())
    eval_peak_allocated = int(torch.cuda.max_memory_allocated(device)) if gpu else None
    eval_peak_reserved = int(torch.cuda.max_memory_reserved(device)) if gpu else None
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    network.train()
    network.zero_grad(set_to_none=True)
    amp = gpu and configuration["precision"] == "FP16"
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=amp):
        training_output = network(**arguments)
        loss, sums, counts = native_batch_objective(network, training_output, supervision, denominators)
    if not bool(torch.isfinite(loss)):
        raise ValueError("FINITE_NATIVE_SOURCE_OBJECTIVE_REQUIRED")
    loss.backward()
    source_phase_peak_allocated = int(torch.cuda.max_memory_allocated(device)) if gpu else None
    source_phase_peak_reserved = int(torch.cuda.max_memory_reserved(device)) if gpu else None
    missing, zero = [], []
    nonzero_parameters = 0
    for name, parameter in network.named_parameters():
        if parameter.grad is None:
            missing.append(name)
        elif not bool(torch.isfinite(parameter.grad).all()):
            raise ValueError("NONFINITE_NATIVE_GRADIENT_" + name)
        elif bool(parameter.grad.abs().sum() > 0):
            nonzero_parameters += parameter.numel()
        else:
            zero.append(name)
    if nonzero_parameters == 0:
        raise ValueError("NATIVE_SOURCE_OBJECTIVE_HAS_NO_GRADIENT_PATH")
    network.zero_grad(set_to_none=True)
    network.load_state_dict(initial, strict=True)
    if parameter_hash(network) != before:
        raise ValueError("FINITE_ACCEPTANCE_DID_NOT_RESTORE_INITIAL_STATE")
    network.eval()
    with torch.no_grad():
        restored = network(**arguments)
        for key in ("queries", "anchor"):
            torch.testing.assert_close(restored[key], result[key], atol=0, rtol=0)
    if gpu:
        torch.cuda.synchronize(device)
    batchnorm_modules = sum(isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d))
                            for module in network.modules())
    receipt = {
        "status": "FINITE_SOURCE_FORWARD_BACKWARD_ACCEPTED",
        "unit": unit,
        "source_role": "train",
        "fixed_hash_selected_cells": len(selected),
        "selection_rule": "source_cells_by_fixed_ID_hash_up_to_registered_microbatch;no_label_or_prediction_selection",
        "registered_microbatch": registered_microbatch,
        "acceptance_microbatch_override": microbatch if microbatch != registered_microbatch else None,
        "source_forward_backward_microbatch": len(selected),
        "batchnorm_module_count": batchnorm_modules,
        "training_batchnorm_microbatch": len(selected) if batchnorm_modules else None,
        "spec_modified": False,
        "source_eval_peak_allocated_bytes": eval_peak_allocated,
        "source_eval_peak_reserved_bytes": eval_peak_reserved,
        "source_forward_backward_peak_allocated_bytes": source_phase_peak_allocated,
        "source_forward_backward_peak_reserved_bytes": source_phase_peak_reserved,
        "training_autocast_precision": "FP16" if amp else "FP32",
        "engineering_gradient_scaling": "unscaled_FP32_loss_backward;no_optimizer_created",
        "partition_comparison_cells": min(len(selected), PARTITION_CHECK_CELLS),
        "initialization_archive_sha256": metadata["initialization_archive_sha256"],
        "initial_state_sha256": before,
        "state_after_acceptance_restored_exactly": True,
        "parameters": metadata["parameters"],
        "nonzero_gradient_parameters_on_fixed_source_batch": nonzero_parameters,
        "no_gradient_parameter_names": missing,
        "zero_gradient_parameter_names": zero,
        "native_loss": float(loss.detach()),
        "source_component_counts": counts,
        "source_component_sums": {key: float(value.detach()) for key, value in sums.items()},
        "batch_partition_maximum_native_difference": batch_maximum,
        "batch_partition_tolerance": {"absolute": 2e-6, "relative": 1e-5},
        "invalid_input_nan_isolated": True,
        "masked_record_after40_nan_isolated": True,
        "output_space": "native_soh", "output_dtype": "float32",
        "device_type": torch.device(device).type,
        "GPU_model": torch.cuda.get_device_name(device) if gpu else None,
        "cuda_peak_allocated_bytes": max(eval_peak_allocated, source_phase_peak_allocated, int(torch.cuda.max_memory_allocated(device))) if gpu else None,
        "cuda_peak_reserved_bytes": max(eval_peak_reserved, source_phase_peak_reserved, int(torch.cuda.max_memory_reserved(device))) if gpu else None,
        "seconds": time.perf_counter() - began,
        "formal_training_jobs": 0, "optimizer_updates": 0,
        "target_arrays_read": False,
        "scope": "finite_source_engineering;shared_GPU_contention;no_optimizer_created",
    }
    private = c.PRIVATE / "acceptance" / unit["name"]
    c.save_npz(private / "fixed_source_forward.npz", source_indices=selected,
        source_ids=pack["ids"][selected],
        queries_native=result["queries"].detach().cpu().numpy(),
        anchor_native=result["anchor"].detach().cpu().numpy(),
        query_supervision_mask=arrays["query_mask"][selected])
    c.write(c.PUBLIC / "finite_acceptance" / (unit["name"] + ".json"), receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--accept-source", action="store_true", required=True)
    parser.add_argument("--fold", choices=c.FOLDS, default="HUST")
    parser.add_argument("--seed", choices=c.SEEDS, type=int, default=3407)
    parser.add_argument("--arm", choices=c.NATIVE_ARMS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--microbatch", type=int, choices=(8, 128), default=None)
    arguments = parser.parse_args()
    selected = [unit for unit in c.units() if unit["arm"] in c.NATIVE_ARMS
                and unit["fold"] == arguments.fold and unit["seed"] == arguments.seed
                and (arguments.arm is None or unit["arm"] == arguments.arm)]
    for unit in selected:
        try:
            accept_one(unit, arguments.device, microbatch=arguments.microbatch)
        except RuntimeError as error:
            c.write(c.PUBLIC / "finite_acceptance_failures" /
                    (unit["name"] + "_micro" + str(arguments.microbatch or c.configurations()[unit["arm"]]["microbatch"]) + ".json"),
                    dict(status="SOURCE_ENGINEERING_FAILED", unit=unit,
                         exception_type=type(error).__name__,
                         CUDA_out_of_memory=isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower(),
                         exception_text_sha256=hashlib.sha256(str(error).encode()).hexdigest(),
                         acceptance_microbatch=arguments.microbatch or c.configurations()[unit["arm"]]["microbatch"],
                         cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(arguments.device)) if torch.device(arguments.device).type == "cuda" else None,
                         cuda_peak_reserved_bytes=int(torch.cuda.max_memory_reserved(arguments.device)) if torch.device(arguments.device).type == "cuda" else None,
                         spec_modified=False, optimizer_updates=0, target_arrays_read=False))
            raise
        print("FINITE_NATIVE_ACCEPTANCE_COMPLETE", unit["name"], flush=True)


if __name__ == "__main__":
    main()
