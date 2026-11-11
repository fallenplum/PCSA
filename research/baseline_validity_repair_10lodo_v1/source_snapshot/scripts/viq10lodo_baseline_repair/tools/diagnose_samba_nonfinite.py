"""Read-only input-side diagnosis of the fixed SambaMixer selected model.

This tool never calls load_data/load_pack, never decompresses a target label or
future-support NPZ member, and never writes official predictions. Instrumented
forwards only observe the already failing batch. They do not replace operators.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import functools
import hashlib
import importlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tensors(value, prefix=""):
    if isinstance(value, torch.Tensor):
        yield prefix or "tensor", value
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from tensors(item, prefix + "/" + str(index))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensors(item, prefix + "/" + str(key))


def stats(value):
    result = []
    with _disable_current_modes(), torch.no_grad():
        for name, tensor in tensors(value):
            item = dict(path=name, shape=list(tensor.shape), dtype=str(tensor.dtype),
                        device=str(tensor.device), elements=tensor.numel())
            if tensor.numel():
                finite = torch.isfinite(tensor)
                item["finite_elements"] = int(finite.sum())
                item["all_finite"] = bool(finite.all())
                values = tensor.detach()[finite].double()
                if values.numel():
                    item.update(finite_minimum=float(values.min()),
                                finite_maximum=float(values.max()),
                                finite_absmax=float(values.abs().max()))
            else:
                item.update(finite_elements=0, all_finite=True)
            result.append(item)
    return result


def finite(value):
    with _disable_current_modes(), torch.no_grad():
        return all(bool(torch.isfinite(t).all()) for _, t in tensors(value))


class Capture:
    def __init__(self, maximum_bytes):
        self.maximum_bytes = maximum_bytes
        self.used = 0
        self.data = {}
        self.omitted = []

    def add(self, name, value):
        with _disable_current_modes(), torch.no_grad():
            saved = {}
            for path, tensor in tensors(value):
                size = tensor.numel() * tensor.element_size()
                if size + self.used <= self.maximum_bytes:
                    saved[path] = tensor.detach().cpu().clone()
                    self.used += size
                else:
                    self.omitted.append(dict(name=name, path=path, bytes=size))
            self.data[name] = saved


class FirstNonfinite(RuntimeError):
    pass


class OperatorTrace(TorchDispatchMode):
    """Stop at the first observed nonfinite ATen output on the failing batch."""

    def __init__(self, capture, stack):
        super().__init__()
        self.capture, self.stack = capture, stack
        self.calls = 0
        self.first = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        self.calls += 1
        floating = [t for _, t in tensors(output) if t.is_floating_point() or t.is_complex()]
        if floating and not finite(floating):
            self.first = dict(operator=str(func), module_stack=list(self.stack),
                              operation_index=self.calls, inputs=stats((args, kwargs or {})),
                              outputs=stats(output))
            self.first["inputs_all_finite"] = finite((args, kwargs or {}))
            self.capture.add("first_aten_inputs", (args, kwargs or {}))
            self.capture.add("first_aten_outputs", output)
            # Only this exact operator, with its exact operands, can be replayed.
            self.saved_operator = (func, args, kwargs or {})
            raise FirstNonfinite(str(func))
        return output


@contextmanager
def module_observers(network, events, capture, stack):
    handles = []
    first = [False]

    def before(name):
        def hook(module, arguments):
            stack.append(name)
            events.append(dict(kind="module_input", module=name,
                               module_type=type(module).__name__, tensors=stats(arguments)))
        return hook

    def after(name):
        def hook(module, arguments, output):
            item = dict(kind="module_output", module=name,
                        module_type=type(module).__name__, tensors=stats(output))
            if not finite(output) and not first[0]:
                first[0] = True
                item["first_observed_nonfinite_module_output"] = True
                item["inputs"] = stats(arguments)
                capture.add("first_module_inputs", arguments)
                capture.add("first_module_outputs", output)
            events.append(item)
            if stack and stack[-1] == name:
                stack.pop()
        return hook

    for name, module in network.named_modules():
        handles.append(module.register_forward_pre_hook(before(name)))
        handles.append(module.register_forward_hook(after(name)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
        stack.clear()


@contextmanager
def opaque_observers(network, events):
    """Observe CUDA scan/inner function boundaries, returning unchanged tensors."""
    changed = []
    namespaces = {}
    for module in network.modules():
        namespace = getattr(getattr(type(module), "forward", None), "__globals__", None)
        if namespace is not None:
            namespaces[id(namespace)] = namespace

    def wrapper(name, original):
        @functools.wraps(original)
        def observed(*args, **kwargs):
            output = original(*args, **kwargs)
            events.append(dict(kind="opaque_operator_output", operator=name,
                               inputs=stats((args, kwargs)), outputs=stats(output),
                               inputs_all_finite=finite((args, kwargs)),
                               outputs_all_finite=finite(output)))
            return output
        return observed

    names = ("selective_scan_fn", "mamba_inner_fn", "mamba_inner_fn_no_out_proj", "causal_conv1d_fn")
    for namespace in namespaces.values():
        for name in names:
            function = namespace.get(name)
            if callable(function):
                changed.append((namespace, name, function))
                namespace[name] = wrapper(name, function)
    try:
        yield
    finally:
        for namespace, name, original in reversed(changed):
            namespace[name] = original


def input_only_pack(c, fold):
    """Use provenance fields, but access no label/support member of the NPZ."""
    from scripts.viq10lodo import common as base
    from scripts.viq10lodo.data import SPLIT_SHAS, SIGNAL_MANIFEST_SHA
    from scripts.signal_only_4lodo_epo.data import _array_sha

    directory = base.PRIVATE / "data" / "folds" / fold
    receipt_path = directory / "test.json"
    metadata = c.read(receipt_path)
    # The role receipt is provenance metadata. None of its label/support-count
    # fields are used, copied into the report, or supplied to the model.
    require(metadata["status"] == "COMPLETE" and metadata["fold"] == fold
            and metadata["role"] == "test", "TARGET_INPUT_PROVENANCE_IDENTITY")
    require(metadata["split_sha256"] == SPLIT_SHAS[fold]
            and metadata["signal_manifest_sha256"] == SIGNAL_MANIFEST_SHA,
            "TARGET_INPUT_SPLIT_OR_CORPUS_IDENTITY")
    path = (base.PRIVATE / metadata["archive"]["path"]).resolve()
    require(path == (directory / "test.npz").resolve()
            and path.is_relative_to(base.PRIVATE.resolve()), "TARGET_INPUT_ARCHIVE_PATH")
    require(c.sha(path) == metadata["archive"]["sha256"], "TARGET_INPUT_ARCHIVE_SHA")
    scaler_sha = c.sha(directory / "scaler.json")
    require(scaler_sha == metadata["scaler_sha256"], "TARGET_INPUT_SCALER_SHA")
    keys = ("raw", "point_mask", "query_records", "scaler_sha256")
    with np.load(path, allow_pickle=False) as archive:
        pack = {key: archive[key].copy() for key in keys}
    for key in keys:
        require(_array_sha(pack[key]) == metadata["field_array_sha256"][key],
                "TARGET_INPUT_FIELD_SHA_" + key)
    require(pack["raw"].dtype == np.float32 and pack["point_mask"].dtype == np.bool_
            and pack["raw"].shape[1:] == (100, 2, 150, 3)
            and pack["point_mask"].shape == pack["raw"].shape[:-1], "TARGET_INPUT_GEOMETRY")
    require(np.array_equal(pack["query_records"], c.QUERY)
            and str(pack["scaler_sha256"].item()) == scaler_sha, "TARGET_INPUT_COORDINATES")
    provenance = dict(role_receipt_sha256=c.sha(receipt_path), archive_sha256=c.sha(path),
                      scaler_sha256=scaler_sha, array_sha256={key: _array_sha(pack[key]) for key in keys},
                      decompressed_npz_members=list(keys), ordered_batch_selection="unchanged stored order",
                      labels_decompressed=False, future_support_decompressed=False,
                      role_provenance_label_counts_used=False)
    return pack, provenance


def local_fp64_reference(trace):
    """Diagnostic reference only. Never substitute an output into the model."""
    if trace.first is None or trace.first["operator"] != "aten.native_layer_norm.default":
        return dict(status="NOT_APPLICABLE", supported_operator="aten.native_layer_norm.default")
    _, arguments, kwargs = trace.saved_operator
    if not finite((arguments, kwargs)):
        return dict(status="NOT_APPLICABLE_NONFINITE_OPERANDS")
    value, shape, weight, bias, eps = arguments
    with _disable_current_modes(), torch.no_grad():
        output, mean, inverse_std = torch.ops.aten.native_layer_norm.default(
            value.detach().cpu().double(), shape,
            None if weight is None else weight.detach().cpu().double(),
            None if bias is None else bias.detach().cpu().double(), eps)
        normalized = value.detach().cpu().double().flatten(-len(shape))
        variance = normalized.var(dim=-1, unbiased=False)
        return dict(status="EXACT_LOCAL_OPERATOR_FP64_REFERENCE_ONLY", outputs=stats((output, mean, inverse_std)),
                    population_variance=stats(variance), float32_maximum=float(torch.finfo(torch.float32).max),
                    used_for_official_prediction=False, used_for_model_selection=False)


def run(args, report):
    from scripts.viq10lodo_baseline_repair import common as c
    from scripts.viq10lodo_baseline_repair.evaluate import verify_all_source_gate
    from scripts.signal_only_4lodo_epo.train import state_hash
    from scripts.viq10lodo.io import inputs

    unit = next(unit for unit in c.units() if unit["name"] == args.unit)
    require(unit["arm"] == "SambaMixer-VIQ", "SAMBA_ONLY_DIAGNOSTIC")
    output_root = args.output.resolve()
    require(output_root.is_relative_to(c.PRIVATE.resolve()), "DIAGNOSTIC_OUTPUT_MUST_BE_PRIVATE")
    require(not output_root.exists(), "FRESH_DIAGNOSTIC_DIRECTORY_REQUIRED")
    output_root.mkdir(parents=True)
    report["output_directory_created"] = True
    report["source_seal_sha256"] = verify_all_source_gate()
    lock = c.verify_lock(unit["arm"])
    fit_path = c.PUBLIC / "fits" / (unit["name"] + ".json")
    fit = c.read(fit_path)
    require(fit["status"] == "COMPLETE" and fit["unit"] == unit
            and fit["configuration"] == lock["configuration"], "SELECTED_SOURCE_IDENTITY")
    require(fit["configuration"]["microbatch"] == 2, "ORIGINAL_MICROBATCH_TWO_REQUIRED")
    selected_path = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
    require(c.sha(selected_path) == fit["selected_checkpoint_sha256"], "SELECTED_FILE_SHA")
    selected = torch.load(selected_path, map_location="cpu", weights_only=False)
    require(selected["unit"] == unit and selected["configuration"] == fit["configuration"]
            and selected["lock_sha256"] == c.sha(c.arm_lock_path(unit["arm"]))
            and selected["initial_state_sha256"] == fit["initial_state_sha256"]
            and selected["state"]["epoch"] == fit["selected_epoch"]
            and selected["state"]["update"] == fit["selected_update"], "SELECTED_PAYLOAD_IDENTITY")
    module = importlib.import_module("scripts.viq10lodo_baseline_repair.official_models")
    network = module.build(unit["arm"], backend=fit["configuration"]["operator_backend"])
    network.arm = unit["arm"]
    network.load_state_dict(selected["model"], strict=True)
    del selected
    require(all(p.dtype == torch.float32 for p in network.parameters()), "FP32_PARAMETERS_REQUIRED")
    before = state_hash(network.state_dict())
    report.update(unit=unit, selected_checkpoint_sha256=c.sha(selected_path),
                  fit_receipt_sha256=c.sha(fit_path), arm_lock_sha256=c.sha(c.arm_lock_path(unit["arm"])),
                  selected_model_state_sha256=before, original_microbatch=2,
                  operator_backend=fit["configuration"]["operator_backend"])
    pack, report["input_provenance"] = input_only_pack(c, unit["fold"])
    network.to(args.device).eval()
    rng_cpu = torch.get_rng_state().clone()
    rng_gpu = torch.cuda.get_rng_state(args.device).clone() if torch.device(args.device).type == "cuda" else None
    report["ordinary_batches"] = []
    failed = None
    capture = Capture(args.capture_mib * 1024 * 1024)
    with torch.no_grad():
        for start in range(0, len(pack["raw"]), 2):
            arguments = inputs(pack, slice(start, start + 2), args.device)
            output = network(**arguments)
            # Reproduce io.py's native-to-encoded finite check, with no storage.
            encoded = ((output["queries"].float() - 0.8) / 0.2,
                       (output["anchor"].float() - 0.8) / 0.2)
            good = finite(encoded)
            report["ordinary_batches"].append(dict(start=start, size=len(arguments["raw"]), finite=good))
            if not good:
                failed = (start, arguments)
                report["failed_original_batch"] = dict(start=start, size=len(arguments["raw"]),
                                                        inputs=stats(arguments), native_output=stats(output),
                                                        encoded_output=stats(encoded))
                break
        if failed is not None:
            _, arguments = failed
            capture.add("failed_batch_input", arguments)
            events, stack = [], []
            with module_observers(network, events, capture, stack), opaque_observers(network, events):
                replay = network(**arguments)
            require(not finite(replay), "OBSERVED_BATCH_DID_NOT_REPRODUCE")
            report["failed_batch_ordered_module_and_operator_events"] = events
            report["first_observed_nonfinite_module"] = next(
                (item for item in events if item.get("first_observed_nonfinite_module_output")), None)
            report["first_observed_nonfinite_opaque_boundary"] = next(
                (item for item in events if item.get("kind") == "opaque_operator_output"
                 and not item["outputs_all_finite"]), None)
            trace = OperatorTrace(capture, [])
            try:
                with trace:
                    network(**arguments)
            except FirstNonfinite:
                pass
            report["first_observed_nonfinite_aten"] = trace.first
            report["aten_calls_until_stop"] = trace.calls
            report["operator_resolution_limit"] = (
                "CUDA extension internals are opaque. The first observed ATen output and official Python fused boundaries "
                "are reported separately; a nonfinite ATen input can originate inside an earlier fused kernel.")
            if args.local_fp64:
                report["local_fp64_reference"] = local_fp64_reference(trace)
    require(state_hash(network.state_dict()) == before, "DIAGNOSTIC_MUTATED_SELECTED_MODEL")
    require(torch.equal(torch.get_rng_state(), rng_cpu), "DETERMINISTIC_EVAL_CHANGED_CPU_RNG")
    if rng_gpu is not None:
        require(torch.equal(torch.cuda.get_rng_state(args.device), rng_gpu), "DETERMINISTIC_EVAL_CHANGED_GPU_RNG")
    require(c.sha(selected_path) == report["selected_checkpoint_sha256"], "DIAGNOSTIC_CHANGED_SELECTED_FILE")
    report.update(model_state_unchanged=True, selected_file_unchanged=True, rng_unchanged=True,
                  observed_target_batches=len(report["ordinary_batches"]), captured_bytes=capture.used,
                  capture_omissions=capture.omitted,
                  status="NONFINITE_REPRODUCED_DIAGNOSIS_ONLY" if failed is not None else "NONFINITE_NOT_REPRODUCED")
    if capture.data:
        snapshot = output_root / "private_failed_prefix_tensors.pt"
        torch.save(capture.data, snapshot)
        report["private_capture_sha256"] = c.sha(snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--unit", default="SambaMixer_VIQ__outer_SNL__seed_1234")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-mib", type=int, default=64)
    parser.add_argument("--local-fp64", action="store_true", help="Same-input LN mathematical reference only")
    args = parser.parse_args()
    require(args.capture_mib >= 0, "NONNEGATIVE_CAPTURE_LIMIT_REQUIRED")
    sys.path.insert(0, str(args.repo.resolve()))
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = dict(status="STARTED", started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  environment=dict(torch=str(torch.__version__), cuda=torch.version.cuda, device=args.device),
                  optimizer_steps=0, backward_calls=0, model_updates=0, official_prediction_outputs_written=False,
                  target_labels_read=False, target_future_masks_read=False, target_errors_computed=False,
                  target_sample_filtering=False, local_references_never_substituted=True)
    try:
        run(args, report)
    except Exception as error:
        report.update(status="DIAGNOSTIC_FAILED", error_type=type(error).__name__,
                      error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        report["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        if report.get("output_directory_created"):
            destination = args.output / "diagnostic_receipt.json"
            destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({key: report.get(key) for key in ("status", "error", "optimizer_steps", "backward_calls")}), flush=True)


if __name__ == "__main__":
    main()
