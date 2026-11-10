"""Inspect registered parameters and a source-only prediction gradient graph.

This audit never loads future labels, trains a network, or changes a checkpoint.
The portable bundle supplies authenticated source-validation VIQ and selected
weights. Run gradient mode after the separately scheduled efficiency matrix.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


LABELS = ("BatteryMFormer-VIQ", "IC2ML-VIQ")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_hash(network):
    digest = hashlib.sha256()
    for name, value in network.state_dict().items():
        value = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def module_group(name):
    components = name.split(".")
    return ".".join(components[:2] if components[0] == "base" else components[:1])


def inspect(label, root, constructor, mode, device):
    bundle = root / "bundle"
    identity = read_json(bundle / "identities.json")[label]
    scaler = read_json(bundle / "scalers.json")["original"]
    network = constructor(label, root, scaler)
    weight_path = bundle / (label + ".pt")
    network.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True),
                            strict=True)
    network.to(device).eval()
    parameters = dict(network.named_parameters())
    total = sum(value.numel() for value in parameters.values())
    if total != identity["parameter_count"]:
        raise ValueError("PORTABLE_REGISTERED_PARAMETER_COUNT_MISMATCH")
    before = state_hash(network)
    rows = [{"name": name, "shape": list(value.shape), "numel": value.numel(),
             "requires_grad": value.requires_grad}
            for name, value in parameters.items()]
    result = {
        "model": label, "mode": mode, "device": str(device),
        "registered_parameters": total,
        "trainable_flag_parameters": sum(value.numel() for value in parameters.values()
                                         if value.requires_grad),
        "source_identity": {key: identity.get(key) for key in
                            ("fold", "seed", "checkpoint_sha256", "weights_status",
                             "source_selection_status")},
        "portable_weight_file_sha256": file_hash(weight_path),
        "no_optimizer_created": True, "optimizer_updates": 0,
        "future_label_arrays_loaded": False,
        "all_modules_eval": all(not module.training for module in network.modules()),
        "parameter_rows": rows,
    }
    if mode == "gradient":
        # Only source VIQ and point support are accessed. No physical IDs or
        # trajectory targets are loaded or emitted by this audit.
        with np.load(bundle / "inputs.npz", allow_pickle=False) as archive:
            raw = np.ascontiguousarray(archive["raw"][:1])
            mask = np.ascontiguousarray(archive["mask"][:1])
        if raw.shape != (1, 100, 2, 150, 3) or mask.shape != raw.shape[:-1]:
            raise ValueError("SOURCE_BATCH_ONE_INPUT_GEOMETRY")
        if not np.isfinite(raw[mask]).all():
            raise ValueError("NONFINITE_SUPPORTED_SOURCE_INPUT")
        trainable = {name: value for name, value in parameters.items() if value.requires_grad}
        executed = set()
        hooks = []
        for module in network.modules():
            owned = tuple(id(value) for value in module.parameters(recurse=False))
            if owned:
                hooks.append(module.register_forward_hook(
                    lambda module, args, output, owned=owned: executed.update(owned)))
        try:
            with torch.enable_grad():
                output = network(
                    raw=torch.as_tensor(raw, dtype=torch.float32, device=device),
                    point_mask=torch.as_tensor(mask, dtype=torch.bool, device=device))
                queries, anchor = output["queries"], output["anchor"]
                if not torch.isfinite(queries).all() or not torch.isfinite(anchor).all():
                    raise ValueError("NONFINITE_SOURCE_PREDICTION")
                gradients = torch.autograd.grad(
                    outputs=(queries, anchor), inputs=tuple(trainable.values()),
                    grad_outputs=(torch.ones_like(queries), torch.ones_like(anchor)),
                    allow_unused=True, materialize_grads=False)
            gradient_by_name = dict(zip(trainable, gradients))
            for row in rows:
                name = row["name"]
                gradient = gradient_by_name.get(name)
                row["module_forward_hook_observed"] = id(parameters[name]) in executed
                row["prediction_gradient_is_none"] = gradient is None
                row["prediction_gradient_nonzero_elements"] = (
                    0 if gradient is None else int(torch.count_nonzero(gradient)))
                row["prediction_gradient_finite"] = (
                    None if gradient is None else bool(torch.isfinite(gradient).all()))
            result.update({
                "source_batch_size": 1,
                "source_input_bundle_sha256": file_hash(bundle / "inputs.npz"),
                "prediction_gradient_path_parameters": sum(
                    row["numel"] for row in rows if not row["prediction_gradient_is_none"]),
                "prediction_gradient_none_parameters": sum(
                    row["numel"] for row in rows if row["prediction_gradient_is_none"]),
                "prediction_gradient_none_names": [
                    row["name"] for row in rows if row["prediction_gradient_is_none"]],
                "gradient_scalar_definition": "sum(128 source queries) + source anchor",
                "gradient_path_interpretation": (
                    "Autograd connectivity for this eval-mode source input. None and zero "
                    "are distinguished. This is not a proof of minimal deployment size, "
                    "global necessity, predictive contribution, or training capacity."),
            })
        finally:
            for hook in hooks:
                hook.remove()
    after = state_hash(network)
    if after != before:
        raise RuntimeError("STATE_MUTATED_DURING_PARAMETER_AUDIT")
    result["state_sha256_before"] = before
    result["state_sha256_after"] = after
    result["all_parameter_grad_buffers_none"] = all(
        value.grad is None for value in parameters.values())
    groups = defaultdict(lambda: {"registered": 0, "trainable_flag": 0,
                                  "prediction_gradient_path": 0 if mode == "gradient" else None})
    for row in rows:
        group = groups[module_group(row["name"])]
        group["registered"] += row["numel"]
        group["trainable_flag"] += row["numel"] * int(row["requires_grad"])
        if mode == "gradient" and not row["prediction_gradient_is_none"]:
            group["prediction_gradient_path"] += row["numel"]
    result["module_groups"] = dict(groups)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runner", type=Path,
                        default=Path(__file__).resolve().parents[1] / "run_local_efficiency.py")
    parser.add_argument("--mode", choices=("static", "gradient"), default="static")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", choices=LABELS, nargs="+", default=list(LABELS))
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(args.runner.resolve().parent))
    spec = importlib.util.spec_from_file_location("portable_cost_constructor", args.runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(2)
    payload = {"audit": "source_prediction_parameter_paths_v1", "models": {}}
    for label in args.model:
        payload["models"][label] = inspect(label, root, module.construct_model,
                                           args.mode, torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
                           encoding="utf-8")
    print(json.dumps({name: {key: row[key] for key in
                           ("registered_parameters", "trainable_flag_parameters")}
                      for name, row in payload["models"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
