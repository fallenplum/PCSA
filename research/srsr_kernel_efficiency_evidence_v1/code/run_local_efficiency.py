"""Benchmark authenticated portable model weights on the local CPU or GPU.

The supplied --root contains the exported source tree and a private bundle/
directory. This runner reads no trajectory labels and performs no training.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from efficiency_protocol.benchmark_core import benchmark_network


FLOW_LABELS = ("SR-111", "Vanilla-Mamba2-Flow", "NORM", "FUSE")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def construct_model(label: str, root: Path, original_scaler: dict) -> nn.Module:
    """Construct the pinned model geometry without loading an initialization archive."""
    if label in FLOW_LABELS:
        from scripts.common_flow_state_encoder_factorial.model import build
        from scripts.self_reference_selection.model import SelfReferenceFlow

        network, _ = build("PM16", 31415, require_canonical=False)
        network.__class__ = SelfReferenceFlow
        network._forward_pre_hooks.clear()
        network._forward_pre_hooks_with_kwargs.clear()
        network.sr_arm = "PM16" if label == "Vanilla-Mamba2-Flow" else label
        network.capture_selection = False
        network.native_output = False
        if label == "FUSE":
            network.fusion = nn.Linear(128, 64)
    elif label in ("BatteryMFormer-VIQ", "IC2ML-VIQ"):
        from scripts.viq10lodo.bmf_ic2ml import build

        source_root = root / ".cache/viq10lodo/source_authentication/bmf_ic2ml"
        network = build(label.removesuffix("-VIQ"), source_root=source_root,
                        scaler_mean=original_scaler["mean"],
                        scaler_std=original_scaler["scale"])
        network.native_output = True
    elif label == "CPTransformer-VIQ":
        from scripts.viq10lodo.cp_transformer import build

        network = build()
        network.native_output = True
    elif label in ("PatchTST-VIQ", "iTransformer-VIQ"):
        from scripts.viq10lodo_extension.patch_itransformer import build

        source_root = root / ".cache/viq10lodo_extension/source_authentication/patch_itransformer"
        network = build(label.removesuffix("-VIQ"), source_root=source_root)
        network.native_output = True
    elif label == "CPMLP-VIQ":
        from scripts.viq10lodo_extension.cpmlp import build

        network = build()
        network.native_output = True
    elif label == "TimeMixerPP-VIQ":
        from scripts.viq10lodo_extension.timemixerpp import build

        network = build()
        network.native_output = True
    elif label == "MambaSL-VIQ":
        module = importlib.import_module("scripts.viq10lodo_official_mamba.model")
        network = module.MambaSLTrajectory()
        network.native_output = True
    else:
        raise ValueError("UNREGISTERED_PORTABLE_BENCHMARK_MODEL_" + label)
    network.arm = label
    return network


def arguments(raw, mask, reference, network, device):
    values = {
        "raw": torch.as_tensor(np.ascontiguousarray(raw), dtype=torch.float32, device=device),
        "point_mask": torch.as_tensor(np.ascontiguousarray(mask), dtype=torch.bool, device=device),
    }
    if getattr(network, "sr_arm", None) in ("SR-111", "NORM", "FUSE"):
        values["reference"] = torch.as_tensor(np.ascontiguousarray(reference),
                                            dtype=torch.float32, device=device)
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    bundle = root / "bundle"
    output_path = args.output / (args.model + ".json")
    identity = {}
    try:
        from scripts.self_reference_selection.views import construct_views
        from scripts.signal_only_4lodo_epo.data import standardize
        from scripts.signal_only_4lodo_epo.metrics import dense_from_queries

        identities = read_json(bundle / "identities.json")
        identity = identities[args.model]
        if identity.get("status") == "FAILED":
            raise ValueError("PORTABLE_EXPORT_FAILED_" + str(identity.get("error_type")))
        scaler_values = read_json(bundle / "scalers.json")
        original_scaler = scaler_values["original"]
        reference_scaler = scaler_values["reference"]
        with np.load(bundle / "inputs.npz", allow_pickle=False) as archive:
            physical = archive["physical"].copy()
            mask = archive["mask"].copy()
            raw = archive["raw"].copy()
            reference = archive["reference"].copy()
        if raw.shape[1:] != (100, 2, 150, 3) or mask.shape != raw.shape[:-1]:
            raise ValueError("PORTABLE_INPUT_GEOMETRY")
        if len(raw) < max(args.batch_sizes):
            raise ValueError("PORTABLE_INPUT_BATCH_SUPPORT_INSUFFICIENT")
        if not np.isfinite(raw[mask]).all() or not np.isfinite(physical[mask]).all():
            raise ValueError("PORTABLE_INPUT_NONFINITE_SUPPORTED_VALUES")
        torch.set_num_threads(2)
        torch.backends.cudnn.deterministic = True
        network = construct_model(args.model, root, original_scaler)
        weight_path = bundle / (args.model + ".pt")
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        network.load_state_dict(state, strict=True)
        parameters = sum(parameter.numel() for parameter in network.parameters())
        if parameters != identity["parameter_count"]:
            raise ValueError("PORTABLE_PARAMETER_COUNT_IDENTITY_MISMATCH")
        network.eval()

        def args_factory(batch_size, device):
            return arguments(raw[:batch_size], mask[:batch_size], reference[:batch_size],
                             network, device)

        @torch.inference_mode()
        def end_to_end(batch_size, device):
            values = physical[:batch_size]
            support = mask[:batch_size]
            if args.model in ("SR-111", "NORM", "FUSE"):
                r_view, n_view, _ = construct_views(values, support, original_scaler,
                                                  reference_scaler)
            else:
                r_view = standardize(values, support, original_scaler)
                n_view = r_view
            prediction = network(**arguments(r_view, support, n_view, network, device))
            query = prediction["queries"].float()
            if getattr(network, "native_output", False):
                query = (query - 0.8) / 0.2
            encoded = query.cpu().numpy().astype(np.float64)
            dense = 0.8 + 0.2 * dense_from_queries(encoded)
            if dense.shape != (batch_size, 5000) or not np.isfinite(dense).all():
                raise ValueError("PORTABLE_DENSE_OUTPUT_GEOMETRY_OR_NONFINITE")
            return dense

        input_hash = hashlib.sha256(raw.tobytes() + mask.tobytes() + reference.tobytes()).hexdigest()
        report = benchmark_network(
            network, args_factory, end_to_end, batch_sizes=args.batch_sizes,
            device=args.device, gpu_uuid=args.gpu_uuid, warmup=args.warmup,
            repeats=args.repeats, iterations=args.iterations, cpu_threads=2,
            metadata={
                "identity": identity,
                "portable_state_dict_sha256": file_hash(weight_path),
                "portable_inputs_archive_sha256": file_hash(bundle / "inputs.npz"),
                "portable_scalers_sha256": file_hash(bundle / "scalers.json"),
                "source_input_hash": input_hash,
                "fold": "HUST",
                "input_shape": [100, 2, 150, 3],
                "query_count": 128,
                "dense_output_points": 5000,
                "view_preprocessing": "frozen_numpy_FP64_reference_quantiles_and_source_scalers",
                "forward_output_scale": "native_soh" if network.native_output else "encoded_soh",
                "end_to_end_output_scale": "native_soh",
                "target_labels_read": False,
                "optimizer_updates": 0,
                "implementation": "frozen_eager_PyTorch",
            },
        )
        write_json(output_path, report)
    except Exception as error:
        write_json(output_path, {"status": "FAILED_RETAINED", "model": args.model,
                                 "error_type": type(error).__name__, "error": str(error),
                                 "identity": identity, "new_optimizer_updates": 0})
        raise
    print("LOCAL_BENCHMARK_COMPLETE", args.model, report["status"], flush=True)


if __name__ == "__main__":
    main()
