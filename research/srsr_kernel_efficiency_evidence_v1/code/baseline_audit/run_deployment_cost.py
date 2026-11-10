"""Source-only exact-output export acceptance and prediction-only cost benchmark."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

from deployment_views import prediction_gradient_summary, prediction_only_export
from inspect_prediction_parameter_paths import file_hash, state_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=("BatteryMFormer-VIQ", "IC2ML-VIQ"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--reuse-acceptance", type=Path,
                        help="Reuse a separately retained exact-output/gradient GPU receipt; "
                             "construct and prune on CPU before clean-process timing.")
    parser.add_argument("--runner", type=Path,
                        default=Path(__file__).resolve().parents[1] / "run_local_efficiency.py")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(args.runner.resolve().parent))
    spec = importlib.util.spec_from_file_location("portable_cost_constructor", args.runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from efficiency_protocol.benchmark_core import benchmark_network
    from scripts.signal_only_4lodo_epo.data import standardize
    from scripts.signal_only_4lodo_epo.metrics import dense_from_queries

    output_path = args.output / (args.model + "__deployment.json")
    if args.reuse_acceptance is not None and args.reuse_acceptance.resolve() == output_path.resolve():
        # Reject before the failure writer so the retained acceptance receipt
        # cannot be overwritten by a failed fresh-timing attempt.
        raise ValueError("ACCEPTANCE_RECEIPT_MUST_BE_SEPARATE_FROM_OUTPUT")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = root / "bundle"
    identity = module.read_json(bundle / "identities.json")[args.model]
    scaler = module.read_json(bundle / "scalers.json")["original"]
    try:
        with np.load(bundle / "inputs.npz", allow_pickle=False) as archive:
            physical = archive["physical"].copy()
            raw = archive["raw"].copy()
            mask = archive["mask"].copy()
        if len(raw) < 32 or raw.shape[1:] != (100, 2, 150, 3) or mask.shape != raw.shape[:-1]:
            raise ValueError("SOURCE_32_INPUT_GEOMETRY")
        original = module.construct_model(args.model, root, scaler)
        weight_path = bundle / (args.model + ".pt")
        original.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True),
                                 strict=True)
        original.eval()
        if args.reuse_acceptance is None:
            original.to(device)
        if sum(parameter.numel() for parameter in original.parameters()) != identity["parameter_count"]:
            raise ValueError("REGISTERED_PARAMETER_IDENTITY_MISMATCH")
        original_before = state_hash(original)
        exported, removed = prediction_only_export(original, args.model)
        exported_before = state_hash(exported)

        def kwargs(batch, target, values=raw, support=mask):
            return {"raw": torch.as_tensor(np.ascontiguousarray(values[:batch]),
                                            dtype=torch.float32, device=target),
                    "point_mask": torch.as_tensor(np.ascontiguousarray(support[:batch]),
                                                   dtype=torch.bool, device=target)}

        identity_hashes = {
            "portable_state_dict_sha256": file_hash(weight_path),
            "portable_inputs_archive_sha256": file_hash(bundle / "inputs.npz"),
            "portable_scalers_sha256": file_hash(bundle / "scalers.json"),
        }
        acceptance_reference = None
        if args.reuse_acceptance is not None:
            receipt_path = args.reuse_acceptance.resolve()
            receipt = module.read_json(receipt_path)
            prior_metadata = receipt["metadata"]
            acceptance = prior_metadata["export_acceptance"]
            if receipt.get("status") != "COMPLETE" or prior_metadata.get("deployment_export") is not True:
                raise ValueError("REUSED_ACCEPTANCE_RECEIPT_NOT_COMPLETE_EXPORT")
            if prior_metadata.get("identity") != identity:
                raise ValueError("REUSED_ACCEPTANCE_SELECTED_IDENTITY_MISMATCH")
            for key, value in identity_hashes.items():
                if prior_metadata.get(key) != value:
                    raise ValueError("REUSED_ACCEPTANCE_FILE_HASH_MISMATCH_" + key)
            if (acceptance.get("source_batteries") != 32
                    or acceptance.get("new_optimizer_updates") != 0
                    or acceptance.get("target_labels_read") is not False
                    or acceptance.get("removed_modules") != removed):
                raise ValueError("REUSED_ACCEPTANCE_PROTOCOL_MISMATCH")
            for name, shape in (("queries", [32, 128]), ("anchor", [32])):
                comparison = acceptance["output_comparison"][name]
                if (comparison.get("exact_equal") is not True
                        or comparison.get("maximum_absolute_difference") != 0.0
                        or comparison.get("shape") != shape):
                    raise ValueError("REUSED_ACCEPTANCE_NOT_EXACT_" + name)
            if (acceptance.get("original_state_unchanged") is not True
                    or acceptance.get("export_state_unchanged") is not True):
                raise ValueError("REUSED_ACCEPTANCE_STATE_CHANGED")
            original_count = sum(parameter.numel() for parameter in original.parameters())
            export_count = sum(parameter.numel() for parameter in exported.parameters())
            if (acceptance["original_prediction_gradient"]["registered_parameters"] != original_count
                    or acceptance["export_prediction_gradient"]["registered_parameters"] != export_count
                    or acceptance["export_prediction_gradient"]["prediction_gradient_path_parameters"] != export_count
                    or acceptance["export_prediction_gradient"]["prediction_gradient_none_parameters"] != 0
                    or receipt["storage"]["total_parameters"] != export_count):
                raise ValueError("REUSED_ACCEPTANCE_PARAMETER_COUNT_MISMATCH")
            for field, current in (("original_state_sha256_before", original_before),
                                   ("export_state_sha256_before", exported_before)):
                # Earlier receipts bind state by the serialized selected-weight
                # SHA and state-unchanged checks. Compare tensor hashes as well
                # when the prior receipt actually recorded them.
                if field in acceptance and acceptance[field] != current:
                    raise ValueError("REUSED_ACCEPTANCE_TENSOR_HASH_MISMATCH_" + field)
            if (receipt["environment"]["device"] != str(device)
                    or receipt["environment"]["torch"] != str(torch.__version__)):
                raise ValueError("REUSED_ACCEPTANCE_EXECUTION_ENVIRONMENT_MISMATCH")
            acceptance_reference = {
                "receipt_filename": receipt_path.name,
                "receipt_sha256": file_hash(receipt_path),
                "prior_created_utc": receipt.get("created_utc"),
                "prior_environment": receipt["environment"],
                "selected_weight_input_scaler_file_hashes_verified": True,
                "prior_tensor_hashes_recorded": "original_state_sha256_before" in acceptance,
                "this_process_gpu_acceptance_forward_calls": 0,
                "this_process_gpu_gradient_calls": 0,
                "construction_and_pruning_device": "cpu",
            }
        else:
            acceptance = {"source_batteries": 32, "new_optimizer_updates": 0,
                          "target_labels_read": False, "removed_modules": removed,
                          "output_comparison": {}}
            with torch.inference_mode():
                inputs = kwargs(32, device)
                expected = original(**inputs)
                actual = exported(**inputs)
                for name in ("queries", "anchor"):
                    if not torch.isfinite(expected[name]).all() or not torch.isfinite(actual[name]).all():
                        raise ValueError("NONFINITE_EXPORT_PREDICTION_" + name)
                    equal = bool(torch.equal(expected[name], actual[name]))
                    acceptance["output_comparison"][name] = {
                        "exact_equal": equal, "shape": list(actual[name].shape),
                        "maximum_absolute_difference": float((actual[name] - expected[name]).abs().max())}
                    if not equal:
                        raise ValueError("PREDICTION_ONLY_EXPORT_NOT_BITWISE_EQUAL_" + name)
                del inputs, expected, actual
            acceptance["original_prediction_gradient"] = prediction_gradient_summary(
                original, kwargs(1, device))
            acceptance["export_prediction_gradient"] = prediction_gradient_summary(
                exported, kwargs(1, device))
            acceptance["original_state_unchanged"] = state_hash(original) == original_before
            acceptance["export_state_unchanged"] = state_hash(exported) == exported_before
        acceptance["original_state_sha256_before"] = original_before
        acceptance["export_state_sha256_before"] = exported_before
        if not acceptance["original_state_unchanged"] or not acceptance["export_state_unchanged"]:
            raise RuntimeError("EXPORT_ACCEPTANCE_CHANGED_SELECTED_STATE")
        del original
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        @torch.inference_mode()
        def end_to_end(batch, target):
            standardized = standardize(physical[:batch], mask[:batch], scaler)
            inputs = kwargs(batch, target, standardized, mask)
            prediction = exported(**inputs)
            encoded = ((prediction["queries"].float() - 0.8) / 0.2).cpu().numpy().astype(np.float64)
            dense = 0.8 + 0.2 * dense_from_queries(encoded)
            if dense.shape != (batch, 5000) or not np.isfinite(dense).all():
                raise ValueError("DEPLOYMENT_DENSE_OUTPUT_GEOMETRY_OR_NONFINITE")
            return dense

        report = benchmark_network(
            exported, kwargs, end_to_end, batch_sizes=(1, 8, 32), device=device,
            gpu_uuid=args.gpu_uuid, warmup=10, repeats=3, iterations=30,
            cpu_threads=2,
            metadata={"identity": identity, "deployment_export": True,
                      "export_acceptance": acceptance,
                      "acceptance_reused_from_separate_process": acceptance_reference,
                      **identity_hashes,
                      "new_optimizer_updates": 0, "target_labels_read": False,
                      "export_semantics": "selected weights, query/anchor identical on32source; auxiliary-only paths removed",
                      "cost_scope": "prediction-only export, separately reported from unmodified training wrapper"})
        if state_hash(exported) != exported_before:
            raise RuntimeError("BENCHMARK_MUTATED_EXPORT_STATE")
        module.write_json(output_path, report)
        print("DEPLOYMENT_BENCHMARK_COMPLETE", args.model, report["status"], flush=True)
    except Exception as error:
        module.write_json(output_path, {"status": "FAILED_RETAINED", "model": args.model,
                                       "error_type": type(error).__name__, "error": str(error),
                                       "new_optimizer_updates": 0, "target_labels_read": False})
        raise


if __name__ == "__main__":
    main()
