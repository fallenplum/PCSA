"""Uniform zero-update target replay under the sealed source backend flags.

Original target archives, receipts, source selections and model code are read
only. Each registered unit gets an independent strict.npz and equivalence
receipt under the experiment's private cache. No target result selects a model.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch


POLICY = {
    "version": "pcsa_source_backend_target_replay_v1",
    "threads": 2, "matmul_allow_tf32": False,
    "cudnn_allow_tf32": False, "cudnn_deterministic": True,
    "cudnn_benchmark": False, "precision": "FP32",
    "microbatch": 8, "optimizer_updates": 0,
    "scope": "all_176_new_units_same_policy_same_source_selected_weights_and_target_pack",
}
POLICY_SHA = hashlib.sha256(json.dumps(POLICY, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()
FIELDS = ("queries", "learned_anchor", "prediction")
ANCHOR_FIELDS = ("anchor_base_encoded", "anchor_delta_encoded")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def backend_flags():
    return dict(threads=torch.get_num_threads(),
                matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
                cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
                cudnn_benchmark=bool(torch.backends.cudnn.benchmark))


def source_backend():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    actual = backend_flags()
    require(actual == {key: POLICY[key] for key in actual}, "SOURCE_BACKEND_FLAGS_NOT_EFFECTIVE")
    return actual


def compare_array(reference, actual):
    reference, actual = np.asarray(reference), np.asarray(actual)
    same_shape, same_dtype = reference.shape == actual.shape, reference.dtype == actual.dtype
    result = dict(reference_shape=list(reference.shape), strict_shape=list(actual.shape),
                  reference_dtype=str(reference.dtype), strict_dtype=str(actual.dtype),
                  same_shape=same_shape, same_dtype=same_dtype)
    if not same_shape:
        return dict(result, bitwise_equal=False, exact_values_equal=False)
    left, right = np.ascontiguousarray(reference), np.ascontiguousarray(actual)
    byte_equal = same_dtype and left.tobytes() == right.tobytes()
    difference = np.abs(left.astype(np.float64) - right.astype(np.float64))
    require(np.isfinite(difference).all(), "NONFINITE_REPLAY_COMPARISON")
    different_bytes = None
    if same_dtype:
        a = left.view(np.uint8).reshape(left.size, left.dtype.itemsize)
        b = right.view(np.uint8).reshape(right.size, right.dtype.itemsize)
        different_bytes = int(np.any(a != b, axis=1).sum())
    return dict(result, bitwise_equal=bool(byte_equal),
                exact_values_equal=bool(np.array_equal(left, right)),
                different_value_elements=int(np.count_nonzero(left != right)),
                different_bitwise_elements=different_bytes,
                max_abs_difference=float(difference.max(initial=0)),
                mean_abs_difference=float(difference.mean()) if difference.size else 0.0)


def runtime():
    project = Path(os.environ["PCSA_PROJECT_ROOT"])
    sys.path.insert(0, str(project))
    initial_backend = backend_flags()
    source_backend()
    from scripts.viq10lodo_srsr_head_anchor_v1.rlinear_model import RLinearVIQ
    # The same non-state marker supplied by the source worker's runtime wrapper.
    RLinearVIQ.fair_arm = "B0-FAIR"
    from scripts.viq10lodo_srsr_head_anchor_v1 import evaluate
    source_backend()
    evaluate._target_backend_replay_initial_backend = initial_backend
    return evaluate


def authenticate_original(unit, api):
    c = api.c
    seal = c.verify_source_seal()
    require(seal.get("target_used_for_selection") is False, "SOURCE_ONLY_SEAL_REQUIRED")
    seal_path = c.PUBLIC / "SOURCE_SELECTIONS_SEALED.json"
    receipt_path = c.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json")
    receipt = c.read(receipt_path)
    require(receipt.get("status") == "COMPLETE" and receipt.get("unit") == unit,
            "COMPLETE_ORIGINAL_TARGET_RECEIPT_REQUIRED")
    require(receipt.get("target_used_for_selection") is False,
            "ORIGINAL_TARGET_SELECTION_BOUNDARY_REQUIRED")
    require(receipt["source_selection_seal_sha256"] == c.sha(seal_path),
            "ORIGINAL_TARGET_SOURCE_SEAL_BINDING_CHANGED")
    original_path = c.PRIVATE / "evaluations" / unit["name"] / "target.npz"
    require(c.sha(original_path) == receipt["outputs"]["target"]["archive_sha256"],
            "ORIGINAL_TARGET_ARCHIVE_SHA_MISMATCH")
    fit_path = c.PUBLIC / "fits" / (unit["name"] + ".json")
    fit = c.read(fit_path)
    require(fit.get("status") == "COMPLETE" and fit.get("unit") == unit,
            "SOURCE_SELECTED_FIT_REQUIRED")
    require(seal["fit_receipt_sha256"][unit["name"]] == c.sha(fit_path),
            "SOURCE_SELECTED_FIT_NOT_IN_SEAL")
    require(receipt["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
            and receipt["selected_update"] == fit["selected_update"],
            "ORIGINAL_TARGET_SELECTED_CHECKPOINT_BINDING_CHANGED")
    selected_path = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
    require(c.sha(selected_path) == fit["selected_checkpoint_sha256"],
            "SELECTED_CHECKPOINT_SHA_MISMATCH")
    return dict(receipt=receipt, receipt_path=receipt_path, original_path=original_path,
                fit=fit, selected_path=selected_path, seal_sha256=c.sha(seal_path),
                target_receipt_sha256=c.sha(receipt_path))


def replay(unit, api):
    c = api.c
    require(unit in c.units(), "REGISTERED_NEW_UNIT_REQUIRED")
    folder = c.PRIVATE / "target_backend_replay" / unit["name"]
    require(folder.resolve().is_relative_to(c.PRIVATE.resolve()), "PRIVATE_REPLAY_SCOPE_REQUIRED")
    receipt_path, strict_path = folder / "equivalence_receipt.json", folder / "strict.npz"
    with c.process_lock(folder / "replay.lock"):
        binding = authenticate_original(unit, api)
        code_sha = c.sha(Path(__file__))
        if receipt_path.exists():
            previous = c.read(receipt_path)
            require(previous["status"] == "COMPLETE_TARGET_BACKEND_REPLAY"
                    and previous["policy_sha256"] == POLICY_SHA
                    and previous["code_sha256"] == code_sha
                    and previous["original_target_receipt_sha256"] == binding["target_receipt_sha256"]
                    and previous["source_selection_seal_sha256"] == binding["seal_sha256"]
                    and previous["selected_checkpoint_sha256"] == binding["fit"]["selected_checkpoint_sha256"]
                    and c.sha(strict_path) == previous["strict_archive_sha256"],
                    "EXISTING_BACKEND_REPLAY_IDENTITY_CHANGED")
            return previous
        began = time.time()
        before = getattr(api, "_target_backend_replay_initial_backend", backend_flags())
        effective = source_backend()
        original = api.load_archive(binding["original_path"])
        model, fit, model_sha = api.selected_model(unit)
        require(fit == binding["fit"], "SELECTED_FIT_CHANGED_DURING_REPLAY")
        require(model_sha == binding["receipt"]["selected_model_state_sha256"],
                "SELECTED_MODEL_STATE_CHANGED")
        state_before = api.state_hash(model.state_dict())
        require(state_before == model_sha, "RESTORED_SELECTED_MODEL_STATE_MISMATCH")
        source_backend()
        pack = c.load_data(unit["fold"], "test", arm=unit["arm"], include_aux_anchors=False)
        api.cohort_checks(original, pack)
        for key in api.ARCHIVE_FIELDS:
            require(key in original and key in pack, "FIXED_TARGET_PACK_FIELD_MISSING_" + key)
            np.testing.assert_array_equal(np.asarray(original[key]), np.asarray(pack[key]))
        output = api.predict(model, pack, microbatch=8)
        require(backend_flags() == effective, "BACKEND_FLAGS_CHANGED_DURING_PREDICT")
        state_after = api.state_hash(model.state_dict())
        require(state_after == state_before, "SELECTED_WEIGHTS_OR_BUFFERS_UPDATED_DURING_REPLAY")
        comparisons = {key: compare_array(original[key], output[key]) for key in FIELDS}
        for key in ANCHOR_FIELDS:
            require((key in original) == (key in output), "ANCHOR_COMPONENT_SCHEMA_CHANGED_" + key)
            if key in original:
                comparisons[key] = compare_array(original[key], output[key])
        original_components = api.anchor_component_checks(original)
        strict_components = api.anchor_component_checks(output)
        orphan_recovery = None
        if strict_path.exists():
            # Preserve an interrupted, unreceipted attempt before regenerating
            # the independent output. Original target artifacts stay untouched.
            orphan_sha = c.sha(strict_path)
            orphan = folder / ("unreceipted_strict_" + orphan_sha + ".npz")
            if orphan.exists():
                require(c.sha(orphan) == orphan_sha, "REPLAY_ORPHAN_IDENTITY_CONFLICT")
                strict_path.unlink()
            else:
                strict_path.replace(orphan)
            orphan_recovery = dict(preserved_archive=orphan.name, sha256=orphan_sha)
        api.archive_prediction(strict_path, output, pack)
        strict = api.load_archive(strict_path)
        api.cohort_checks(strict, pack)
        for key in comparisons:
            require(compare_array(output[key], strict[key])["bitwise_equal"],
                    "STRICT_ARCHIVE_WRITE_REPLAY_MISMATCH_" + key)
        old_checks, strict_checks = api.Checks(), api.Checks()
        old_metrics, _ = api.independent_score(original, old_checks, unit["name"] + "/original_backend")
        old_checks.compare(old_metrics, binding["receipt"]["outputs"]["target"]["metrics"],
                           "original_target_metrics_recomputed")
        strict_metrics, _ = api.independent_score(strict, strict_checks, unit["name"] + "/source_backend")
        # Recheck the immutable inputs after the complete prediction and score.
        require(c.sha(binding["original_path"]) == binding["receipt"]["outputs"]["target"]["archive_sha256"]
                and c.sha(binding["receipt_path"]) == binding["target_receipt_sha256"]
                and c.sha(binding["selected_path"]) == fit["selected_checkpoint_sha256"],
                "ORIGINAL_ARTIFACT_CHANGED_DURING_BACKEND_REPLAY")
        result = dict(status="COMPLETE_TARGET_BACKEND_REPLAY", unit=unit,
            policy=POLICY, policy_sha256=POLICY_SHA, code_sha256=code_sha,
            preexisting_process_backend=before, effective_backend=effective,
            comparisons=comparisons,
            all_prediction_arrays_bitwise_equal=all(row["bitwise_equal"] for row in comparisons.values()),
            original_target_receipt_sha256=binding["target_receipt_sha256"],
            original_target_archive_sha256=binding["receipt"]["outputs"]["target"]["archive_sha256"],
            source_selection_seal_sha256=binding["seal_sha256"],
            selected_checkpoint_sha256=fit["selected_checkpoint_sha256"], selected_update=fit["selected_update"],
            selected_model_state_sha256=model_sha, model_state_before=state_before, model_state_after=state_after,
            strict_archive_sha256=c.sha(strict_path),
            original_metrics_independently_recomputed=old_metrics,
            strict_metrics_independently_recomputed=strict_metrics,
            original_anchor_components=original_components, strict_anchor_components=strict_components,
            unreceipted_attempt_recovery=orphan_recovery,
            inference_cost=model.last_inference_cost,
            environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                             cuda=torch.version.cuda, GPU=torch.cuda.get_device_name()),
            new_optimizer_updates=0, selected_checkpoint_reselected=False,
            target_used_for_selection=False, original_main_tables_modified=False,
            uniform_scope="same_policy_for_all176_regardless_of_equivalence_or_metric_direction",
            wall_seconds=time.time() - began, unix=time.time())
        c.write(receipt_path, result)
        del model, pack, output, strict, original
        gc.collect()
        torch.cuda.empty_cache()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    arguments = parser.parse_args()
    api = runtime()
    unit = next(row for row in api.c.units() if row["name"] == arguments.name)
    result = replay(unit, api)
    print(json.dumps(dict(status=result["status"], unit=unit,
        all_prediction_arrays_bitwise_equal=result["all_prediction_arrays_bitwise_equal"],
        comparisons=result["comparisons"], new_optimizer_updates=0), indent=2))


if __name__ == "__main__":
    main()
