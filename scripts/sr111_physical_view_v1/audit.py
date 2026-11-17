"""Finite synthetic checks. This script performs zero optimizer updates."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.common_flow_state_encoder_factorial.model import build as original_build
from scripts.self_reference_selection.model import SelfReferenceFlow
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.sr111_physical_view_v1.model import (
    ARMS, EXPECTED_PARAMETERS, FUSION_INITIALIZATION_KEY, SEEDS, build,
)
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original_sr(seed, fusion=False):
    model, _ = original_build("PM16", seed, require_canonical=False)
    model.__class__ = SelfReferenceFlow
    model._forward_pre_hooks.clear()
    model._forward_pre_hooks_with_kwargs.clear()
    model.sr_arm = "FUSE" if fusion else "SR-111"
    model.capture_selection = False
    if fusion:
        with isolated_cpu_seed(_seed(seed, FUSION_INITIALIZATION_KEY)):
            model.fusion = nn.Linear(128, 64)
            nn.init.zeros_(model.fusion.weight)
            nn.init.zeros_(model.fusion.bias)
    return model


def maxabs(left, right):
    return float((left - right).detach().abs().max())


def main():
    torch.set_num_threads(2)
    checks = {}
    models = {}
    initializations = []
    for seed in SEEDS:
        base_hashes = set()
        for arm in ARMS:
            model, metadata = build(arm, seed)
            model.eval()
            total = sum(parameter.numel() for parameter in model.parameters())
            base_hashes.add(metadata["original_PM16_initial_state_sha256"])
            initializations.append(dict(
                arm=arm, seed=seed, parameters=total,
                initial_state_sha256=parameter_hash(model),
                common_PM16_initial_state_sha256=metadata[
                    "original_PM16_initial_state_sha256"],
                parameters_match=total == EXPECTED_PARAMETERS[arm],
                one_frontend_module=sum(
                    module is model.frontend for module in model.modules()) == 1,
                one_local_mixer=sum(
                    module is model.local.mixer for module in model.modules()) == 1))
            if seed == 11:
                models[arm] = model
            else:
                del model
        checks[f"seed{seed}_common_PM16_initialization"] = dict(
            passed=len(base_hashes) == 1)
    checks["parameter_counts"] = dict(passed=all(
        row["parameters_match"] for row in initializations))
    checks["shared_module_registration"] = dict(passed=all(
        row["one_frontend_module"] and row["one_local_mixer"]
        for row in initializations))

    torch.manual_seed(991)
    raw = torch.randn(1, 100, 2, 150, 3)
    reference = torch.randn_like(raw)
    mask = torch.ones(1, 100, 2, 150, dtype=torch.bool)
    mask[:, 5] = False
    mask[..., 20:25] = False
    physical = torch.randn(1, 100, 2, 150, 2)
    inputs = dict(
        raw=raw, reference=reference, point_mask=mask,
        physical_features=physical, physical_mask=mask, return_context=True)
    with torch.no_grad():
        outputs = {arm: model(**inputs) for arm, model in models.items()}
        for first, second in (("O", "R"), ("O", "O_D"),
                              ("F", "F_D"), ("R", "R_D")):
            error = maxabs(outputs[first]["queries"], outputs[second]["queries"])
            checks[f"initial_{first}_{second}_equivalence"] = dict(
                passed=error == 0., max_absolute_difference=error)
        shape = list(outputs["R_D"]["diagnostic"].shape)
        checks["diagnostic_shape"] = dict(passed=shape == [1, 100, 200], shape=shape)
        altered = dict(inputs)
        for field in ("raw", "reference", "physical_features"):
            altered[field] = inputs[field].clone()
            altered[field][:, 40:] = float("nan")
        short = models["R_D"](**inputs, cutoff=40)
        short_altered = models["R_D"](**altered, cutoff=40)
        error = maxabs(short["queries"], short_altered["queries"])
        checks["cutoff40_future_NaN_isolation"] = dict(
            passed=error == 0., max_absolute_difference=error)
        error = maxabs(short["context"]["h"], outputs["R_D"]["context"]["h"][:, :40])
        checks["causal_history_prefix_consistency"] = dict(
            passed=error <= 5e-6, max_absolute_difference=error,
            absolute_tolerance=5e-6,
            note="FP32 matrix length changes can change roundoff")
        old_sr = original_sr(11).eval()
        old_output = old_sr(raw, mask, reference=reference)
        error = maxabs(old_output["queries"], outputs["R"]["queries"])
        checks["zero_adapter_original_SR111_recovery"] = dict(
            passed=error == 0., max_absolute_difference=error)
        old_fuse = original_sr(11, fusion=True).eval()
        old_fuse_output = old_fuse(raw, mask, reference=reference)
        error = maxabs(old_fuse_output["queries"], outputs["F"]["queries"])
        checks["zero_adapter_original_FUSE_recovery"] = dict(
            passed=error == 0., max_absolute_difference=error)
        missing_inputs = dict(inputs)
        missing_inputs["physical_mask"] = torch.zeros_like(mask)
        missing_inputs["physical_features"] = torch.full_like(physical, float("nan"))
        missing_model, _ = build("R", 11)
        missing_model.eval()
        nn.init.normal_(missing_model.physical_adapter.weight)
        missing = missing_model(**missing_inputs)
        error = maxabs(missing["queries"], old_output["queries"])
        checks["zero_support_arbitrary_adapter_recovery"] = dict(
            passed=error == 0., max_absolute_difference=error)
        permutation = torch.randperm(128)
        permuted = missing_model(
            **missing_inputs, query_records=missing_model.query_records[permutation])
        error = maxabs(missing["queries"][:, permutation], permuted["queries"])
        checks["query_order_consistency"] = dict(
            passed=error == 0., max_absolute_difference=error)
        chunks = [missing_model(**missing_inputs, query_records=query)["queries"]
                  for query in missing_model.query_records.split(64)]
        error = maxabs(missing["queries"], torch.cat(chunks, 1))
        checks["query_batching_consistency"] = dict(
            passed=error <= 5e-6, max_absolute_difference=error,
            absolute_tolerance=5e-6)
        all_missing = dict(missing_inputs)
        all_missing["point_mask"] = torch.zeros_like(mask)
        all_missing["raw"] = torch.full_like(raw, float("nan"))
        all_missing["reference"] = torch.full_like(reference, float("nan"))
        empty = missing_model(**all_missing)
        checks["all_missing_NaN_input_finite"] = dict(
            passed=bool(torch.isfinite(empty["queries"]).all()))

        # A deterministic V/A/Ah fixture checks the deployable entry point.
        physical_input = np.zeros((100, 2, 150, 3), dtype=np.float32)
        voltage = np.linspace(3., 4.5, 150, dtype=np.float32)
        charge = np.linspace(0., 2., 150, dtype=np.float32)
        for record in range(100):
            for phase in range(2):
                physical_input[record, phase, :, 0] = (
                    voltage if phase == 0 else voltage[::-1])
                physical_input[record, phase, :, 1] = 1. if phase == 0 else -1.
                physical_input[record, phase, :, 2] = charge * (1. - .001 * record)
        physical_point_mask = np.ones((100, 2, 150), dtype=bool)
        identity_scaler = dict(
            schema="CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1",
            fit_role="source_train_only", mean=[0., 0., 0.], scale=[1., 1., 1.])
        observable_scaler = dict(mean=[0., 0.], std=[1., 1.], fit_role="source_train")
        original_deployment = old_sr.forward_physical(
            physical_input, physical_point_mask, identity_scaler, identity_scaler)
        deployment = models["R"].forward_physical(
            physical_input, physical_point_mask, identity_scaler, identity_scaler,
            physical_scaler=observable_scaler)
        error = maxabs(deployment["queries"], original_deployment["queries"])
        checks["physical_deployment_zero_adapter_original_SR111_recovery"] = dict(
            passed=error == 0., max_absolute_difference=error)
        changed_physical_input = physical_input.copy()
        changed_physical_input[40:] = np.nan
        deployment_short = models["R"].forward_physical(
            physical_input, physical_point_mask, identity_scaler, identity_scaler,
            physical_scaler=observable_scaler, cutoff=40)
        changed_deployment_short = models["R"].forward_physical(
            changed_physical_input, physical_point_mask,
            identity_scaler, identity_scaler, physical_scaler=observable_scaler,
            cutoff=40)
        error = maxabs(deployment_short["queries"], changed_deployment_short["queries"])
        checks["physical_deployment_cutoff40_future_NaN_isolation"] = dict(
            passed=error == 0., max_absolute_difference=error)
        deployment_original_arm = models["O"].forward_physical(
            physical_input, physical_point_mask, identity_scaler, identity_scaler)
        error = maxabs(deployment_original_arm["queries"], original_deployment["queries"])
        checks["original_arm_physical_deployment_needs_no_added_scaler"] = dict(
            passed=error == 0., max_absolute_difference=error)
    del outputs, old_fuse, missing_model
    gc.collect()

    model = models["R_D"]
    model.zero_grad(set_to_none=True)
    result = model(**inputs)
    (result["queries"].square().mean()
     + result["diagnostic"].square().mean()).backward()
    adapter_gradient = float(model.physical_adapter.weight.grad.norm())
    diagnostic_gradient = float(model.diagnostic_head.weight.grad.norm())
    finite = all(bool(torch.isfinite(parameter.grad).all())
                 for parameter in model.parameters() if parameter.grad is not None)
    checks["nonzero_adapter_and_diagnostic_gradient_paths"] = dict(
        passed=finite and adapter_gradient > 0. and diagnostic_gradient > 0.,
        adapter_gradient_norm=adapter_gradient,
        diagnostic_gradient_norm=diagnostic_gradient,
        all_present_gradients_finite=finite)

    old_sr.train()
    models["O"].train()
    torch.manual_seed(3221)
    old_train = old_sr(raw, mask, reference=reference)["queries"]
    torch.manual_seed(3221)
    new_train = models["O"](**inputs)["queries"]
    forward_error = maxabs(old_train, new_train)
    old_train.square().mean().backward()
    new_train.square().mean().backward()
    gradient_error = 0.
    matching_paths = True
    for name, old_parameter in old_sr.named_parameters():
        new_parameter = dict(models["O"].named_parameters())[name]
        matching_paths &= (old_parameter.grad is None) == (new_parameter.grad is None)
        if old_parameter.grad is not None and new_parameter.grad is not None:
            gradient_error = max(gradient_error, maxabs(
                old_parameter.grad, new_parameter.grad))
    checks["original_SR111_training_forward_gradient_recovery"] = dict(
        passed=matching_paths and forward_error == 0. and gradient_error == 0.,
        forward_max_absolute_difference=forward_error,
        gradient_max_absolute_difference=gradient_error,
        gradient_paths_match=matching_paths)

    relative_files = (
        "scripts/sr111_physical_view_v1/model.py",
        "scripts/sr111_physical_view_v1/views.py",
        "scripts/self_reference_selection/model.py",
        "scripts/common_flow_state_encoder_factorial/model.py",
        "scripts/state_dynamics_shared_flow/model.py",
        "scripts/signal_only_4lodo_epo/model.py",
        "src/models/battery_mamba_prefix_future/model.py",
        "scripts/sr111_physical_view_v1/audit.py",
    )
    report = dict(
        status="PASS" if all(value["passed"] for value in checks.values()) else "FAIL",
        scope="finite_synthetic_model_engineering_acceptance",
        real_data_coverage_or_accuracy_test=False,
        environment=dict(
            python=platform.python_version(), torch=str(torch.__version__),
            numpy=__import__("numpy").__version__, system=platform.system(),
            device="cpu", dtype="float32", cpu_threads=torch.get_num_threads()),
        code_sha256={name: file_sha(ROOT / name) for name in relative_files},
        initializations=initializations, checks=checks,
        optimizer_constructed=False, successful_optimizer_updates=0,
        labels_read=False, source_battery_arrays_read=False,
        target_battery_arrays_read=False,
        prior_engineering_attempts=dict(
            import_failures=2,
            import_failure_cause="parent working directory src package shadowed isolated namespace",
            corrected_by="run from isolated working directory",
            failed_optimizer_updates=0),
        limitations=[
            "Synthetic checks do not certify physical units or source coverage.",
            "Prefix checks do not certify upstream static phase mask provenance.",
            "No statistical prediction conclusion follows from these checks.",
        ])
    output = ROOT / "research/sr111_physical_view_v1/report/MODEL_ACCEPTANCE.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(status=report["status"], checks=len(checks),
                          successful_optimizer_updates=0)))
    return 0 if report["status"] == "PASS" else 1


def source_training_acceptance():
    """Six fixed-source objective/gradient checks with zero optimizer updates."""
    from . import common as c
    from . import io
    from .losses import microbatch_objective

    torch.set_num_threads(2)
    pack = io.load_data("MATR", "train")
    eligible = [index for index in range(len(pack["ids"]))
                if pack["physical_mask"][index].any()
                and pack["diagnostic_mask"][index].any()]
    eligible.sort(key=lambda index: hashlib.sha256(
        ("sr111_physical_source_objective_acceptance_v1/" + str(pack["ids"][index])).encode()
    ).hexdigest())
    if len(eligible) < 2:
        raise RuntimeError("SOURCE_OBJECTIVE_ACCEPTANCE_NEEDS_TWO_SUPPORTED_CELLS")
    selected = np.asarray(eligible[:2], dtype=np.int64)
    inputs = io.inputs(pack, selected, "cpu")
    target = pack["target_encoded"][selected][:, c.QUERY - 1]
    future_mask = pack["loss_mask"][selected][:, c.QUERY - 1]
    anchor_mask = pack["anchor_capacity_state"][selected] == 1
    auxiliary_mask = pack["capacity_state"][selected, 39] == 1
    diagnostic_mask = pack["diagnostic_mask"][selected]
    diagnostic_denominator = int(diagnostic_mask.reshape(2, -1).any(-1).sum())

    def objective(network):
        return microbatch_objective(
            network, inputs,
            torch.as_tensor(np.where(future_mask, target, 0.)), torch.as_tensor(future_mask),
            torch.as_tensor(np.where(anchor_mask, pack["anchor_label_encoded"][selected], 0.)),
            torch.as_tensor(anchor_mask), int(future_mask.sum()), int(anchor_mask.sum()), 40,
            torch.as_tensor(np.where(auxiliary_mask, pack["target_encoded"][selected, 39], 0.)),
            torch.as_tensor(auxiliary_mask), int(auxiliary_mask.sum()),
            torch.as_tensor(pack["diagnostic_target"][selected]),
            torch.as_tensor(diagnostic_mask), diagnostic_denominator)

    records = []
    for arm in ARMS:
        network, _ = build(arm, 11)
        network.train()
        torch.manual_seed(60411)
        loss, components = objective(network)
        loss.backward()
        gradients = [parameter.grad for parameter in network.parameters()
                     if parameter.grad is not None]
        finite = bool(torch.isfinite(loss)) and all(
            bool(torch.isfinite(gradient).all()) for gradient in gradients)
        records.append(dict(
            arm=arm, seed=11, passed=finite, loss=float(loss.detach()),
            components={name: float(value.detach()) for name, value in components.items()},
            parameters_with_gradient=len(gradients),
            diagnostic_supervision_applied=network.has_diagnostic_head))
        del network, loss, components
        gc.collect()

    fusion, _ = build("F", 11)
    fusion.train()
    with torch.no_grad():
        torch.manual_seed(9421)
        fusion.fusion.weight.normal_(std=.01)
    torch.manual_seed(60411)
    loss, _ = objective(fusion)
    loss.backward()
    adapter_gradient = float(fusion.physical_adapter.weight.grad.norm())
    fusion_path_passed = np.isfinite(adapter_gradient) and adapter_gradient > 0.
    del fusion, loss
    gc.collect()

    causal, _ = build("R_D", 11)
    causal.eval()
    with torch.no_grad():
        torch.manual_seed(9422)
        causal.physical_adapter.weight.normal_(std=.01)
        baseline = causal(**inputs, return_context=True)["context"]["h"]
        prefix_checks = []
        for count in (20, 50, 90):
            changed = {name: value.clone() for name, value in inputs.items()}
            for name in ("raw", "reference", "physical_features"):
                changed[name][:, count:] = torch.randn_like(changed[name][:, count:]) * 25.
            altered = causal(**changed, return_context=True)["context"]["h"]
            error = maxabs(baseline[:, :count], altered[:, :count])
            prefix_checks.append(dict(
                record=count, max_absolute_difference=error, passed=error <= 1e-6))
    checks_passed = (all(row["passed"] for row in records) and fusion_path_passed
                     and all(row["passed"] for row in prefix_checks))
    report = dict(
        status="PASS" if checks_passed else "FAIL", scope="fixed_source_engineering_only",
        source_fold="MATR", source_role="train", cells=2,
        selection="first_two_ID_hashes_among_physically_and_diagnostically_supported_source_cells",
        selected_ID_order_sha256=hashlib.sha256(
            "\n".join(pack["ids"][selected].astype(str)).encode()).hexdigest(),
        source_archive_sha256=c.sha(c.PRIVATE / "data/MATR/train.npz"),
        six_arm_objective_checks=records,
        nonzero_fusion_weight_adapter_gradient_norm=adapter_gradient,
        nonzero_fusion_weight_adapter_gradient_path_passed=bool(fusion_path_passed),
        nonzero_adapter_causal_prefix_checks=prefix_checks,
        manual_parameter_perturbations="discarded_F_fusion_and_R_D_adapter_only;no_optimizer",
        code_sha256={name: file_sha(ROOT / name) for name in (
            "scripts/sr111_physical_view_v1/audit.py",
            "scripts/sr111_physical_view_v1/model.py",
            "scripts/sr111_physical_view_v1/losses.py",
            "scripts/sr111_physical_view_v1/train.py")},
        optimizer_constructed=False, successful_optimizer_updates=0,
        target_data_or_labels_read=False, formal_training_started=False)
    c.write(c.REPORT / "SOURCE_TRAINING_OBJECTIVE_ACCEPTANCE.json", report)
    print(json.dumps(dict(source_acceptance=report["status"], successful_optimizer_updates=0)))
    return 0 if checks_passed else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source-smoke", action="store_true")
    arguments = parser.parse_args()
    result = main()
    if arguments.source_smoke:
        result = max(result, source_training_acceptance())
    raise SystemExit(result)
