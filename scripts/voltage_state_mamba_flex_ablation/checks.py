"""Independent CPU checks for exact parent initialization and voltage routing.

Actual parent/new model classes are exercised with the existing controlled
causal toy backbone. No data, optimizer, checkpoint or formal training is used.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..voltage_state_mamba.checks import ToyBase, data
from ..voltage_state_mamba.model import VoltageStateMamba
from ..voltage_state_mamba.voltage import prepare_voltage_view
from ..voltage_state_mamba_followup.model import FollowupMamba
from .model import FlexAblationMamba


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "research" / "voltage_state_mamba_flex_ablation_v1" / "MODEL_CHECKS.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parameter_identity(parent, candidate, *, exclude_free_basis=False):
    expected, actual = parent.state_dict(), candidate.state_dict()
    if exclude_free_basis:
        actual = {key:value for key,value in actual.items() if not key.startswith("free_basis.")}
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    differences = [key for key in expected if key in actual and not torch.equal(expected[key], actual[key])]
    return dict(passed=not missing and not extra and not differences, tensors=len(expected),
                missing=sorted(missing), extra=sorted(extra), differences=differences)


def output_identity(parent, candidate, keys):
    errors = {key:float((parent[key]-candidate[key]).abs().max()) for key in keys}
    return dict(passed=all(torch.equal(parent[key],candidate[key]) for key in keys), max_abs=errors)


def run():
    began = time.time()
    torch.set_num_threads(2)
    torch.manual_seed(41731)
    base = ToyBase().eval().requires_grad_(False)
    physical, mask, local, valid = data()
    geometry = prepare_voltage_view(physical, mask, mode="train_blocks")
    checks = {}
    common_keys = ("anchor", "queries", "state", "historical_health", "forecast_state", "forecast_trend", "regularity")
    for seed in (2024, 3407):
        parent = FollowupMamba(base, "FlexibleQuery", seed).eval()
        no_voltage = FlexAblationMamba(base, "FlexNoVoltage", seed).eval()
        free_voltage = FlexAblationMamba(base, "FlexFreeVoltage", seed).eval()
        old_free = VoltageStateMamba(base, "FreeVoltage", seed).eval()
        with torch.no_grad():
            original = parent(local, valid, geometry, 100, voltage=True)
            no_output = no_voltage(local, valid, geometry, 100, voltage=True)
            free_output = free_voltage(local, valid, geometry, 100, voltage=True)
            old_free_output = old_free(local, valid, geometry, 100, voltage=True)
        no_parameters = parameter_identity(parent, no_voltage)
        free_parameters = parameter_identity(parent, free_voltage, exclude_free_basis=True)
        no_identity = output_identity(original, no_output, (*common_keys, "voltage"))
        free_identity = output_identity(original, free_output, common_keys)
        free_basis_identity = parameter_identity(old_free.free_basis, free_voltage.free_basis)
        free_v_error = float((old_free_output["voltage"]-free_output["voltage"]).abs().max())
        count_parent = sum(parameter.numel() for parameter in parent.parameters())
        count_no = sum(parameter.numel() for parameter in no_voltage.parameters())
        count_free = sum(parameter.numel() for parameter in free_voltage.parameters())
        checks[f"seed{seed}_identical_parent_state_and_predictions"] = dict(
            passed=no_parameters["passed"] and free_parameters["passed"] and no_identity["passed"] and free_identity["passed"],
            NoVoltage_parameters=no_parameters, FreeVoltage_common_parameters=free_parameters,
            NoVoltage_outputs=no_identity, FreeVoltage_common_outputs=free_identity)
        checks[f"seed{seed}_original_free_voltage_initialization"] = dict(
            passed=free_basis_identity["passed"] and free_v_error ==0.,
            basis_parameter_identity=free_basis_identity, voltage_max_abs=free_v_error,
            formula="inherited VoltageStateMamba.free_voltage with identical historical free_basis")
        checks[f"seed{seed}_parameter_budget"] = dict(
            passed=count_no==count_parent and count_free-count_parent==198,
            parent_total=count_parent, NoVoltage_total=count_no, FreeVoltage_total=count_free,
            additional_free_parameters=count_free-count_parent,
            note="totals use controlled toy backbone; exact +198 delta applies to the real backbone")

        free_voltage.zero_grad(set_to_none=True)
        output = free_voltage(local, valid, geometry, 100, voltage=True)
        supported = geometry["voltage_loss_mask"]
        reconstruction = (output["voltage"][supported]-geometry["voltage_target"][supported]).square().mean()
        future = (output["queries"]-.1).square().mean()
        grad_state = torch.autograd.grad(reconstruction,output["state"],retain_graph=True)[0]
        grad_future = torch.autograd.grad(future,output["state"],retain_graph=True)[0]
        reconstruction.backward()
        basis_gradients = {name:dict(connected=parameter.grad is not None,
                                   finite=bool(torch.isfinite(parameter.grad).all()) if parameter.grad is not None else False,
                                   norm=float(parameter.grad.norm()) if parameter.grad is not None else None,
                                   scalars=parameter.numel(),
                                   nonzero_scalars=int(torch.count_nonzero(parameter.grad)) if parameter.grad is not None else 0)
                           for name,parameter in free_voltage.free_basis.named_parameters()}
        checks[f"seed{seed}_free_voltage_supervision_gradient_paths"] = dict(
            passed=bool(torch.isfinite(grad_state).all()) and float(grad_state.norm())>0
                   and bool(torch.isfinite(grad_future).all()) and float(grad_future.norm())>0
                   and all(item["connected"] and item["finite"] and item["norm"]>0 for item in basis_gradients.values()),
            voltage_to_shared_state_norm=float(grad_state.norm()), future_to_shared_state_norm=float(grad_future.norm()),
            free_basis_gradients=basis_gradients)
        # NoVoltage retains its predicted-state routes even though its runner
        # omits voltage loss. Only future supervision is backpropagated here.
        no_voltage.zero_grad(set_to_none=True)
        output = no_voltage(local,valid,geometry,100,voltage=False)
        future_loss = (output["queries"]-.1).square().mean()
        future_loss.backward()
        slow = no_voltage.slow.weight.grad
        head_gradients = [parameter.grad for parameter in no_voltage.rollout.parameters()]
        checks[f"seed{seed}_NoVoltage_future_gradients"] = dict(
            passed=slow is not None and bool(torch.isfinite(slow).all()) and float(slow.norm())>0
                   and all(value is not None and torch.isfinite(value).all() and value.norm()>0 for value in head_gradients),
            shared_slow_norm=float(slow.norm()), flexible_head_gradient_norms=[float(value.norm()) for value in head_gradients],
            voltage_loss_evaluated=False)

        # Replacing a voltage readout cannot change the registered query/anchor
        # computation at any auxiliary cutoff.
        errors = {}
        with torch.no_grad():
            for cutoff in (40,60,80,100):
                first = parent(local,valid,geometry,cutoff)
                second = free_voltage(local,valid,geometry,cutoff)
                errors[str(cutoff)] = max(float((first[key]-second[key]).abs().max()) for key in ("anchor","queries"))
        checks[f"seed{seed}_all_cutoffs_parent_prediction_identity"] = dict(passed=max(errors.values())==0.,max_abs=errors)

    return dict(status="PASS" if all(item["passed"] for item in checks.values()) else "FAIL",
        checks=checks, optimizer_constructions=0, optimizer_updates=0, source_reads=0,target_reads=0,checkpoint_reads=0,
        backbone="controlled causal toy; actual frozen parent/new models, voltage formulas and readouts",
        code_sha256=dict(checks=sha(__file__), model=sha(Path(__file__).with_name("model.py")),
                         parent_model=sha(Path(__file__).parents[1]/"voltage_state_mamba_followup/model.py"),
                         original_model=sha(Path(__file__).parents[1]/"voltage_state_mamba/model.py"),
                         original_voltage=sha(Path(__file__).parents[1]/"voltage_state_mamba/voltage.py")),
        environment=dict(torch=str(torch.__version__),numpy=np.__version__,device="CPU"),wall_seconds=time.time()-began)


def main():
    receipt = run()
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt),flush=True)
    if receipt["status"]!="PASS":
        raise AssertionError("Flexible voltage ablation model checks failed")


if __name__=="__main__":
    main()
