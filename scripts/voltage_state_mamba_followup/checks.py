"""CPU checks of matched common initialization and flexible-head paths.

The actual old/new wrappers and voltage primitives are imported. The history
backbone is the existing controlled causal toy. No optimizer or data is read.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..voltage_state_mamba.checks import ToyBase, data
from ..voltage_state_mamba.model import StateRollout, VoltageStateMamba
from ..voltage_state_mamba.voltage import prepare_voltage_view
from .model import FlexibleReadout, FollowupMamba


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "research" / "voltage_state_mamba_followup_v1" / "MODEL_CHECKS.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_identity(first, second, *, exclude_rollout=False):
    a, b = first.state_dict(), second.state_dict()
    if exclude_rollout:
        a = {key:value for key,value in a.items() if not key.startswith("rollout.")}
        b = {key:value for key,value in b.items() if not key.startswith("rollout.")}
    same_names = set(a) == set(b)
    mismatches = [key for key in a if key not in b or not torch.equal(a[key],b[key])]
    return dict(passed=same_names and not mismatches, tensors=len(a), mismatches=mismatches)


def output_identity(first, second, keys):
    errors = {key:float((first[key]-second[key]).abs().max()) for key in keys}
    return dict(passed=all(torch.equal(first[key],second[key]) for key in keys), max_abs=errors)


def controlled_readout(direction, final_weight=1.):
    head = FlexibleReadout().double().eval()
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
        # known has 17 coordinates. The first time feature is elapsed/5.
        head.readout[0].weight[0,17] = direction
        head.readout[2].weight[0,0] = 1.
        head.readout[4].weight[0,0] = final_weight
    return head


def run():
    began = time.time()
    torch.set_num_threads(2)
    torch.manual_seed(98171)
    base = ToyBase().eval().requires_grad_(False)
    physical, mask, local, valid = data()
    geometry = prepare_voltage_view(physical,mask,mode="train_blocks")
    result = {}
    for seed in (2024,3407):
        original = VoltageStateMamba(base,"Shared",seed).eval()
        no_voltage = FollowupMamba(base,"NoVoltage",seed).eval()
        flexible = FollowupMamba(base,"FlexibleQuery",seed).eval()
        names = tensor_identity(original,no_voltage)
        shared_names = tensor_identity(original,flexible,exclude_rollout=True)
        with torch.no_grad():
            first = original(local,valid,geometry,100,voltage=True)
            second = no_voltage(local,valid,geometry,100,voltage=True)
            third = flexible(local,valid,geometry,100,voltage=True)
        original_keys = [key for key,value in first.items() if isinstance(value,torch.Tensor)]
        outputs = output_identity(first,second,original_keys)
        common_outputs = output_identity(first,third,(
            "anchor","state","historical_health","forecast_state","forecast_trend","voltage","regularity"))
        no_constraints = all(third[key] is None for key in ("future_health","future_hazard","future_state","deviation"))
        trainable = all(parameter.requires_grad for parameter in no_voltage.parameters())
        result[f"seed{seed}_NoVoltage_matches_Shared"] = dict(
            passed=names["passed"] and outputs["passed"] and trainable,
            parameters_and_buffers=names, output_and_state=outputs, all_copied_parameters_trainable=trainable)
        result[f"seed{seed}_Flexible_common_identity"] = dict(
            passed=shared_names["passed"] and common_outputs["passed"] and no_constraints,
            parameters_and_buffers_excluding_rollout=shared_names, common_output_and_state=common_outputs,
            incompatible_dynamics_diagnostics_are_None=no_constraints)

    original_count = sum(parameter.numel() for parameter in StateRollout().parameters())
    flexible_count = sum(parameter.numel() for parameter in FlexibleReadout().parameters())
    result["head_parameter_budget"] = dict(passed=original_count ==1591 and flexible_count ==1584,
        original_rollout=original_count, flexible_readout=flexible_count,
        difference=flexible_count-original_count,
        relative_difference=(flexible_count-original_count)/original_count,
        exact_parameter_match=False, final_layer_has_bias=False)

    head = FlexibleReadout().double()
    s = torch.tensor([.91,.84,.96],dtype=torch.float64)
    state = torch.randn((3,6),dtype=torch.float64)*.5
    trend = torch.randn((3,6),dtype=torch.float64)*.2
    reference = torch.randn((3,4),dtype=torch.float64)*.3
    elapsed = torch.tensor([0.,.001,.04,.13,.7,1.5,3.,4.9],dtype=torch.float64)
    output = head(s,state,trend,reference,elapsed)
    anchor_error = float((output["native"][:,0]-s).abs().max())
    result["zero_elapsed_exact_anchor"] = dict(passed=torch.equal(output["native"][:,0],s),max_abs=anchor_error)
    loss = (output["native"]-torch.linspace(.8,.6,len(elapsed),dtype=torch.float64)[None]).square().mean()
    loss.backward()
    gradients = {name:dict(connected=parameter.grad is not None,
                         finite=bool(torch.isfinite(parameter.grad).all()) if parameter.grad is not None else False,
                         norm=float(parameter.grad.norm()) if parameter.grad is not None else None,
                         scalars=parameter.numel(),
                         nonzero_scalars=int(torch.count_nonzero(parameter.grad)) if parameter.grad is not None else 0)
                 for name,parameter in head.named_parameters()}
    result["all_flexible_head_parameters_have_gradients"] = dict(
        passed=all(item["connected"] and item["finite"] and item["nonzero_scalars"]==item["scalars"]
                   for item in gradients.values()), parameters=gradients)

    with torch.no_grad():
        rising = controlled_readout(1.)(s,state,trend,reference,elapsed)["native"]
        falling = controlled_readout(-1.)(s,state,trend,reference,elapsed)["native"]
        unbounded_up = controlled_readout(1.,1000.)(s,state,trend,reference,elapsed)["native"]
        unbounded_down = controlled_readout(1.,-1000.)(s,state,trend,reference,elapsed)["native"]
    increases = bool((rising.diff(dim=1)>0).all())
    decreases = bool((falling.diff(dim=1)<0).all())
    result["controlled_future_can_rise_or_fall"] = dict(
        passed=increases and decreases,rising_is_strictly_increasing=increases,
        falling_is_strictly_decreasing=decreases,
        rising_last_change=float((rising[:,-1]-s).mean()),falling_last_change=float((falling[:,-1]-s).mean()))
    result["no_hidden_future_output_range_bound"] = dict(
        passed=bool((unbounded_up[:,-1]>1.15).all()) and bool((unbounded_down[:,-1]<0).all()),
        controlled_maximum=float(unbounded_up.max()),controlled_minimum=float(unbounded_down.min()),
        scope="temporary controlled weights only; no prediction-quality claim")

    return dict(status="PASS" if all(item["passed"] for item in result.values()) else "FAIL",
        checks=result, optimizer_constructions=0,optimizer_updates=0,source_reads=0,target_reads=0,checkpoint_reads=0,
        backbone="controlled causal toy; actual original/followup models and voltage reconstruction",
        code_sha256=dict(checks=sha(__file__),model=sha(Path(__file__).with_name("model.py")),
                         original_model=sha(Path(__file__).parents[1]/"voltage_state_mamba/model.py"),
                         original_voltage=sha(Path(__file__).parents[1]/"voltage_state_mamba/voltage.py")),
        environment=dict(torch=str(torch.__version__),numpy=np.__version__,device="CPU"),
        wall_seconds=time.time()-began)


def main():
    receipt = run()
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt),flush=True)
    if receipt["status"]!="PASS":
        raise AssertionError("Followup model checks failed")


if __name__=="__main__":
    main()
