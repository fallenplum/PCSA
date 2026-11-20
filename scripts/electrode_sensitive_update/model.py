"""Three explicitly named electrode coordinates with matched update controls.

The three observation coordinates are log(Cp), log(Cn), log(L), each relative
to the battery's allowed early reference. They are conditional on the chosen
OCP prior and observation fit. This wrapper does not identify physical truth.
First-20 references are calibration context. Explicit writes start at record21.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch import nn

from ..voltage_state_mamba_followup.model import FollowupMamba


ARMS = ("ElectrodeOrdinary", "ElectrodeSensitive", "ElectrodeFree")
STATE_NAMES = ("relative_log_Cp", "relative_log_Cn", "relative_log_L")
REFERENCE_RECORDS = 20


def matrix_affine_scan(transition, forcing):
    """Inclusive prefix scan of z[k]=M[k]z[k-1]+b[k], starting at zero.

    Matrix composition preserves the original Cp/Cn/L coordinate axes. The
    doubling algorithm uses ceil(log2(records)) parallel composition stages.
    """
    if transition.shape != (*forcing.shape, forcing.shape[-1]):
        raise ValueError("Expected transition[B,K,3,3] and forcing[B,K,3]")
    stride = 1
    accumulated_matrix, accumulated_vector = transition, forcing
    while stride < forcing.shape[1]:
        previous_matrix, previous_vector = accumulated_matrix, accumulated_vector
        composed_matrix = previous_matrix[:, stride:] @ previous_matrix[:, :-stride]
        composed_vector = previous_vector[:, stride:] + (
            previous_matrix[:, stride:] @ previous_vector[:, :-stride, :, None]
        ).squeeze(-1)
        accumulated_matrix = torch.cat((previous_matrix[:, :stride], composed_matrix), dim=1)
        accumulated_vector = torch.cat((previous_vector[:, :stride], composed_vector), dim=1)
        stride *= 2
    return accumulated_vector


class ElectrodeMamba(FollowupMamba):
    """Keep FlexibleQuery, its Mamba/anchor and voltage objective unchanged.

    Ordinary writes each valid observation directly. The matched Sensitive and
    Free arms share A(e,G), a full 3x3 factor with 117 learned parameters.
    K=AA^T/(1+||A||_F^2). Free writes K; Sensitive writes G_root K G_root^T.
    G_root is the certified symmetric positive-semidefinite square root of G.
    A is an internal gain factor, not an additional physical state rotation.
    """

    def __init__(self, base, arm, seed):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(base, "FlexibleQuery", seed)
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 39173)
            self.electrode_projection = nn.Linear(3, 64, bias=False)
            nn.init.zeros_(self.electrode_projection.weight)
            if arm != "ElectrodeOrdinary":
                self.electrode_gate = nn.Linear(12, 9)
                nn.init.zeros_(self.electrode_gate.weight)
                with torch.no_grad():
                    self.electrode_gate.bias.copy_(torch.eye(3).reshape(-1))

    def observe_electrodes(self, geometry, record_valid, cutoff, *, dtype, device):
        if cutoff not in (40, 60, 80, 100):
            raise ValueError("Registered cutoff required")
        observed = geometry["electrode_state"][:, :cutoff].to(device=device, dtype=dtype)
        gain = geometry["electrode_gain"][:, :cutoff].to(device=device, dtype=dtype)
        available = geometry["electrode_valid"][:, :cutoff].to(device=device, dtype=torch.bool)
        if (observed.shape != (*record_valid[:, :cutoff].shape, 3)
                or gain.shape != (*observed.shape, 3) or available.shape != observed.shape[:2]):
            raise ValueError("Electrode observation/gain/support shapes differ")
        writes = (available & record_valid[:, :cutoff].bool()
                  & (torch.arange(cutoff, device=device)[None] >= REFERENCE_RECORDS))
        observed = torch.where(writes[..., None], observed, 0.)
        gain = torch.where(writes[..., None, None], gain, 0.)
        if not torch.isfinite(observed).all() or not torch.isfinite(gain).all():
            raise ValueError("A supported electrode observation or gain is nonfinite")
        eye = torch.eye(3, device=device, dtype=dtype).expand(*observed.shape[:2], -1, -1)
        if self.arm == "ElectrodeOrdinary":
            kernel = eye
        else:
            inputs = torch.cat((observed, gain.flatten(-2)), dim=-1)
            factor = self.electrode_gate(inputs).reshape(*observed.shape[:2], 3, 3)
            denominator = 1 + factor.square().sum(dim=(-2, -1), keepdim=True)
            kernel = (factor @ factor.transpose(-1, -2)) / denominator
            if self.arm == "ElectrodeSensitive":
                root = geometry["electrode_gain_root"][:, :cutoff].to(device=device, dtype=dtype)
                if root.shape != gain.shape:
                    raise ValueError("Electrode gain square root has the wrong shape")
                root = torch.where(writes[..., None, None], root, 0.)
                if not torch.isfinite(root).all():
                    raise ValueError("A supported electrode gain root is nonfinite")
                kernel = root @ kernel @ root.transpose(-1, -2)
        kernel = torch.where(writes[..., None, None], kernel, 0.)
        transition = eye - kernel
        forcing = (kernel @ observed[..., None]).squeeze(-1)
        states = matrix_affine_scan(transition, forcing)
        # Parallel regrouping can otherwise produce a few FP32 ulps at an
        # identity step. Explicitly carry the last actual write so unavailable
        # records retain exactly the same state value and gradient path.
        positions = torch.arange(cutoff, device=device)[None].expand_as(writes)
        last_write = torch.where(writes, positions, -1).cummax(dim=1).values
        carried = states.gather(1, last_write.clamp_min(0)[..., None].expand(-1, -1, 3))
        states = torch.where((last_write >= 0)[..., None], carried, 0.)
        return states, kernel, writes

    def forward(self, local, valid, geometry, cutoff, *, voltage=False, change=None):
        if cutoff not in (40, 60, 80, 100) or local.shape[1] < cutoff:
            raise ValueError("Registered cutoff required")
        states, gains, writes = self.observe_electrodes(
            geometry, valid, cutoff, dtype=local.dtype, device=local.device)
        augmented = local[:, :cutoff] + self.electrode_projection(states)
        result = super().forward(augmented, valid[:, :cutoff], geometry, cutoff,
                                 voltage=voltage, change=change)
        result.update(electrode_history=states, electrode_update_gain=gains, electrode_write_mask=writes,
                      electrode_last=states[:, -1])
        return result


def _state_identity(parent, model):
    first, second = parent.state_dict(), model.state_dict()
    second = {key:value for key,value in second.items()
              if not key.startswith("electrode_projection.") and not key.startswith("electrode_gate.")}
    return set(first) == set(second) and all(torch.equal(value, second[key]) for key,value in first.items())


def self_check():
    from ..voltage_state_mamba.checks import ToyBase, data
    from ..voltage_state_mamba.voltage import prepare_voltage_view

    began = time.time()
    torch.set_num_threads(2)
    torch.manual_seed(44731)
    base = ToyBase().eval().requires_grad_(False)
    physical, point_mask, local, valid = data()
    geometry = prepare_voltage_view(physical, point_mask, mode="train_blocks")
    observation = .08 * torch.randn((2, 100, 3))
    random = torch.randn((2, 100, 3, 3))
    positive = random @ random.transpose(-1, -2)
    gain = .8 * positive / (1 + positive.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None])
    eigenvalues, eigenvectors = torch.linalg.eigh(gain.double())
    root = (eigenvectors @ torch.diag_embed(eigenvalues.clamp_min(0).sqrt())
            @ eigenvectors.transpose(-1,-2)).float()
    available = torch.ones((2,100), dtype=torch.bool)
    available[:,42:45] = False
    valid[:,70] = False
    geometry.update(electrode_state=observation, electrode_gain=gain,
                    electrode_gain_root=root, electrode_valid=available)
    outcomes = {}
    parent_keys = ("queries", "anchor", "historical_health", "state", "forecast_state", "forecast_trend", "regularity", "voltage")
    for seed in (2024,3407):
        parent = FollowupMamba(base,"FlexibleQuery",seed).eval()
        models = {arm:ElectrodeMamba(base,arm,seed).eval() for arm in ARMS}
        with torch.no_grad():
            expected = parent(local,valid,geometry,100,voltage=True)
            initial = {arm:model(local,valid,geometry,100,voltage=True) for arm,model in models.items()}
        errors = {arm:max(float((result[key]-expected[key]).abs().max()) for key in parent_keys)
                  for arm,result in initial.items()}
        identity = {arm:_state_identity(parent,model) for arm,model in models.items()}
        counts = {arm:sum(parameter.numel() for parameter in model.parameters()) for arm,model in models.items()}
        parent_count = sum(parameter.numel() for parameter in parent.parameters())
        shared_parameters = models["ElectrodeSensitive"].state_dict()
        same_parameters = set(shared_parameters)==set(models["ElectrodeFree"].state_dict()) and all(
            torch.equal(value,models["ElectrodeFree"].state_dict()[key]) for key,value in shared_parameters.items())
        outcomes[f"seed{seed}_initial_identity_and_parameter_budget"] = dict(
            passed=all(value==0. for value in errors.values()) and all(identity.values()) and same_parameters
                   and counts["ElectrodeOrdinary"]-parent_count==192
                   and counts["ElectrodeSensitive"]-parent_count==309
                   and counts["ElectrodeSensitive"]==counts["ElectrodeFree"],
            forward_max_abs=errors, inherited_parameters_identical=identity,
            Sensitive_Free_all_initial_parameters_identical=same_parameters,
            parent_parameters=parent_count, parameters=counts,
            expected_additions=dict(projection=192,full_matrix_gate=117))

        for arm,model in models.items():
            states = initial[arm]["electrode_history"]
            first20 = float(states[:,:20].abs().max())
            missing_error = float((states[:,42:45]-states[:,41:42]).abs().max())
            local_invalid_error = float((states[:,70]-states[:,69]).abs().max())
            full_kernel = initial[arm]["electrode_update_gain"]
            transition = torch.eye(3)[None,None] - full_kernel
            values = torch.where(initial[arm]["electrode_write_mask"][...,None], observation, 0.)
            forcing = (full_kernel @ values[...,None]).squeeze(-1)
            # Independent scalar-time recurrence in FP64 from the actual kernels.
            state = torch.zeros((2,3),dtype=torch.float64)
            sequential = []
            for index in range(100):
                state = (transition[:,index].double() @ state[...,None]).squeeze(-1)+forcing[:,index].double()
                sequential.append(state)
            sequential = torch.stack(sequential,dim=1)
            sequential_error = float((states.double()-sequential).abs().max())
            spectrum = torch.linalg.eigvalsh(full_kernel.double())
            outcomes[f"seed{seed}_{arm}_scan_and_support"] = dict(
                passed=first20==0. and missing_error==0. and local_invalid_error==0.
                       and sequential_error<2e-7 and float(spectrum.min())>=-1e-7 and float(spectrum.max())<=1+1e-7,
                first20_max_abs=first20,missing_hold_max_abs=missing_error,
                original_invalid_hold_max_abs=local_invalid_error,scan_vs_FP64_sequential_max_abs=sequential_error,
                gain_eigenvalue_min=float(spectrum.min()),gain_eigenvalue_max=float(spectrum.max()))

        with torch.no_grad():
            unit_geometry=dict(geometry,electrode_gain=torch.eye(3)[None,None].expand(2,100,3,3),
                               electrode_gain_root=torch.eye(3)[None,None].expand(2,100,3,3))
            zero_geometry=dict(geometry,electrode_gain=torch.zeros_like(gain),electrode_gain_root=torch.zeros_like(root))
            sensitive=models["ElectrodeSensitive"](local,valid,unit_geometry,100)
            free=models["ElectrodeFree"](local,valid,unit_geometry,100)
            zero=models["ElectrodeSensitive"](local,valid,zero_geometry,100)
        unit_error=float((sensitive["electrode_history"]-free["electrode_history"]).abs().max())
        zero_error=float(zero["electrode_history"].abs().max())
        outcomes[f"seed{seed}_information_matrix_limits"] = dict(
            passed=unit_error==0. and zero_error==0.,G_identity_Sensitive_Free_max_abs=unit_error,
            G_zero_sensitive_state_max_abs=zero_error)

        for arm in ("ElectrodeSensitive","ElectrodeFree"):
            model=models[arm]
            model.zero_grad(set_to_none=True)
            output=model(local,valid,geometry,100)
            (output["queries"]-.1).square().mean().backward()
            first_gate=max(float(parameter.grad.abs().max()) for parameter in model.electrode_gate.parameters())
            projection_gradient=float(model.electrode_projection.weight.grad.norm())
            # This is an explicit temporary mathematical intervention, not an
            # optimizer step or a checkpoint to be used in formal training.
            with torch.no_grad():
                model.electrode_projection.weight.copy_(.02*torch.randn_like(model.electrode_projection.weight))
            model.zero_grad(set_to_none=True)
            output=model(local,valid,geometry,100,voltage=True)
            support=geometry["voltage_loss_mask"]
            loss=(output["queries"]-.1).square().mean()+.1*(
                output["voltage"][support]-geometry["voltage_target"][support]).square().mean()
            loss.backward()
            gradients={name:dict(norm=float(parameter.grad.norm()),finite=bool(torch.isfinite(parameter.grad).all()),
                                 nonzero_scalars=int(torch.count_nonzero(parameter.grad)),scalars=parameter.numel())
                       for name,parameter in model.electrode_gate.named_parameters()}
            outcomes[f"seed{seed}_{arm}_gradient_activation"] = dict(
                passed=first_gate==0. and projection_gradient>0.
                       and all(item["finite"] and item["norm"]>0. for item in gradients.values()),
                registered_zero_projection_gate_gradient_max_abs=first_gate,
                zero_projection_weight_gradient_norm=projection_gradient,
                temporary_nonzero_projection_gate_gradients=gradients,optimizer_updates=0)

        cutoff_errors={}
        for cutoff in (40,60,80,100):
            altered_local=local.clone()
            altered_local[:,cutoff:]=torch.nan
            altered=dict(geometry)
            for key in ("electrode_state","electrode_gain","electrode_gain_root"):
                altered[key]=geometry[key].clone()
                altered[key][:,cutoff:]=torch.nan
            with torch.no_grad():
                for arm,model in models.items():
                    original=model(local,valid,geometry,cutoff)
                    changed=model(altered_local,valid,altered,cutoff)
                    cutoff_errors[f"{arm}/{cutoff}"]=max(float((original[key]-changed[key]).abs().max())
                        for key in ("queries","anchor","electrode_history"))
        outcomes[f"seed{seed}_cutoff_isolation"] = dict(passed=max(cutoff_errors.values())==0.,max_abs=cutoff_errors)

    result=dict(status="PASS" if all(value["passed"] for value in outcomes.values()) else "FAIL",checks=outcomes,
                state_names=list(STATE_NAMES),explicit_update_first_record=21,
                first20_scope="shared reference calibration; no record1to20 causal claim",
                optimizer_constructions=0,optimizer_updates=0,source_reads=0,target_reads=0,checkpoint_reads=0,
                temporary_projection_perturbations_discarded=True,
                backbone="controlled causal toy with actual parent and new wrappers",
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                environment=dict(torch=str(torch.__version__),device="CPU"),wall_seconds=time.time()-began)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--receipt",type=Path)
    args=parser.parse_args()
    result=self_check()
    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True,exist_ok=True)
        args.receipt.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result),flush=True)
    if result["status"]!="PASS":
        raise AssertionError("Electrode update checks failed")


if __name__=="__main__":
    main()
