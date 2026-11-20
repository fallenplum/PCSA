"""Frozen FlexibleQuery with source-selected electrode-state adapters.

The caller supplies an authenticated, source-selected FlexibleQuery. It is
copied, fully frozen and permanently evaluated without disabling its input
gradient. Only the electrode projection and, in the Sensitive arm, its gate
are optimized. Scalar strengths are fixed source-only candidates, not learned.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Mapping

import torch
from torch import nn

from ..electrode_sensitive_update.model import REFERENCE_RECORDS, STATE_NAMES, matrix_affine_scan
from ..voltage_state_mamba_followup.model import FollowupMamba


ARMS = ("FQFeasibleSensitive", "FQFeasibleScalar")
CUTOFFS = (40, 60, 80, 100)
SCALAR_GRID = (.05, .25, 1.)


def state_sha256(module):
    """Hash named parameters and buffers, including shape and exact bytes."""
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        for item in (name, str(value.dtype), str(tuple(value.shape))):
            data = item.encode("utf-8")
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
        raw = value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return digest.hexdigest()


class FrozenElectrodeAdapter(nn.Module):
    """Inject a three-state electrode history into a frozen parent's tokens.

    Sensitive: K=G_root AA^T G_root^T/(1+||A||_F^2), A=Linear([e,vec(G)]).
    Scalar: K=alpha I, for an explicitly supplied fixed alpha in (0,1].
    Both use z[k]=(I-K[k])z[k-1]+K[k]e[k], z[0]=0, with writes starting
    at provided record21. Unsupported records hold the last state exactly.

    All inputs to the original forecast/voltage head are inherited. The
    adapter does not create a direct output correction or train an anchor.
    No legal writes imply zero injection even after the adapter is trained.
    """

    def __init__(self, parent, arm, seed, *, scalar_strength=None):
        super().__init__()
        if not isinstance(parent, FollowupMamba) or parent.arm != "FlexibleQuery":
            raise TypeError("A preloaded, authenticated FlexibleQuery parent is required")
        if arm not in ARMS:
            raise ValueError(arm)
        if arm == "FQFeasibleScalar":
            if scalar_strength is None or not math.isfinite(float(scalar_strength)) or not 0 < float(scalar_strength) <= 1:
                raise ValueError("A fixed, source-registered scalar strength in (0,1] is required")
        elif scalar_strength is not None:
            raise ValueError("The Sensitive arm does not use a scalar strength")
        self.arm, self.seed = arm, int(seed)
        # Copying prevents this wrapper from mutating the caller's reusable
        # selected checkpoint or another scalar candidate's parent module.
        self.parent = deepcopy(parent).eval().requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 39173)
            self.electrode_projection = nn.Linear(3, 64, bias=False)
            nn.init.zeros_(self.electrode_projection.weight)
            if arm == "FQFeasibleSensitive":
                self.electrode_gate = nn.Linear(12, 9)
                nn.init.zeros_(self.electrode_gate.weight)
                with torch.no_grad():
                    self.electrode_gate.bias.copy_(torch.eye(3).reshape(-1))
        self.register_buffer("scalar_strength", torch.tensor(
            0. if scalar_strength is None else float(scalar_strength), dtype=torch.float64))
        device, dtype = next(self.parent.parameters()).device, next(self.parent.parameters()).dtype
        self.electrode_projection.to(device=device, dtype=dtype)
        if hasattr(self, "electrode_gate"):
            self.electrode_gate.to(device=device, dtype=dtype)
        self.scalar_strength = self.scalar_strength.to(device=device)
        self._parent_initial_sha256 = state_sha256(self.parent)

    def train(self, mode=True):
        super().train(mode)
        # Frozen dropout and buffers remain in eval even while the adapter is
        # trained. The forward itself must retain autograd to its token input.
        self.parent.eval().requires_grad_(False)
        return self

    def adaptation_parameters(self):
        yield from self.electrode_projection.parameters()
        if hasattr(self, "electrode_gate"):
            yield from self.electrode_gate.parameters()

    def parent_state_sha256(self):
        return state_sha256(self.parent)

    def assert_parent_frozen(self, expected_sha256=None):
        if any(parameter.requires_grad for parameter in self.parent.parameters()) or any(
                module.training for module in self.parent.modules()):
            raise RuntimeError("The original FlexibleQuery must remain fully frozen and in eval mode")
        expected = self._parent_initial_sha256 if expected_sha256 is None else expected_sha256
        actual = self.parent_state_sha256()
        if actual != expected:
            raise RuntimeError("A frozen parent parameter or buffer changed")
        return actual

    def load_parent(self, state: Mapping):
        """Strictly load a parent-only state dict or its {'model':...} archive.

        Authenticating checkpoint SHA and source selection remains the runner's
        responsibility. This method intentionally accepts no optimizer state.
        """
        weights = state["model"] if "model" in state else state
        self.parent.load_state_dict(weights, strict=True)
        self.parent.eval().requires_grad_(False)
        self._parent_initial_sha256 = self.parent_state_sha256()
        return self._parent_initial_sha256

    def observe_electrodes(self, geometry, record_valid, cutoff, *, dtype, device):
        if cutoff not in CUTOFFS or record_valid.shape[1] < cutoff:
            raise ValueError("A registered cutoff and sufficient record mask are required")
        observed = geometry["electrode_state"][:, :cutoff].to(device=device, dtype=dtype)
        gain = geometry["electrode_gain"][:, :cutoff].to(device=device, dtype=dtype)
        available = geometry["electrode_valid"][:, :cutoff].to(device=device, dtype=torch.bool)
        if (observed.shape != (*record_valid[:, :cutoff].shape, 3)
                or gain.shape != (*observed.shape, 3) or available.shape != observed.shape[:2]):
            raise ValueError("Electrode observation, gain and support shapes differ")
        writes = (available & record_valid[:, :cutoff].bool()
                  & (torch.arange(cutoff, device=device)[None] >= REFERENCE_RECORDS))
        observed = torch.where(writes[..., None], observed, 0.)
        gain = torch.where(writes[..., None, None], gain, 0.)
        if not torch.isfinite(observed).all() or not torch.isfinite(gain).all():
            raise ValueError("A supported electrode observation or gain is nonfinite")
        eye = torch.eye(3, device=device, dtype=dtype).expand(*observed.shape[:2], -1, -1)
        if self.arm == "FQFeasibleSensitive":
            factor = self.electrode_gate(torch.cat((observed, gain.flatten(-2)), dim=-1))
            factor = factor.reshape(*observed.shape[:2], 3, 3)
            denominator = 1 + factor.square().sum(dim=(-2, -1), keepdim=True)
            kernel = (factor @ factor.transpose(-1, -2)) / denominator
            root = geometry["electrode_gain_root"][:, :cutoff].to(device=device, dtype=dtype)
            if root.shape != gain.shape:
                raise ValueError("Electrode gain square root has the wrong shape")
            root = torch.where(writes[..., None, None], root, 0.)
            if not torch.isfinite(root).all():
                raise ValueError("A supported electrode gain root is nonfinite")
            kernel = root @ kernel @ root.transpose(-1, -2)
        else:
            kernel = self.scalar_strength.to(device=device, dtype=dtype) * eye
        kernel = torch.where(writes[..., None, None], kernel, 0.)
        transition, forcing = eye - kernel, (kernel @ observed[..., None]).squeeze(-1)
        states = matrix_affine_scan(transition, forcing)
        positions = torch.arange(cutoff, device=device)[None].expand_as(writes)
        last_write = torch.where(writes, positions, -1).cummax(dim=1).values
        carried = states.gather(1, last_write.clamp_min(0)[..., None].expand(-1, -1, 3))
        states = torch.where((last_write >= 0)[..., None], carried, 0.)
        return states, kernel, writes

    def forward(self, local, valid, geometry, cutoff, *, voltage=False, change=None):
        if cutoff not in CUTOFFS or local.shape[1] < cutoff:
            raise ValueError("Registered cutoff required")
        self.parent.eval().requires_grad_(False)
        states, gains, writes = self.observe_electrodes(
            geometry, valid, cutoff, dtype=local.dtype, device=local.device)
        injection = self.electrode_projection(states)
        # Do not use torch.no_grad(): frozen weights still differentiate with
        # respect to injection so the original forecast/voltage losses train it.
        result = self.parent(local[:, :cutoff] + injection, valid[:, :cutoff], geometry,
                             cutoff, voltage=voltage, change=change)
        result.update(electrode_history=states, electrode_update_gain=gains, electrode_write_mask=writes,
                      electrode_last=states[:, -1], electrode_local_injection=injection,
                      electrode_has_write=writes.any(1))
        return result


FeasibleElectrodeMamba = FrozenElectrodeAdapter


def self_check():
    from ..electrode_sensitive_update.model import ElectrodeMamba
    from ..voltage_state_mamba.checks import ToyBase, ToyCausalBlock, data
    from ..voltage_state_mamba.voltage import prepare_voltage_view

    class DropoutBlock(ToyCausalBlock):
        def __init__(self):
            super().__init__()
            self.dropout = nn.Dropout(.6)

        def forward(self, values, valid):
            return self.dropout(super().forward(values, valid))

    began = time.time()
    torch.set_num_threads(2)
    torch.manual_seed(68141)
    base = ToyBase()
    base.condition_blocks[0] = DropoutBlock()
    physical, mask, local, valid = data()
    geometries = {mode:prepare_voltage_view(physical, mask, mode=mode) for mode in ("full", "train_blocks")}
    observed = .2*torch.randn((2,100,3))
    raw = torch.randn((2,100,3,3))
    psd = raw @ raw.transpose(-1,-2)
    gains = .8*psd/(1+psd.diagonal(dim1=-2,dim2=-1).sum(-1)[...,None,None])
    eigenvalues,eigenvectors = torch.linalg.eigh(gains.double())
    roots = (eigenvectors @ torch.diag_embed(eigenvalues.clamp_min(0).sqrt()) @ eigenvectors.transpose(-1,-2)).float()
    available = torch.ones((2,100),dtype=torch.bool)
    available[:,42:45] = False
    valid[:,70] = False
    for geometry in geometries.values():
        geometry.update(electrode_state=observed,electrode_gain=gains,
                        electrode_gain_root=roots,electrode_valid=available)
    keys = ("queries","anchor","state","historical_health","forecast_state","forecast_trend","regularity")
    checks = {}
    for seed in (2024,3407):
        parent = FollowupMamba(base,"FlexibleQuery",seed).eval()
        parent_hash = state_sha256(parent)
        models = {"Sensitive":FrozenElectrodeAdapter(parent,ARMS[0],seed)}
        models.update({f"Scalar{alpha}":FrozenElectrodeAdapter(parent,ARMS[1],seed,scalar_strength=alpha)
                       for alpha in SCALAR_GRID})
        identity_errors,counts = {},{}
        with torch.no_grad():
            for label,model in models.items():
                model.train()
                for mode,geometry in geometries.items():
                    expected = parent(local,valid,geometry,100,voltage=True)
                    actual = model(local,valid,geometry,100,voltage=True)
                    identity_errors[label+"/"+mode] = max(float((expected[key]-actual[key]).abs().max())
                                                          for key in (*keys,"voltage"))
                counts[label] = dict(total=sum(p.numel() for p in model.parameters()),
                                     trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                     adaptation=sum(p.numel() for p in model.adaptation_parameters()))
                model.assert_parent_frozen(parent_hash)
        checks[f"seed{seed}_initial_parent_identity"] = dict(
            passed=max(identity_errors.values())==0. and all(
                value["trainable"]==value["adaptation"]==(309 if label=="Sensitive" else 192)
                for label,value in counts.items()), max_abs=identity_errors,parameters=counts,
            parent_parameters=sum(p.numel() for p in parent.parameters()),parent_state_sha256=parent_hash,
            parent_source_object_unmodified=state_sha256(parent)==parent_hash)

        original = ElectrodeMamba(base,"ElectrodeSensitive",seed)
        model = models["Sensitive"]
        old_state = original.observe_electrodes(geometries["full"],valid,100,dtype=local.dtype,device=local.device)
        new_state = model.observe_electrodes(geometries["full"],valid,100,dtype=local.dtype,device=local.device)
        old_error = max(float((a.float()-b.float()).abs().max()) for a,b in zip(old_state,new_state))
        checks[f"seed{seed}_original_sensitive_recurrence"] = dict(passed=old_error==0.,max_abs=old_error,
            gate_initial_parameters_identical=all(torch.equal(value,model.electrode_gate.state_dict()[key])
                                                 for key,value in original.electrode_gate.state_dict().items()))

        recurrence_errors = {}
        with torch.no_grad():
            for label,candidate in models.items():
                states,kernel,writes = candidate.observe_electrodes(
                    geometries["full"],valid,100,dtype=local.dtype,device=local.device)
                previous = torch.zeros((len(local),3),dtype=torch.float64)
                sequential = []
                for position in range(100):
                    residual = observed[:,position].double()-previous
                    previous = previous+(kernel[:,position].double()@residual[...,None]).squeeze(-1)
                    sequential.append(previous)
                expected = torch.stack(sequential,dim=1)
                recurrence_errors[label] = float((states.double()-expected).abs().max())
            unit = dict(geometries["full"],electrode_gain=torch.eye(3)[None,None].expand(2,100,3,3),
                        electrode_gain_root=torch.eye(3)[None,None].expand(2,100,3,3))
            zero = dict(geometries["full"],electrode_gain=torch.zeros_like(gains),electrode_gain_root=torch.zeros_like(roots))
            sensitive_unit = models["Sensitive"].observe_electrodes(unit,valid,100,dtype=local.dtype,device=local.device)[0]
            scalar_unit = models["Scalar0.25"].observe_electrodes(unit,valid,100,dtype=local.dtype,device=local.device)[0]
            sensitive_zero = models["Sensitive"].observe_electrodes(zero,valid,100,dtype=local.dtype,device=local.device)[0]
        unit_error = float((sensitive_unit-scalar_unit).abs().max())
        zero_error = float(sensitive_zero.abs().max())
        checks[f"seed{seed}_independent_recurrence_and_limits"] = dict(
            passed=max(recurrence_errors.values())<2e-7 and unit_error==0. and zero_error==0.,
            parallel_vs_FP64_sequential_max_abs=recurrence_errors,
            unit_G_sensitive_vs_scalar_025_max_abs=unit_error,zero_G_sensitive_state_max_abs=zero_error)

        geometry = geometries["train_blocks"]
        output = model(local,valid,geometry,100,voltage=True)
        loss = output["queries"].square().mean()+output["anchor"].square().mean()+output["voltage"].square().mean()+output["regularity"].mean()
        loss.backward()
        first_projection_grad = float(model.electrode_projection.weight.grad.norm())
        first_gate_grad = sum(float(p.grad.abs().sum()) for p in model.electrode_gate.parameters())
        parent_grad_free = all(p.grad is None for p in model.parent.parameters())
        model.zero_grad(set_to_none=True)
        # A discarded nonzero projection simulates a learned adapter without
        # taking an optimizer step. It exposes the gate's later gradient path.
        with torch.no_grad():
            for candidate in models.values():
                candidate.electrode_projection.weight.copy_(.03*torch.randn_like(candidate.electrode_projection.weight))
        activated = model(local,valid,geometry,100,voltage=True)
        (activated["queries"].square().mean()+activated["voltage"].square().mean()+activated["regularity"].mean()).backward()
        gate_grad = torch.cat([p.grad.reshape(-1) for p in model.electrode_gate.parameters()])
        checks[f"seed{seed}_frozen_parent_gradient_path"] = dict(
            passed=first_projection_grad>0. and first_gate_grad==0. and parent_grad_free
                   and bool(torch.isfinite(gate_grad).all()) and int((gate_grad!=0).sum())==117
                   and all(p.grad is None for p in model.parent.parameters()),
            initial_projection_gradient_norm=first_projection_grad,initial_gate_gradient_L1=first_gate_grad,
            gate_nonzero_gradient_scalars=int((gate_grad!=0).sum()),parent_parameters_with_gradient=0,
            parent_sha_unchanged=model.assert_parent_frozen(parent_hash)==parent_hash)

        empty_errors,cutoff_errors,hold_errors = {},{},{}
        with torch.no_grad():
            for label,candidate in models.items():
                for mode,geometry in geometries.items():
                    empty = dict(geometry,electrode_valid=torch.zeros_like(available),
                                 electrode_state=torch.full_like(observed,float("nan")),
                                 electrode_gain=torch.full_like(gains,float("nan")),
                                 electrode_gain_root=torch.full_like(roots,float("nan")))
                    for cutoff in CUTOFFS:
                        expected = parent(local,valid,geometry,cutoff,voltage=cutoff==100)
                        actual = candidate(local,valid,empty,cutoff,voltage=cutoff==100)
                        fields = (*keys,"voltage") if cutoff==100 else keys
                        empty_errors[f"{label}/{mode}/{cutoff}"] = max(
                            float((actual[key]-expected[key]).abs().max()) for key in fields)
                    actual = candidate(local,valid,geometry,100)
                    state = actual["electrode_history"]
                    hold_errors[f"{label}/{mode}"] = max(float(state[:,:20].abs().max()),
                        float((state[:,42:45]-state[:,41:42]).abs().max()),float((state[:,70]-state[:,69]).abs().max()))
                    for cutoff in CUTOFFS:
                        poisoned = dict(geometry)
                        for key in ("electrode_state","electrode_gain","electrode_gain_root"):
                            poisoned[key] = geometry[key].clone()
                            poisoned[key][:,cutoff:] = float("nan")
                        altered_local = local.clone()
                        altered_local[:,cutoff:] = float("nan")
                        first = candidate(local,valid,geometry,cutoff)
                        second = candidate(altered_local,valid,poisoned,cutoff)
                        cutoff_errors[f"{label}/{mode}/{cutoff}"] = max(
                            float((first[key]-second[key]).abs().max()) for key in (*keys,"electrode_history"))
                candidate.assert_parent_frozen(parent_hash)
                repeated = [candidate(local,valid,geometries["full"],100)["queries"] for _ in range(2)]
                if not torch.equal(*repeated):
                    raise AssertionError("Frozen parent dropout became stochastic")
        checks[f"seed{seed}_no_support_exact_parent_after_nonzero_adapter"] = dict(
            passed=max(empty_errors.values())==0.,max_abs=max(empty_errors.values()),
            tested_combinations=len(empty_errors),scope="all four cutoffs, clean and held-voltage views, every fixed scalar")
        checks[f"seed{seed}_cutoff_and_hold"] = dict(
            passed=max(cutoff_errors.values())==0. and max(hold_errors.values())==0.,
            cutoff_max_abs=max(cutoff_errors.values()),hold_max_abs=max(hold_errors.values()),
            cutoff_combinations=len(cutoff_errors),frozen_dropout_repeatable=True)

    return dict(status="PASS" if all(value["passed"] for value in checks.values()) else "FAIL",checks=checks,
        state_names=list(STATE_NAMES),explicit_update_first_record=21,scalar_grid=list(SCALAR_GRID),
        first20_scope="shared reference calibration; no within-first20 per-record causal claim",
        parent_source_checkpoint_authentication="runner obligation; controlled toy parent used here",
        no_support_guarantee="no legal write in this prefix implies exact original parent prediction for the same input",
        optimizer_constructions=0,optimizer_updates=0,source_reads=0,target_reads=0,checkpoint_reads=0,
        temporary_projection_perturbations_discarded=True,backbone="causal toy with actual FlexibleQuery and voltage readouts",
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        environment=dict(torch=str(torch.__version__),device="CPU"),wall_seconds=time.time()-began)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt",type=Path)
    args=parser.parse_args()
    result=self_check()
    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True,exist_ok=True)
        args.receipt.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result),flush=True)
    if result["status"]!="PASS":
        raise AssertionError("Frozen feasible-state adapter checks failed")


if __name__=="__main__":
    main()
