"""Finite, source-only acceptance of the two registered adapter inputs."""
from copy import deepcopy
import gc

import numpy as np
import torch

from scripts.self_reference_selection.model import SelfReferenceFlow
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.signal_only_4lodo_epo.train import seed_training
from scripts.sr111_physical_view_v1.losses import microbatch_objective
from scripts.sr111_physical_view_v1.train import configuration as original_configuration
from . import common as c, io
from .model import initialized_model, patch_input
from .train import configuration


def _equal_predictions(left, right):
    for key in ("queries", "anchor"):
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)


def _f0_from_current(model):
    baseline = deepcopy(model)
    del baseline.physical_adapter
    baseline.__class__ = SelfReferenceFlow
    return baseline


def _input_acceptance(device):
    raw = torch.zeros((1, 100, 2, 150, 3), device=device)
    physical = torch.zeros(raw.shape[:-1], dtype=torch.bool, device=device)
    observed = torch.ones_like(physical)
    values = torch.stack((torch.arange(1, 11), torch.arange(101, 111),
                          torch.arange(201, 211)), -1).to(device=device, dtype=raw.dtype)
    raw[0, 0, 0, :10] = values
    physical[0, 0, 0, :10:2] = True
    support = physical & observed
    poisoned = torch.where(support[..., None], raw, float("nan"))
    viq = patch_input("F_VIQ", poisoned, physical, observed)
    expected = torch.where(support[0, 0, 0, :10, None], values, 0.).T.flatten()
    torch.testing.assert_close(viq[0, 0, 0, 0], expected, rtol=0, atol=0)
    flags = patch_input("F_MASK", poisoned, physical, observed)
    assert bool((flags[..., :20] == 0).all())
    torch.testing.assert_close(flags[..., 20:], support.reshape(1, 100, 2, 15, 10).float(),
                               rtol=0, atol=0)
    assert bool(torch.isfinite(viq).all() and torch.isfinite(flags).all())
    assert bool((viq[0, 0, 0, 1:] == 0).all())
    observed[0, 0, 0, 0] = False
    changed = patch_input("F_VIQ", poisoned, physical, observed)
    assert bool((changed[0, 0, 0, 0, [0, 10, 20]] == 0).all())
    return dict(status="PASS", channel_order="V1..V10,I1..I10,Q1..Q10",
        mask_order="zero20_then_support10", invalid_raw_nan_cleaned_before_adapter=True,
        point_and_physical_support_intersection=True,
        example_F_VIQ=viq[0, 0, 0, 0].cpu().tolist(),
        example_F_MASK=flags[0, 0, 0, 0].cpu().tolist())


def _loss_inputs(pack, indices, device, cutoff, denominators):
    query = c.QUERY - 1
    future_mask = pack["loss_mask"][indices][:, query]
    future = pack["target_encoded"][indices][:, query]
    anchor_mask = pack["anchor_capacity_state"][indices] == 1
    aux_mask = pack["capacity_state"][indices, cutoff - 1] == 1
    def tensor(value):
        return torch.as_tensor(np.ascontiguousarray(value), device=device)
    return (tensor(np.where(future_mask, future, 0.)), tensor(future_mask),
        tensor(np.where(anchor_mask, pack["anchor_label_encoded"][indices], 0.)),
        tensor(anchor_mask), denominators[0], denominators[1], cutoff,
        tensor(np.where(aux_mask, pack["target_encoded"][indices, cutoff - 1], 0.)),
        tensor(aux_mask), denominators[2], None, None, 0)


class _PredictionReplay(torch.nn.Module):
    """Output-array reduction test without a 32-battery encoder allocation."""
    has_diagnostic_head = False

    def __init__(self, outputs):
        super().__init__()
        self.outputs = outputs

    def forward(self, indices, cutoff=100):
        return {key: value[indices] for key, value in self.outputs[cutoff].items()}


def _gradient_and_reduction(unit, pack, device):
    model, _ = initialized_model(unit)
    model = model.to(device).eval()
    count = min(32, len(pack["ids"]))
    indices = np.arange(count)
    cutoff = 40
    denominators = (int(pack["loss_mask"][indices][:, c.QUERY - 1].sum()),
        int((pack["anchor_capacity_state"][indices] == 1).sum()),
        int((pack["capacity_state"][indices, cutoff - 1] == 1).sum()))
    # Deterministic nonzero test weights open the downstream adapter path.
    # These disposable weights are never saved as training initializations.
    with torch.no_grad():
        model.fusion.weight[:, 64:].fill_(.01)
        model.physical_adapter.weight.fill_(.001)
    outputs = {100: {"queries": [], "anchor": []}, cutoff: {"queries": [], "anchor": []}}
    with torch.no_grad():
        for first in range(0, count, 8):
            ix = indices[first:first + 8]
            for k in (100, cutoff):
                out = model(**io.inputs(pack, ix, device), cutoff=k)
                for key in outputs[k]:
                    outputs[k][key].append(out[key].detach())
    leaves = {k: {name: torch.cat(values).requires_grad_()
                  for name, values in result.items()} for k, result in outputs.items()}
    replay = _PredictionReplay(leaves)
    objective, components = microbatch_objective(replay, {"indices": indices},
        *_loss_inputs(pack, indices, device, cutoff, denominators))
    arrays = tuple(value for result in leaves.values() for value in result.values())
    complete_gradient = torch.autograd.grad(objective, arrays, retain_graph=True)
    pieces = [microbatch_objective(replay, {"indices": indices[first:first + 8]},
        *_loss_inputs(pack, indices[first:first + 8], device, cutoff, denominators))[0]
        for first in range(0, count, 8)]
    accumulated = sum(pieces)
    accumulated_gradient = torch.autograd.grad(accumulated, arrays)
    value_difference = abs(float(objective.detach()) - float(accumulated.detach()))
    assert value_difference <= 1e-6
    gradient_difference = max(float((left - right).abs().max())
        for left, right in zip(complete_gradient, accumulated_gradient))
    assert gradient_difference <= 1e-7
    assert float(components["diagnostic_weighted"]) == 0.
    # Actual encoder/Flow backward uses one original microbatch, while its
    # denominators remain those of the complete effective batch above.
    first = indices[:8]
    model.train()
    seed_training(unit["seed"])
    loss, _ = microbatch_objective(model, io.inputs(pack, first, device),
        *_loss_inputs(pack, first, device, cutoff, denominators))
    assert bool(torch.isfinite(loss))
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
    adapter_gradient = model.physical_adapter.weight.grad
    assert adapter_gradient is not None and float(adapter_gradient.norm()) > 0.
    if unit["arm"] == "F_MASK":
        assert bool((adapter_gradient[:, :20] == 0).all())
        assert float(adapter_gradient[:, 20:].norm()) > 0.
    result = dict(status="PASS", arm=unit["arm"], fold=unit["fold"], seed=unit["seed"],
        effective_batch=count, actual_encoder_backward_microbatch=len(first),
        denominators=list(denominators), auxiliary_cutoff=cutoff, auxiliary_weight=.25,
        output_array_full_vs_microbatch_loss_difference=value_difference,
        output_array_full_vs_microbatch_gradient_max_difference=gradient_difference,
        actual_encoder_gradient_finite=True, actual_adapter_gradient_norm=float(adapter_gradient.norm()),
        disposable_nonzero_test_weights=True, optimizer_constructed=False, optimizer_updates=0)
    del model, replay, outputs, leaves, arrays, pieces, objective, accumulated, loss
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def _branch_and_prefix(model, inputs):
    with torch.no_grad():
        model.fusion.weight[:, 64:].fill_(.01)
        model.physical_adapter.weight.fill_(.001)
        model.eval()
        support = inputs["physical_mask"] & inputs["point_mask"]
        original = model._physical_tokens(inputs["raw"], inputs["physical_mask"], inputs["point_mask"])
        changed_raw = torch.where(support[..., None], inputs["raw"], float("nan"))
        changed = model._physical_tokens(changed_raw, inputs["physical_mask"], inputs["point_mask"])
        torch.testing.assert_close(original, changed, rtol=0, atol=0)
        empty = model._physical_tokens(changed_raw, torch.zeros_like(support), inputs["point_mask"])
        assert bool((empty == 0).all())
        for cutoff in (40, 60, 80):
            baseline = model(**inputs, cutoff=cutoff)
            poisoned = {key: value.clone() for key, value in inputs.items()}
            poisoned["raw"][:, cutoff:] = float("nan")
            poisoned["reference"][:, cutoff:] = float("nan")
            poisoned["physical_mask"][:, cutoff:] = ~poisoned["physical_mask"][:, cutoff:]
            _equal_predictions(baseline, model(**poisoned, cutoff=cutoff))
        full = model(**inputs)
        model.residual_off = True
        off = model(**inputs)
        f0 = _f0_from_current(model)
        _equal_predictions(off, f0(**{key: value for key, value in inputs.items()
                                    if key != "physical_mask"}))
        model.residual_off = False
        _equal_predictions(full, model(**inputs))
    return dict(status="PASS", branch_nan_isolation=True, all_zero_support_residual_exact_zero=True,
        suffix_nan_cutoff_isolation=[40, 60, 80], residual_off_same_current_FUSE_exact=True,
        entire_main_path_invariance_at_physical_mask_false_not_asserted=True,
        disposable_nonzero_adapter_and_fusion=True)


def run_acceptance(device="cpu"):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original_lock = c.original_lock()
    parent_lock = c.read(c.PARENT_REPORT / "EXPERIMENT_LOCK.json")
    source_artifacts, validation_samples = {}, {}
    training_sample = None
    for fold in c.FOLDS:
        for role in ("train", "val"):
            pack = io.load_data(fold, role)
            for suffix in (".npz", ".json"):
                path = c.ORIGINAL_PRIVATE / "data" / fold / (role + suffix)
                name = path.relative_to(c.ORIGINAL).as_posix()
                source_artifacts[name] = c.sha(path)
                assert source_artifacts[name] == original_lock["artifact_sha256"][name]
            if role == "val":
                validation_samples[fold] = {key: np.ascontiguousarray(pack[key][:2])
                    for key in ("raw", "reference", "point_mask", "physical_mask")}
            elif fold == c.FOLDS[0]:
                training_sample = {key: value[:32].copy() if value.ndim and len(value) == len(pack["ids"])
                    else value.copy() for key, value in pack.items()}
            del pack
    units = c.units()
    initializations, rows, branch_checks = {}, [], []
    for arm in c.ARMS:
        expected = deepcopy(original_configuration("F"))
        expected.update(arm=arm, diagnostic_forward="disabled")
        assert configuration(arm) == expected
        for seed in c.SEEDS:
            unit = next(unit for unit in units if unit["arm"] == arm and unit["seed"] == seed)
            model, metadata = initialized_model(unit)
            assert sum(p.numel() for p in model.parameters()) == 110701
            assert model.physical_adapter.bias is None
            assert model.physical_adapter.weight.numel() == 1920
            assert bool((model.physical_adapter.weight == 0).all())
            assert parameter_hash(model) == original_lock["initializations"][f"F/{seed}"]["initial_state_sha256"]
            initializations[f"{arm}/{seed}"] = metadata
            f0 = _f0_from_current(model)
            assert parameter_hash(f0) == parent_lock["initializations"][str(seed)]["initial_state_sha256"]
            model, f0 = model.to(device).eval(), f0.to(device).eval()
            for fold in c.FOLDS:
                inputs = io.inputs(validation_samples[fold], slice(None), device)
                f0_inputs = {key: value for key, value in inputs.items() if key != "physical_mask"}
                with torch.no_grad():
                    for cutoff in (40, 60, 80, 100):
                        _equal_predictions(model(**inputs, cutoff=cutoff), f0(**f0_inputs, cutoff=cutoff))
                rows.append(dict(arm=arm, seed=seed, fold=fold, cells=len(inputs["raw"]),
                    cutoffs=[40, 60, 80, 100], zero_adapter_vs_authenticated_F0_max_absolute_difference=0))
            model.train()
            f0.train()
            with torch.no_grad():
                seed_training(seed)
                actual = [model(**inputs, cutoff=k) for k in (100, 40)]
                seed_training(seed)
                expected_outputs = [f0(**f0_inputs, cutoff=k) for k in (100, 40)]
            for left, right in zip(actual, expected_outputs):
                _equal_predictions(left, right)
            if seed == c.SEEDS[0]:
                check = _branch_and_prefix(model, inputs)
                check["arm"] = arm
                branch_checks.append(check)
            del model, f0, inputs, actual, expected_outputs
            gc.collect()
    reductions = [_gradient_and_reduction(next(unit for unit in units
        if unit["arm"] == arm and unit["seed"] == c.SEEDS[0]
        and unit["fold"] == c.FOLDS[0]), training_sample, device) for arm in c.ARMS]
    result = dict(status="PASS", device=str(device), torch=str(torch.__version__),
        cpu_threads=torch.get_num_threads(), initializations=initializations,
        source_role_artifacts=source_artifacts, rows=rows,
        patch_input_acceptance=_input_acceptance(device), branch_and_prefix_checks=branch_checks,
        loss_and_gradient_acceptance=reductions, original_F_training_configuration_matched=True,
        original_F_all_parameter_and_buffer_initial_hash_matched=True,
        authenticated_F0_initial_hash_and_forward_exact=True,
        stochastic_main_then_auxiliary_initial_forward_exact=True,
        optimizer_constructed=False, optimizer_updates=0, target_arrays_read=False,
        limitations=["New-branch invariance does not constrain the original R/N main path.",
            "Full effective-batch reduction is checked on actual source prediction arrays; encoder backward uses microbatch 8.",
            "Nonzero adapter/fusion tests are discarded engineering probes, not trained or selected weights."])
    c.write(c.REPORT / "ACCEPTANCE.json", result)
    print("PHYSICAL_VALUE_ACCEPTANCE_PASS", flush=True)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    run_acceptance(arguments.device)
