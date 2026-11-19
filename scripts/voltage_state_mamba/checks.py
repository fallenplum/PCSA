"""Finite implementation checks for the actual readout and voltage modules.

The history backbone is a controlled causal toy. These tests certify formulae
and gradient paths, not predictive accuracy or original-Mamba equivalence.
No optimizer is created and no source/target labels or checkpoints are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import ARMS, StateRollout, VoltageStateMamba
from .source_data import QUERY_RECORDS
from .voltage import MODEL_KEYS, prepare_voltage_view, reconstruct_voltage


class ToyCausalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(64, 64)

    def forward(self, values, valid):
        previous = torch.where(valid[..., None], values, 0.).cumsum(1)
        count = valid.cumsum(1).clamp_min(1)[..., None]
        return values + .1 * self.projection(previous / count).tanh()


class ToyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition_blocks = nn.ModuleList([ToyCausalBlock()])
        self.condition_norm = nn.LayerNorm(64)
        self.condition_pool = nn.Sequential(nn.Linear(128, 16), nn.SiLU())
        self.state_projection = nn.Linear(128, 16)
        self.anchor_head = nn.Linear(32, 1)
        self.register_buffer("record_position", torch.linspace(0., .1, 100)[:, None].expand(-1, 64).clone())
        self.register_buffer("query_records", torch.as_tensor(QUERY_RECORDS).float())


def data():
    progress = torch.linspace(0., 1., 150)
    physical = torch.zeros((2, 100, 2, 150, 3))
    physical[..., 2] = progress
    physical[:, :, 0, :, 1] = 1.5
    physical[:, :, 1, :, 1] = -1.5
    physical[:, :, 0, :, 0] = 3.1 + progress
    physical[:, :, 1, :, 0] = 4.1 - progress
    mask = torch.ones(physical.shape[:-1], dtype=torch.bool)
    local = .3 * torch.randn((2, 100, 64))
    valid = torch.ones((2, 100), dtype=torch.bool)
    return physical, mask, local, valid


def gradient(loss, values):
    result = torch.autograd.grad(loss, values, retain_graph=True, allow_unused=True)[0]
    if result is None:
        return dict(connected=False, norm=None, finite=True)
    return dict(connected=True, norm=float(result.norm()), finite=bool(torch.isfinite(result).all()))


def maximum_difference(first, second, keys):
    return max(float((first[key].float() - second[key].float()).abs().max()) for key in keys)


def run():
    began = time.time()
    torch.set_num_threads(2)
    torch.manual_seed(81277)
    checks = {}
    physical, mask, local, valid = data()
    geometry = prepare_voltage_view(physical, mask, mode="train_blocks")
    base = ToyBase()
    models = {arm: VoltageStateMamba(base, arm, seed=2024).eval() for arm in ARMS}

    # Initial health appears multiplicatively in the actual future equation.
    rollout = StateRollout().double().eval()
    health = torch.tensor([.92, .83], dtype=torch.float64, requires_grad=True)
    state = torch.randn((2, 6), dtype=torch.float64) * .1
    trend = torch.randn((2, 6), dtype=torch.float64) * .05
    reference = torch.randn((2, 4), dtype=torch.float64) * .02
    elapsed = torch.tensor([0., .02, .09, .24], dtype=torch.float64)
    original = rollout(health, state, trend, reference, elapsed)
    change = torch.tensor([.03, -.02], dtype=torch.float64)
    altered = rollout(health + change, state, trend, reference, elapsed)
    left = torch.cat((elapsed.new_zeros(1), elapsed[:-1]))
    integral = ((elapsed - left)[None] * original["hazard"]).cumsum(-1)
    expected_change = change[:, None] * torch.exp(-integral)
    health_error = float((altered["health"] - original["health"] - expected_change).abs().max())
    native_error = float((altered["native"] - original["native"] - expected_change).abs().max())
    health_gradient = torch.autograd.grad(original["health"].sum(), health, retain_graph=True)[0]
    health_gradient_error = float((health_gradient - torch.exp(-integral).sum(-1)).abs().max())
    checks["initial_health_not_cancelled"] = dict(
        passed=max(health_error, native_error, health_gradient_error) < 1e-12,
        finite_change_max_abs=health_error, native_change_max_abs=native_error,
        derivative_max_abs=health_gradient_error)

    # Force only the hazard network to a known constant, independently evaluate
    # the specified left-endpoint interval update on unequal query intervals.
    constant = StateRollout().double().eval()
    with torch.no_grad():
        for parameter in constant.hazard.parameters():
            parameter.zero_()
        constant.hazard[-1].bias.fill_(float(np.log(np.expm1(.1))))
    constant_output = constant(health.detach(), state, trend, reference, elapsed)
    expected = health.detach()[:, None] * torch.exp(-.1 * elapsed)[None]
    interval_error = float((constant_output["health"] - expected).abs().max())
    checks["unequal_query_interval_rule"] = dict(passed=interval_error < 1e-12,
        elapsed=elapsed.tolist(), interval_widths=(elapsed-left).tolist(), max_abs=interval_error)

    # Bounded observation error and its exactly zero initial value.
    bounded = StateRollout().double().eval()
    with torch.no_grad():
        bounded.observation_bias[-1].weight.fill_(1e3)
        bounded.observation_bias[-1].bias.fill_(1e3)
    bounded_output = bounded(health.detach(), state, trend, reference, elapsed)
    deviation = bounded_output["deviation"]
    checks["bounded_observation_deviation"] = dict(
        passed=bool((deviation.abs() <= .04).all()) and float(deviation[:, 0].abs().max()) == 0.,
        maximum_absolute=float(deviation.abs().max()), initial_max_abs=float(deviation[:, 0].abs().max()),
        registered_bound=.04)

    shared = models["Shared"]
    output = shared(local, valid, geometry, 100, voltage=True)
    effects = {}
    for label, start, stop in (("a", 0, 4), ("r0_rp", 4, 6)):
        def intervention(last, change_trend, start=start, stop=stop):
            shifted = last.clone()
            shifted[:, start:stop] += .2
            return shifted, change_trend
        altered = shared(local, valid, geometry, 100, change=intervention)
        effects[label] = dict(hazard_max_abs=float((altered["future_hazard"]-output["future_hazard"]).abs().max()),
                              encoded_curve_max_abs=float((altered["queries"]-output["queries"]).abs().max()),
                              future_health_max_abs=float((altered["future_health"]-output["future_health"]).abs().max()))
    checks["state_groups_affect_future"] = dict(
        passed=all(value["hazard_max_abs"] > 1e-9 and value["future_health_max_abs"] > 1e-9
                   and value["encoded_curve_max_abs"] > 1e-9 for value in effects.values()), effects=effects,
        interpretation="fixed-weight computational sensitivity only")

    main_loss = (output["queries"]-.1).square().mean()
    anchor_loss = (output["anchor"]-.2).square().mean()
    voltage_mask = geometry["voltage_loss_mask"]
    voltage_loss = (output["voltage"][voltage_mask]-geometry["voltage_target"][voltage_mask]).square().mean()
    regularity = output["regularity"].mean()
    shared_paths = {}
    history_weight = shared.condition_blocks[0].projection.weight
    for label, loss in (("forecast", main_loss), ("anchor", anchor_loss), ("voltage", voltage_loss), ("regularity", regularity)):
        shared_paths[label] = dict(observation_state=gradient(loss, output["state"]),
                                  historical_health=gradient(loss, output["historical_health"]),
                                  shared_history_weight=gradient(loss, history_weight))
    path_pass = all(item["shared_history_weight"]["connected"]
                    and item["shared_history_weight"]["norm"] > 0
                    and item["shared_history_weight"]["finite"] for item in shared_paths.values())
    path_pass &= all(shared_paths[label]["observation_state"]["connected"]
                     and shared_paths[label]["observation_state"]["norm"] > 0
                     for label in ("forecast", "voltage", "regularity"))
    path_pass &= all(shared_paths[label]["historical_health"]["connected"]
                     and shared_paths[label]["historical_health"]["norm"] > 0 for label in ("forecast", "anchor"))
    checks["shared_loss_gradient_paths"] = dict(passed=bool(path_pass), paths=shared_paths,
        declared_partition="anchor supervises health, voltage supervises a/r; all registered losses reach shared history")

    unlinked = models["Unlinked"]
    unlinked_output = unlinked(local, valid, geometry, 100, voltage=True)
    future_loss = (unlinked_output["queries"]-.1).square().mean()
    observed_loss = (unlinked_output["voltage"][voltage_mask]-geometry["voltage_target"][voltage_mask]).square().mean()
    paths = dict(future_to_observation_slow=gradient(future_loss, unlinked.slow.weight),
                 future_to_forecast_slow=gradient(future_loss, unlinked.forecast_slow.weight),
                 voltage_to_observation_slow=gradient(observed_loss, unlinked.slow.weight),
                 voltage_to_forecast_slow=gradient(observed_loss, unlinked.forecast_slow.weight))
    checks["unlinked_independent_state_branches"] = dict(
        passed=(not paths["future_to_observation_slow"]["connected"]
                and not paths["voltage_to_forecast_slow"]["connected"]
                and paths["future_to_forecast_slow"]["norm"] > 0
                and paths["voltage_to_observation_slow"]["norm"] > 0), paths=paths,
        shared_history_remains_shared=True)

    finite_arms = {}
    for arm, model in models.items():
        result = model(local, valid, geometry, 100, voltage=arm != "Direct")
        finite_arms[arm] = all(bool(torch.isfinite(value).all()) for value in result.values())
    checks["all_four_arms_finite"] = dict(passed=all(finite_arms.values()), arms=finite_arms)

    hidden = physical.clone()
    hidden[..., 0][geometry["held_voltage_mask"]] = torch.nan
    hidden_geometry = prepare_voltage_view(hidden, mask, held_voltage_mask=geometry["held_voltage_mask"])
    hidden_error = maximum_difference(geometry, hidden_geometry, MODEL_KEYS)
    checks["hidden_voltage_no_model_input_leakage"] = dict(passed=hidden_error == 0., max_abs=hidden_error)
    all_missing = prepare_voltage_view(torch.full_like(physical, torch.nan), torch.zeros_like(mask), mode="train_blocks")
    missing_output = reconstruct_voltage(all_missing, torch.zeros((2,100,4)), torch.zeros((2,100)), torch.zeros((2,100)))
    checks["all_missing_voltage_finite_and_unsupported"] = dict(
        passed=all(bool(torch.isfinite(all_missing[key]).all()) for key in MODEL_KEYS)
               and bool(torch.isfinite(missing_output["voltage"]).all())
               and int(all_missing["reference_support"].sum()) == 0,
        supported_points=int(all_missing["reference_support"].sum()))

    cutoff_results = {}
    for cutoff in (40, 60, 80, 100):
        untouched = prepare_voltage_view(physical, mask, cutoff=cutoff)
        altered_physical = physical.clone()
        altered_physical[:, cutoff:] = torch.nan
        altered_geometry = prepare_voltage_view(altered_physical, mask, cutoff=cutoff)
        altered_local = local.clone()
        altered_local[:, cutoff:] = torch.nan
        prediction_errors = {}
        for arm, model in models.items():
            first = model(local, valid, untouched, cutoff)
            second = model(altered_local, valid, altered_geometry, cutoff)
            prediction_errors[arm] = maximum_difference(first, second, ("anchor", "queries"))
        input_error = maximum_difference(untouched, altered_geometry, MODEL_KEYS)
        cutoff_results[str(cutoff)] = dict(maximum_input_difference=input_error, arms=prediction_errors)
    checks["all_cutoffs_ignore_later_records"] = dict(
        passed=all(item["maximum_input_difference"] == 0. and max(item["arms"].values()) == 0.
                   for item in cutoff_results.values()), cutoffs=cutoff_results,
        scope="100-slot physical cache and controlled causal history, upstream cache creation outside test scope")

    result = dict(status="PASS" if all(item["passed"] for item in checks.values()) else "FAIL",
        checks=checks, optimizer_constructions=0, optimizer_updates=0,
        source_label_reads=0, target_label_reads=0, checkpoint_reads=0,
        backbone="controlled causal toy; actual VoltageStateMamba,StateRollout and voltage modules imported",
        query_records_sha256=hashlib.sha256(QUERY_RECORDS.tobytes()).hexdigest(),
        query_count=len(QUERY_RECORDS), query_records_min=int(QUERY_RECORDS.min()), query_records_max=int(QUERY_RECORDS.max()),
        code_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in ("checks.py", "model.py", "voltage.py")},
        environment=dict(torch=torch.__version__, numpy=np.__version__, precision="FP32 heads/voltage; FP64 isolated formula checks", device="CPU"),
        wall_seconds=time.time()-began)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = run()
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(result, sort_keys=True, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if result["status"] != "PASS":
        raise AssertionError("Voltage-state implementation checks failed")


if __name__ == "__main__":
    main()
