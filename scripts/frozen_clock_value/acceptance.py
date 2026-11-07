"""Bounded source-only, zero-update acceptance for frozen-clock adaptation."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch

from . import common as c
from .model import build
from .train import tensor_cache, select_cache
from scripts.normalized_clock_flow.clock import normalized_clock, parameters_from_raw
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.state_dynamics_shared_flow.model import flow


def run(device="cuda:0"):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checks, initializations, restoration = [], {}, []
    calls = dict(cached_readout_forward_calls=0, synthetic_encoder_forward_calls=0,
                 synthetic_encoder_cell_presentations=0, continuous_decoder_forward_calls=0,
                 real_battery_encoder_forward_calls=0, optimizer_updates=0)

    def check(name, condition, **details):
        assert bool(condition), name
        checks.append(dict(name=name, status="PASS", **details))

    def readout(network, context, **kwargs):
        calls["cached_readout_forward_calls"] += 1
        return network.forward_cached(context, **kwargs)

    def close(left, right):
        return bool(np.allclose(left, right, atol=2e-6, rtol=1e-5))

    def predict(network, cache):
        queries, anchors = [], []
        with torch.no_grad():
            for start in range(0, len(cache["state"]), 8):
                output = readout(network, select_cache(cache, slice(start, start + 8)))
                queries.append(output["queries"].cpu().numpy().astype(np.float64))
                anchors.append(output["anchor"].cpu().numpy().astype(np.float64))
        q, a = np.concatenate(queries), np.concatenate(anchors)
        return dict(queries=q, learned_anchor=a, prediction=metrics.dense_from_queries(q))

    new_units = [unit for unit in c.units() if unit["action"] == "new_train"]
    assert len(new_units) == 16
    representatives = {}
    pair_hashes = {}
    for unit in new_units:
        network, metadata = build(unit, require_canonical=True)
        network = network.to(device)
        network.train()
        network.assert_frozen()
        initializations[unit["name"]] = metadata
        key = (unit["fold"], unit["seed"])
        pair_hashes.setdefault(key, []).append(metadata["initial_state_sha256"])
        before = network.frozen_base_state_hash()
        trainable = [parameter for parameter in network.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=.01,
                                     betas=(.9, .999), eps=1e-8)
        check(unit["name"] + "/frozen_and_optimizer", len(optimizer.state) == 0
              and sum(parameter.numel() for parameter in trainable) == 323
              and sum(parameter.numel() for parameter in network.base.parameters()) == 100525
              and {id(p) for p in trainable} == {id(p) for p in network.clock_controller.parameters()},
              total_parameters=sum(parameter.numel() for parameter in network.parameters()),
              frozen_parameters=100525, trainable_parameters=323, optimizer_initial_state_entries=0)
        val_cache = tensor_cache(c.load_cache(unit["fold"], unit["seed"], "val", 100), device)
        targets = c.load_targets(unit["fold"], "val", include_aux_anchors=False)
        binding = c.base_binding(unit)
        check(unit["name"] + "/source_archive_identity",
              c.sha(binding["source_archive"]) == binding["source_archive_sha256"])
        with np.load(binding["source_archive"], allow_pickle=False) as archive:
            reference = {key: archive[key].copy() for key in
                         ("queries", "learned_anchor", "prediction", "ids", "target_encoded", "score_mask")}
        check(unit["name"] + "/source_support_identity",
              np.array_equal(reference["ids"], targets["ids"])
              and np.array_equal(reference["target_encoded"], targets["target_encoded"])
              and np.array_equal(reference["score_mask"], targets["score_mask"]))
        output = predict(network, val_cache)
        differences = {key: float(np.max(np.abs(output[key] - reference[key])))
                       for key in ("queries", "learned_anchor", "prediction")}
        public_differences = {key + "_maximum_encoded_difference": value
                              for key, value in differences.items()}
        native = (np.float32(.8) + np.float32(.2) * output["prediction"].astype(np.float32)).astype(np.float64)
        old_native = (np.float32(.8) + np.float32(.2) * reference["prediction"].astype(np.float32)).astype(np.float64)
        legal = targets["score_mask"].copy()
        legal[:, :100] = False
        truth = np.float32(.8) + np.float32(.2) * targets["target_encoded"].astype(np.float32)
        legal &= truth > .01
        scores, _ = metrics.score(output["prediction"], targets["target_encoded"], targets["score_mask"], targets["domains"], targets["ids"])
        old_scores, _ = metrics.score(reference["prediction"], targets["target_encoded"], targets["score_mask"], targets["domains"], targets["ids"])
        score_differences = {metric: float(scores["full"][metric] - old_scores["full"][metric])
                             for metric in ("MAPE", "MAE", "RMSE", "point_MAPE")}
        check(unit["name"] + "/zero_controller_restores_selected_PM16",
              all(close(output[key], reference[key]) for key in differences),
              maximum_encoded_differences=public_differences,
              maximum_legal_native_difference=float(np.max(np.abs(native[legal] - old_native[legal]))),
              scoring_differences=score_differences, atol=2e-6, rtol=1e-5)
        restoration.append(dict(unit=unit["name"], maximum_encoded_differences=public_differences,
                                full_source_scoring_differences=score_differences))
        manifests = []
        for cutoff in (40, 60, 80, 100):
            cached = tensor_cache(c.load_cache(unit["fold"], unit["seed"], "train", cutoff), device)
            cached = select_cache(cached, slice(0, 8))
            with torch.no_grad():
                value = readout(network, cached, cutoff=cutoff, query_records=[cutoff, cutoff + 1, 5000])
            check(unit["name"] + f"/K{cutoff}_anchor_exact", torch.equal(value["anchor"], cached["anchor"])
                  and torch.equal(value["queries"][:, 0], cached["anchor"]))
            path = c.cache_directory(unit["fold"], unit["seed"], "train", cutoff) / "manifest.json"
            manifest = c.read(path)
            check(unit["name"] + f"/K{cutoff}_cache_identity", manifest["base_state_sha256"] == before
                  and manifest["frozen_state_sha256_after"] == before
                  and manifest["contains_future_supervision"] is False
                  and manifest["input_cell_order_sha256"] == c.array_hash(c.load_targets(unit["fold"], "train", include_aux_anchors=False)["ids"]),
                  manifest_sha256=c.sha(path))
            manifests.append(c.sha(path))
        network.assert_frozen()
        check(unit["name"] + "/base_buffers_and_parameters_unchanged", network.frozen_base_state_hash() == before,
              before_sha256=before, after_sha256=network.frozen_base_state_hash())
        if unit["fold"] == c.FOLDS[0] and unit["seed"] == c.SEEDS[0]:
            representatives[unit["arm"]] = (network, metadata)
        else:
            del network
        del optimizer, val_cache, targets
    check("all_eight_pairs_have_identical_initial_state", all(len(values) == 2 and values[0] == values[1]
          for values in pair_hashes.values()), pairs=len(pair_hashes))

    representative_unit = next(unit for unit in new_units if unit["fold"] == c.FOLDS[0] and unit["seed"] == c.SEEDS[0])
    train_cache = tensor_cache(c.load_cache(representative_unit["fold"], representative_unit["seed"], "train", 100), device)
    train_cache = select_cache(train_cache, slice(0, 8))
    targets = c.load_targets(representative_unit["fold"], "train", include_aux_anchors=False)
    support = torch.as_tensor(targets["loss_mask"][:8, c.QUERY - 1], dtype=torch.bool, device=device)
    target = torch.as_tensor(np.where(targets["loss_mask"][:8, c.QUERY - 1], targets["target_encoded"][:8, c.QUERY - 1], 0.), dtype=torch.float32, device=device)
    anchor_support = torch.as_tensor(targets["anchor_capacity_state"][:8] == 1, dtype=torch.bool, device=device)
    anchor_target = torch.as_tensor(np.where(targets["anchor_capacity_state"][:8] == 1,
        targets["anchor_label_encoded"][:8], 0.), dtype=torch.float32, device=device)
    assert bool(support.any())

    def backward(network):
        network.train()
        network.zero_grad(set_to_none=True)
        value = readout(network, train_cache, return_context=True)
        value["context"]["future"].retain_grad()
        error = torch.where(support, value["queries"] - target, 0.)
        loss = error.square().sum() / int(support.sum())
        anchor_error = torch.where(anchor_support, value["anchor"] - anchor_target, 0.)
        anchor_loss = anchor_error.square().sum() / max(int(anchor_support.sum()), 1)
        loss.backward()
        last = network.clock_controller.net[-1]
        row_norms = [float(torch.sqrt(last.weight.grad[j].square().sum() + last.bias.grad[j].square())) for j in range(3)]
        check(network.arm + "/decoder_transmits_finite_controller_gradient",
              all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in network.clock_controller.parameters())
              and bool((value["context"]["future"].grad != 0).any())
              and all(parameter.grad is None for parameter in network.base.parameters())
              and not value["anchor"].requires_grad and not anchor_loss.requires_grad,
              output_row_gradient_norms=row_norms, anchor_requires_grad=False,
              anchor_loss_requires_grad=False, encoded_anchor_loss=float(anchor_loss))
        return row_norms

    for arm, (network, metadata) in representatives.items():
        initial = deepcopy(network.clock_controller.state_dict())
        gradients = backward(network)
        if arm == "FNC-CLOCK":
            check("CLOCK_zero_gamma_expected_degeneracy", gradients[0] > 0 and gradients[1] == gradients[2] == 0.)
            with torch.no_grad():
                network.clock_controller.net[-1].bias[0] = .35
            gradients = backward(network)
            check("CLOCK_onset_and_width_activate_after_gamma", all(value > 0 for value in gradients))
        else:
            check("RATE_all_three_outputs_active", all(value > 0 for value in gradients))
        network.clock_controller.load_state_dict(initial, strict=True)
        network.zero_grad(set_to_none=True)
        network.assert_frozen()
        check(arm + "/controller_initialization_restored", parameter_hash(network.clock_controller) == metadata["controller_initialization_sha256"])

    clock, _ = representatives["FNC-CLOCK"]
    initial = deepcopy(clock.clock_controller.state_dict())
    with torch.no_grad():
        clock.clock_controller.net[-1].bias.copy_(torch.tensor([.35, -.2, .1], device=device))
        original = readout(clock, train_cache)["queries"]
        permutation = torch.arange(127, -1, -1, device=device)
        changed = readout(clock, train_cache, query_records=clock.query_records[permutation])["queries"]
        check("active_clock_query_permutation", torch.allclose(original[:, permutation], changed, atol=2e-6, rtol=1e-5))
        pieces = [readout(clock, select_cache(train_cache, index))["queries"] for index in (slice(0, 3), slice(3, 8))]
        check("active_clock_batch_partition", torch.allclose(original, torch.cat(pieces), atol=2e-6, rtol=1e-5))
    extra = dict(train_cache, future_mask=torch.ones(8, 5000, dtype=torch.bool, device=device))
    try:
        clock.forward_cached(extra)
        raise AssertionError("FUTURE_SUPPORT_WAS_ACCEPTED_AS_CACHE_INPUT")
    except ValueError as error:
        check("future_support_rejected_from_deployment_cache", str(error) == "FIVE_FROZEN_CACHE_FIELDS_REQUIRED")

    # Differentiate the continuous fixed-base readout, without the exact-anchor
    # branch used only when a discrete query equals K.
    sample = select_cache(train_cache, slice(0, 1))
    tau = torch.zeros(1, 1, device=device, requires_grad=True)
    raw = clock.clock_controller(sample["condition"])
    T, speed = normalized_clock(tau, raw)
    original_state = flow(sample["state"][:, None], tau[..., None], (sample["rate"][:, None], sample["mean"][:, None]))
    changed_state = flow(sample["state"][:, None], T[..., None], (sample["rate"][:, None], sample["mean"][:, None]))
    original_value = clock.base.decoder(original_state).sum()
    changed_value = clock.base.decoder(changed_state).sum()
    calls["continuous_decoder_forward_calls"] += 2
    original_derivative = torch.autograd.grad(original_value, tau, retain_graph=True)[0]
    changed_derivative = torch.autograd.grad(changed_value, tau)[0]
    check("continuous_fixed_PM16_origin_and_right_derivative", torch.equal(T.detach(), torch.zeros_like(T))
          and torch.allclose(speed.detach(), torch.ones_like(speed), atol=2e-7, rtol=2e-7)
          and torch.allclose(original_value.detach(), changed_value.detach(), atol=2e-6, rtol=1e-5)
          and torch.allclose(original_derivative, changed_derivative, atol=2e-6, rtol=1e-5),
          maximum_initial_derivative_difference=float((original_derivative - changed_derivative).abs().max()))

    # Independent FP64 scalar-flow bound on a fixed smooth synthetic readout.
    raw64 = torch.tensor([[.7, -.3, .2], [-1., .4, -.4]], dtype=torch.float64)
    time64 = torch.linspace(0., 5., 401, dtype=torch.float64)[None]
    T64, velocity64 = normalized_clock(time64, raw64)
    gamma, onset, width = parameters_from_raw(raw64)
    p0 = torch.sigmoid(-onset / width)
    M = gamma.abs() / (4 * width * (1 + gamma * p0))
    time_bound = .5 * M[:, None] * time64.square()
    check("clock_second_order_coordinate_bound", bool((torch.abs(T64 - time64) <= time_bound + 2e-12).all())
          and torch.equal(T64[:, 0], torch.zeros(2, dtype=torch.float64))
          and torch.allclose(velocity64[:, 0], torch.ones(2, dtype=torch.float64), atol=1e-12, rtol=0))
    rates64 = torch.logspace(-.5, 1.5, 16, dtype=torch.float64)
    weights64 = torch.linspace(-.6, .8, 16, dtype=torch.float64)
    fixed_F = lambda value: (weights64 * torch.exp(-value[..., None] * rates64)).sum(-1)
    L = (weights64.abs() * rates64).sum()
    check("fixed_readout_local_second_order_bound", bool((torch.abs(fixed_F(T64) - fixed_F(time64)) <= L * time_bound + 3e-12).all()),
          bound_scope="fixed_synthetic_FP64_smooth_readout;not_prediction_error_bound")

    generator = torch.Generator().manual_seed(20261107)
    raw_input = torch.randn((2, 100, 2, 150, 3), generator=generator).to(device)
    mask = (torch.rand((2, 100, 2, 150), generator=generator) > .2).to(device)

    def synthetic_encode(raw_values, point_mask):
        calls["synthetic_encoder_forward_calls"] += 1
        calls["synthetic_encoder_cell_presentations"] += len(raw_values)
        return clock.encode_context(raw_values, point_mask, cutoff=40)

    baseline = synthetic_encode(raw_input, mask)
    corrupt = raw_input.clone()
    corrupt[~mask] = float("nan")
    corrupt[:, 40:] = float("nan")
    changed_mask = mask.clone()
    changed_mask[:, 40:] = ~changed_mask[:, 40:]
    isolated = synthetic_encode(corrupt, changed_mask)
    check("synthetic_missing_and_K_after_NaN_isolation", all(torch.equal(baseline[key], isolated[key]) for key in c.CACHE_FIELDS))
    absent = synthetic_encode(torch.full_like(raw_input, float("nan")), torch.zeros_like(mask))
    check("synthetic_all_missing_is_finite", all(torch.isfinite(value).all() for value in absent.values()))
    partial_mask = mask.clone()
    partial_mask[:, :15] = False
    partial_raw = raw_input.clone()
    partial_raw[~partial_mask] = float("nan")
    partial = synthetic_encode(partial_raw, partial_mask)
    check("synthetic_partial_missing_is_finite", all(torch.isfinite(value).all() for value in partial.values()))
    clock.clock_controller.load_state_dict(initial, strict=True)
    clock.zero_grad(set_to_none=True)
    clock.assert_frozen()
    check("post_acceptance_controller_and_base_restored", parameter_hash(clock.clock_controller) == representatives["FNC-CLOCK"][1]["controller_initialization_sha256"])

    project_modules = {}
    for module in list(sys.modules.values()):
        source = getattr(module, "__file__", None)
        if source:
            path = Path(source).resolve()
            if path.suffix == ".py" and path.is_file() and path.is_relative_to(c.ROOT.resolve()):
                project_modules[path.relative_to(c.ROOT.resolve()).as_posix()] = c.sha(path)
    result = dict(
        status="PASS", checks=checks, count=len(checks), initializations=initializations,
        source_zero_restoration=restoration,
        sourcezero_restoremax=max(max(row["maximum_encoded_differences"].values()) for row in restoration),
        loaded_project_modules_sha256=project_modules, calls=calls,
        optimizer_updates=0, actual_real_battery_encoder_calls=0, target_arrays_read=0,
        source_cache_models=8, frozen_base_parameters=100525, total_parameters=100848,
        controller_parameters=323, cached_source_restore_atol=2e-6, cached_source_restore_rtol=1e-5,
        manual_bias_probes_restored=True, reference_scope="original_authenticated_PM16_source_selected_models")
    c.write(c.PUBLIC / "P0_ACCEPTANCE.json", result)
    print("FROZEN_CLOCK_P0_PASS", len(checks), calls, flush=True)
    return result
