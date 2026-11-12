"""Source-only, repeated-batch gradient diagnostics for the FDG mechanism gate.

This module accepts named gradients and the authenticated F0 parameter-layout
module. It never opens a dataset, checkpoint, label archive or target result.
Random partitions preserve the original tensor-local parameter counts. Their
five unchanged groups are disclosed and excluded from random-group contrasts.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import math
from statistics import mean, stdev

import numpy as np
import torch


RANDOM_PARTITION_SEEDS = tuple(2026111300 + index for index in range(20))
RANDOMIZED_GROUPS = ("content", "selection")
MINIMUM_BATCHES = 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_scope(context):
    require(context.get("source_only") is True
            and context.get("target_data_reads", 0) == 0
            and context.get("target_used_for_selection", False) is False,
            "SOURCE_ONLY_ZERO_TARGET_ACCESS_REQUIRED")


def finite_mean(values):
    available = [float(value) for value in values if value is not None]
    require(all(math.isfinite(value) for value in available), "FINITE_SUMMARY_VALUES_REQUIRED")
    return mean(available) if available else None


def sample_sd(values):
    available = [float(value) for value in values if value is not None]
    return stdev(available) if len(available) >= 2 else None


def checked_vectors(vectors, weights):
    require(set(vectors) == set(weights) and len(vectors) >= 2,
            "MATCHED_MULTICLIENT_VECTORS_AND_WEIGHTS_REQUIRED")
    require(all(math.isfinite(float(value)) and float(value) > 0 for value in weights.values())
            and math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12, rel_tol=1e-12),
            "POSITIVE_UNIT_SUM_CLIENT_WEIGHTS_REQUIRED")
    output = {name: vector.detach().cpu().double().reshape(-1) for name, vector in vectors.items()}
    sizes = {vector.numel() for vector in output.values()}
    require(len(sizes) == 1 and next(iter(sizes)) > 0
            and all(bool(torch.isfinite(vector).all()) for vector in output.values()),
            "MATCHED_FINITE_NONEMPTY_CLIENT_VECTORS_REQUIRED")
    return output


def cosine(left, right):
    first, second = float(torch.linalg.vector_norm(left)), float(torch.linalg.vector_norm(right))
    if first == 0 or second == 0:
        return None
    value = float(torch.dot(left / first, right / second))
    require(math.isfinite(value), "FINITE_COSINE_REQUIRED")
    return min(1.0, max(-1.0, value))


def alignment_summary(vectors, weights):
    """Retain norms, direction, exact aggregate energy and cancellation together."""
    vectors = checked_vectors(vectors, weights)
    names = sorted(vectors)
    norms = {name: float(torch.linalg.vector_norm(vectors[name])) for name in names}
    aggregate = sum(float(weights[name]) * vectors[name] for name in names)
    aggregate_norm = float(torch.linalg.vector_norm(aggregate))
    norm_sum = sum(float(weights[name]) * norms[name] for name in names)
    second_moment = sum(float(weights[name]) * norms[name] ** 2 for name in names)
    self_energy = sum(float(weights[name]) ** 2 * norms[name] ** 2 for name in names)
    pairs = []
    cross_energy = 0.0
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            dot = float(torch.dot(vectors[first], vectors[second]))
            pair_weight = float(weights[first]) * float(weights[second])
            cross_energy += 2 * pair_weight * dot
            pairs.append(dict(first_client=first, second_client=second,
                              alpha_product=pair_weight, dot_product=dot,
                              cosine=cosine(vectors[first], vectors[second])))
    available_pairs = [row for row in pairs if row["cosine"] is not None]
    pair_mass = sum(row["alpha_product"] for row in available_pairs)
    pair_cosine = (sum(row["alpha_product"] * row["cosine"] for row in available_pairs) / pair_mass
                   if pair_mass else None)
    aggregate_energy = aggregate_norm ** 2
    require(all(math.isfinite(value) for value in
                (aggregate_norm, norm_sum, second_moment, self_energy, cross_energy, aggregate_energy)),
            "FINITE_FP64_GRADIENT_ENERGY_REQUIRED")
    require(math.isclose(aggregate_energy, self_energy + cross_energy,
                         rel_tol=1e-9, abs_tol=1e-12 * max(1.0, second_moment)),
            "AGGREGATE_ENERGY_DECOMPOSITION_FAILED")
    return dict(client_L2_norms=norms, aggregate_L2_norm=aggregate_norm,
                weighted_L2_norm_sum=norm_sum, weighted_squared_norm_sum=second_moment,
                aggregate_squared_norm=aggregate_energy, weighted_self_energy=self_energy,
                weighted_cross_energy=cross_energy,
                weighted_gradient_variance=max(0.0, second_moment - aggregate_energy),
                cancellation_fraction=(max(0.0, min(1.0, 1 - aggregate_norm / norm_sum))
                                       if norm_sum else None),
                jensen_energy_fraction=(max(0.0, min(1.0, aggregate_energy / second_moment))
                                        if second_moment else None),
                weighted_pair_cosine=pair_cosine, defined_pairs=len(available_pairs),
                undefined_zero_norm_pairs=len(pairs) - len(available_pairs), pairs=pairs)


def coordinate_indices(groups_module, layout):
    groups_module.validate_layout(layout)
    starts, offset = {}, 0
    for name, shape in groups_module.PARAMETER_SHAPES.items():
        starts[name] = offset
        offset += math.prod(shape)
    indices = {name: [] for name in groups_module.GROUPS}
    for part in layout.slices:
        indices[part.group].extend(range(starts[part.parameter] + part.start,
                                        starts[part.parameter] + part.stop))
    return {name: torch.tensor(sorted(values), dtype=torch.long) for name, values in indices.items()}


def flatten_gradients(values, groups_module):
    require(set(values) == set(groups_module.PARAMETER_SHAPES), "ALL_NAMED_PARAMETER_GRADIENTS_REQUIRED")
    chunks = []
    for name, shape in groups_module.PARAMETER_SHAPES.items():
        value = values[name]
        require(isinstance(value, torch.Tensor) and tuple(value.shape) == tuple(shape)
                and value.is_floating_point() and bool(torch.isfinite(value).all()),
                "VALID_NAMED_GRADIENT_REQUIRED/" + name)
        chunks.append(value.detach().cpu().double().reshape(-1))
    return torch.cat(chunks)


def sampling_summary(batch_vectors, weights):
    names = sorted(weights)
    result = {}
    count = len(batch_vectors)
    for name in names:
        values = [batch[name] for batch in batch_vectors]
        center = sum(values) / count
        variance = sum(float(torch.dot(value - center, value - center)) for value in values) / (count - 1)
        signal = float(torch.dot(center, center))
        pair_cosines = [cosine(values[first], values[second])
                        for first in range(count) for second in range(first + 1, count)]
        result[name] = dict(batches=count, mean_gradient_L2_norm=math.sqrt(signal),
                            sample_total_variance=variance,
                            sample_variance_of_mean=variance / count,
                            noise_to_squared_mean=(variance / signal if signal else None),
                            independent_batch_cosines=pair_cosines,
                            mean_independent_batch_cosine=finite_mean(pair_cosines))
    return result


def analyze_context(gradient_batches, client_weights, groups_module, *, context,
                    random_seeds=RANDOM_PARTITION_SEEDS):
    """Analyze >=4 common-cutoff eval-mode batches with >=20 fixed partitions.

    gradient_batches is a list of dictionaries indexed by source client, then
    by exact parameter name. Raw named gradients remain private at the caller.
    Outputs include source-domain client identifiers and aggregate diagnostics.
    """
    source_scope(context)
    require(context.get("auxiliary_cutoff") == 40 and context.get("dropout_disabled") is True,
            "COMMON_K40_EVAL_MODE_DIAGNOSTICS_REQUIRED")
    require(len(gradient_batches) >= MINIMUM_BATCHES and len(random_seeds) >= 20
            and len(set(random_seeds)) == len(random_seeds),
            "FOUR_BATCHES_AND_TWENTY_DISTINCT_MATCHED_PARTITIONS_REQUIRED")
    require(all(set(batch) == set(client_weights) for batch in gradient_batches),
            "ALL_CLIENTS_IN_EVERY_DIAGNOSTIC_BATCH_REQUIRED")
    flat = [{client: flatten_gradients(values, groups_module) for client, values in batch.items()}
            for batch in gradient_batches]
    canonical = coordinate_indices(groups_module, groups_module.canonical_layout())
    semantic, sampling = {}, {}
    for group, indices in canonical.items():
        vectors = [{client: value.index_select(0, indices) for client, value in batch.items()} for batch in flat]
        semantic[group] = [alignment_summary(batch, client_weights) for batch in vectors]
        sampling[group] = sampling_summary(vectors, client_weights)
    random_results = {}
    unchanged = set(groups_module.GROUPS) - set(RANDOMIZED_GROUPS)
    for seed in random_seeds:
        random_layout = groups_module.matched_random_layout(int(seed))
        random_indices = coordinate_indices(groups_module, random_layout)
        require(all(torch.equal(random_indices[group], canonical[group]) for group in unchanged),
                "MATCHED_CONTROL_UNCHANGED_GROUPS_DIFFER_FROM_REGISTERED_LAYOUT")
        require(all(random_indices[group].numel() == canonical[group].numel() for group in RANDOMIZED_GROUPS),
                "MATCHED_RANDOM_GROUP_SIZE_CHANGED")
        random_results[str(seed)] = {}
        for group in RANDOMIZED_GROUPS:
            indices = random_indices[group]
            random_results[str(seed)][group] = [alignment_summary(
                {client: value.index_select(0, indices) for client, value in batch.items()}, client_weights)
                for batch in flat]
    contrasts = {}
    for group in RANDOMIZED_GROUPS:
        observed = [row["weighted_pair_cosine"] for row in semantic[group]]
        control = [[row["weighted_pair_cosine"] for row in random_results[str(seed)][group]]
                   for seed in random_seeds]
        batch_excess = [None if observed[index] is None or finite_mean(row[index] for row in control) is None
                        else observed[index] - finite_mean(row[index] for row in control)
                        for index in range(len(flat))]
        observed_mean = finite_mean(observed)
        control_means = [finite_mean(row) for row in control]
        available_controls = [value for value in control_means if value is not None]
        contrasts[group] = dict(semantic_mean_pair_cosine=observed_mean,
            random_partition_means=control_means, random_mean_pair_cosine=finite_mean(control_means),
            mean_excess_pair_cosine=finite_mean(batch_excess), batch_excess_pair_cosines=batch_excess,
            batch_excess_sample_SD=sample_sd(batch_excess), random_partition_sample_SD=sample_sd(control_means),
            descriptive_fraction_random_means_ge_semantic=(sum(value >= observed_mean for value in available_controls)
                / len(available_controls) if available_controls and observed_mean is not None else None),
            inferential_p_value=None, unchanged_parameter_groups_excluded=True)
    return dict(status="COMPLETE_REPEATED_SOURCE_GRADIENT_DIAGNOSTICS", context=dict(context),
                groups=semantic, within_client_sampling=sampling, matched_random=random_results,
                semantic_random_contrasts=contrasts, random_partition_seeds=list(random_seeds),
                batches=len(flat), client_weights=dict(client_weights),
                unchanged_random_control_groups=sorted(unchanged),
                unchanged_group_equality_is_structural=True, optimizer_updates=0, target_data_reads=0,
                cosine_is_directional_not_energy=True, gradients_include_regularizer_or_control_terms=False)


def heldout_alignment(heldout_gradient_batches, train_gradient_batches, client_weights,
                      groups_module, *, context, random_seeds=RANDOM_PARTITION_SEEDS):
    """Align each pseudo-unseen source with the five-client aggregate at fixed theta.

    Both lists contain >=4 batches of client/source -> parameter -> gradient.
    Source labels can be used for this diagnostic after source-only selection.
    No held-out gradient is applied to the model or included in aggregation.
    """
    source_scope(context)
    require(context.get("auxiliary_cutoff") == 40 and context.get("dropout_disabled") is True,
            "COMMON_K40_EVAL_MODE_DIAGNOSTICS_REQUIRED")
    require(len(heldout_gradient_batches) == len(train_gradient_batches) >= MINIMUM_BATCHES,
            "MATCHED_FOUR_BATCH_SOURCE_AND_TRAIN_GRADIENTS_REQUIRED")
    require(len(random_seeds) >= 20 and len(set(random_seeds)) == len(random_seeds),
            "TWENTY_DISTINCT_MATCHED_PARTITIONS_REQUIRED")
    sources = set(heldout_gradient_batches[0])
    require(sources and not sources & set(client_weights)
            and all(set(batch) == sources for batch in heldout_gradient_batches)
            and all(set(batch) == set(client_weights) for batch in train_gradient_batches),
            "PSEUDO_UNSEEN_SOURCES_MUST_BE_DISJOINT_FROM_TRAIN_CLIENTS")
    train = [{client: flatten_gradients(value, groups_module) for client, value in batch.items()}
             for batch in train_gradient_batches]
    heldout = [{source: flatten_gradients(value, groups_module) for source, value in batch.items()}
               for batch in heldout_gradient_batches]
    aggregates = [sum(float(client_weights[client]) * gradient for client, gradient in
                      checked_vectors(batch, client_weights).items()) for batch in train]
    canonical = coordinate_indices(groups_module, groups_module.canonical_layout())
    random_indices = {str(seed): coordinate_indices(groups_module, groups_module.matched_random_layout(int(seed)))
                      for seed in random_seeds}
    unchanged = set(groups_module.GROUPS) - set(RANDOMIZED_GROUPS)
    require(all(torch.equal(indices[group], canonical[group])
                for indices in random_indices.values() for group in unchanged),
            "UNCHANGED_CONTROL_GROUP_IDENTITY_REQUIRED")
    results = {}
    for source in sorted(sources):
        semantic, controls = {}, {str(seed): {} for seed in random_seeds}
        for group, indices in canonical.items():
            rows = []
            for batch_index, aggregate in enumerate(aggregates):
                first = heldout[batch_index][source].index_select(0, indices)
                second = aggregate.index_select(0, indices)
                rows.append(dict(cosine=cosine(first, second), heldout_L2_norm=float(torch.linalg.vector_norm(first)),
                                 training_aggregate_L2_norm=float(torch.linalg.vector_norm(second)),
                                 dot_product=float(torch.dot(first, second))))
            semantic[group] = rows
        contrasts = {}
        for group in RANDOMIZED_GROUPS:
            for seed, layout in random_indices.items():
                indices = layout[group]
                controls[seed][group] = [cosine(heldout[index][source].index_select(0, indices),
                                               aggregate.index_select(0, indices))
                                          for index, aggregate in enumerate(aggregates)]
            observed = [row["cosine"] for row in semantic[group]]
            control = [controls[str(seed)][group] for seed in random_seeds]
            batch_excess = [None if observed[index] is None or finite_mean(row[index] for row in control) is None
                            else observed[index] - finite_mean(row[index] for row in control)
                            for index in range(len(aggregates))]
            semantic_mean = finite_mean(observed)
            random_means = [finite_mean(row) for row in control]
            available = [value for value in random_means if value is not None]
            contrasts[group] = dict(semantic_mean_affinity=semantic_mean,
                random_partition_mean_affinities=random_means, random_mean_affinity=finite_mean(random_means),
                mean_affinity_excess=finite_mean(batch_excess), batch_affinity_excesses=batch_excess,
                batch_affinity_excess_sample_SD=sample_sd(batch_excess),
                random_partition_affinity_sample_SD=sample_sd(random_means),
                descriptive_fraction_random_means_ge_semantic=(sum(value >= semantic_mean for value in available)
                    / len(available) if semantic_mean is not None and available else None), inferential_p_value=None)
        results[source] = dict(semantic=semantic, matched_random_affinities=controls,
                              semantic_random_affinity_contrasts=contrasts)
    return dict(status="COMPLETE_SOURCE_PSEUDO_UNSEEN_GRADIENT_ALIGNMENT", context=dict(context),
                sources=results, train_client_weights=dict(client_weights), batches=len(aggregates),
                random_partition_seeds=list(random_seeds), unchanged_random_control_groups=sorted(unchanged),
                unchanged_group_equality_is_structural=True, optimizer_updates=0, target_data_reads=0,
                pseudo_unseen_gradients_used_for_training=False,
                gradients_include_regularizer_or_control_terms=False)


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def collect_eval_gradients(model, client_indices, gradient_fn, *, sampling_seed,
                           batch_size=32, batches=MINIMUM_BATCHES):
    """gradient_fn(model, client, indices, auxiliary_cutoff=40) returns (g, support)."""
    require(batches >= MINIMUM_BATCHES and batch_size > 0, "REGISTERED_MULTIBATCH_PROBE_SUPPORT_REQUIRED")
    flags = {module: module.training for module in model.modules()}
    original = state_hash(model)
    outputs, supports = [], []
    try:
        model.eval()
        for batch_index in range(batches):
            gradients, batch_support = {}, {}
            for client in sorted(client_indices):
                indices = np.asarray(client_indices[client])
                require(indices.ndim == 1 and len(indices) > 0, "NONEMPTY_SOURCE_CLIENT_INDICES_REQUIRED")
                seed_text = f"fdg_eval_gradient_v1/{sampling_seed}/{batch_index}/{client}"
                seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "little")
                rng = np.random.default_rng(seed)
                selected = indices[rng.integers(0, len(indices), batch_size)]
                model.zero_grad(set_to_none=True)
                gradient, batch_support[client] = gradient_fn(model, client, selected, auxiliary_cutoff=40)
                gradients[client] = {name: value.detach().cpu().clone() for name, value in gradient.items()}
                require(not any(module.training for module in model.modules()), "GRADIENT_CALLBACK_REOPENED_TRAIN_MODE")
                require(batch_support[client].get("auxiliary_cutoff") == 40, "PROBE_CUTOFF_CHANGED")
            outputs.append(gradients)
            supports.append(batch_support)
        require(state_hash(model) == original, "SOURCE_DIAGNOSTICS_MUTATED_PARAMETERS_OR_BUFFERS")
    finally:
        for module, flag in flags.items():
            module.training = flag
        model.zero_grad(set_to_none=True)
    return outputs, supports


def average_ranks(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = np.empty(len(values), dtype=np.float64)
    first = 0
    while first < len(order):
        last = first + 1
        while last < len(order) and values[order[last]] == values[order[first]]:
            last += 1
        ranks[order[first:last]] = (first + last - 1) / 2 + 1
        first = last
    return ranks


def spearman(left, right):
    if len(left) < 3:
        return None
    first, second = average_ranks(left), average_ranks(right)
    if np.std(first) == 0 or np.std(second) == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def source_risk_association(records, *, feature_key="selection_excess_cosine",
                            risk_key="federation_penalty_mape_pp"):
    """Collapse overlapping fold contexts before source-level descriptive ranks."""
    require(bool(records), "SOURCE_PSEUDO_UNSEEN_RECORDS_REQUIRED")
    collapsed = defaultdict(list)
    for row in records:
        source_scope(row)
        feature, risk = row[feature_key], row[risk_key]
        require(math.isfinite(feature) and math.isfinite(risk), "FINITE_PAIRED_SOURCE_FEATURE_AND_RISK_REQUIRED")
        collapsed[row["seed"], row["pseudo_unseen_source"]].append((feature, risk))
    rows = [dict(seed=seed, pseudo_unseen_source=source,
                 feature=mean(value[0] for value in pairs), risk=mean(value[1] for value in pairs),
                 overlapping_fold_contexts=len(pairs)) for (seed, source), pairs in sorted(collapsed.items())]
    per_seed = {}
    for seed in sorted({row["seed"] for row in rows}):
        subset = [row for row in rows if row["seed"] == seed]
        leave_one = {}
        for source in sorted({row["pseudo_unseen_source"] for row in subset}):
            remaining = [row for row in subset if row["pseudo_unseen_source"] != source]
            leave_one[source] = spearman([row["feature"] for row in remaining], [row["risk"] for row in remaining])
        per_seed[str(seed)] = dict(sources=len(subset), spearman=spearman(
            [row["feature"] for row in subset], [row["risk"] for row in subset]), leave_one_source_out=leave_one)
    return dict(status="DESCRIPTIVE_SOURCE_PSEUDO_UNSEEN_ASSOCIATION", per_seed=per_seed,
                collapsed_records=rows, original_contexts=len(records), inferential_p_value=None,
                overlapping_training_contexts_remain_dependent=True, target_data_reads=0,
                feature_key=feature_key, risk_key=risk_key)


@dataclass(frozen=True)
class F1Thresholds:
    minimum_seeds: int = 2
    minimum_source_contexts_per_seed: int = 3
    minimum_repeat_fraction: float = 2 / 3
    minimum_gap_mape_pp: float = 0.2
    minimum_route_effect_abs_cosine: float = 0.05
    sampling_SD_multiplier: float = 2.0
    maximum_association_spearman: float = -0.5


def f1_gate(records, association, *, thresholds=F1Thresholds()):
    """Evaluate preregistered source evidence without filling missing controls.

    Each record must contain seed, source_context, strong_federated_gap_mape_pp,
    selection_excess_cosine, selection_batch_SD and the gaps remaining after
    matched FedProx and SCAFFOLD. Gaps are source pseudo-unseen risk minus its
    matched strong centralized reference. The gate is a screening decision.
    """
    for row in records:
        source_scope(row)
        for field in ("strong_federated_gap_mape_pp", "selection_excess_cosine", "selection_batch_SD"):
            require(field in row and math.isfinite(row[field]), "FINITE_F1_EVIDENCE_REQUIRED/" + field)
        require(row["selection_batch_SD"] >= 0, "NONNEGATIVE_BATCH_SAMPLING_SD_REQUIRED")
        for field in ("fedprox_residual_gap_mape_pp", "scaffold_residual_gap_mape_pp"):
            require(row.get(field) is None or math.isfinite(row[field]), "FINITE_OR_MISSING_CONTROL_GAP_REQUIRED")
    require(association.get("target_data_reads", 0) == 0, "SOURCE_ONLY_ASSOCIATION_REQUIRED")
    seeds = sorted({row["seed"] for row in records})
    per_seed = {}
    registered_contexts = []
    qualified_by_seed = []
    for seed in seeds:
        subset = [row for row in records if row["seed"] == seed]
        require(len({row["source_context"] for row in subset}) == len(subset),
                "ONE_PAIRED_GATE_RECORD_PER_SEED_SOURCE_CONTEXT_REQUIRED")
        count = len(subset)
        registered_contexts.append({row["source_context"] for row in subset})
        required = math.ceil(count * thresholds.minimum_repeat_fraction)
        gap_count = sum(row.get("strong_federated_gap_mape_pp", -math.inf) >= thresholds.minimum_gap_mape_pp
                        for row in subset)
        bounds = [max(thresholds.minimum_route_effect_abs_cosine,
                      thresholds.sampling_SD_multiplier * row["selection_batch_SD"]) for row in subset]
        positive = sum(row["selection_excess_cosine"] > bound for row, bound in zip(subset, bounds))
        mechanism_direction = 1 if positive >= required else 0
        supported_controls = [row for row in subset if row.get("fedprox_residual_gap_mape_pp") is not None
                              and row.get("scaffold_residual_gap_mape_pp") is not None]
        controls = len(supported_controls) >= required
        residual_count = sum(min(row["fedprox_residual_gap_mape_pp"], row["scaffold_residual_gap_mape_pp"])
                             >= thresholds.minimum_gap_mape_pp for row in supported_controls)
        qualified = {row["source_context"] for row, bound in zip(subset, bounds)
                     if row["strong_federated_gap_mape_pp"] >= thresholds.minimum_gap_mape_pp
                     and row["selection_excess_cosine"] > bound
                     and row.get("fedprox_residual_gap_mape_pp") is not None
                     and row.get("scaffold_residual_gap_mape_pp") is not None
                     and min(row["fedprox_residual_gap_mape_pp"], row["scaffold_residual_gap_mape_pp"])
                     >= thresholds.minimum_gap_mape_pp}
        qualified_by_seed.append(qualified)
        related = association.get("per_seed", {}).get(str(seed), {})
        rank = related.get("spearman")
        leave_one = list(related.get("leave_one_source_out", {}).values())
        per_seed[str(seed)] = dict(source_contexts=count, required_repetitions=required,
            enough_contexts=count >= thresholds.minimum_source_contexts_per_seed,
            strong_federated_gap_repeats=gap_count >= required,
            semantic_difference_exceeds_sampling_noise=mechanism_direction != 0,
            mechanism_direction=mechanism_direction,
            matched_generic_controls_available=controls,
            generic_controls_leave_repeated_gap=controls and residual_count >= required,
            jointly_qualified_source_contexts=sorted(qualified),
            same_context_gap_effect_and_generic_residual=len(qualified) >= required,
            source_error_association=(rank is not None and rank <= thresholds.maximum_association_spearman
                                      and bool(leave_one) and all(value is not None and value < 0 for value in leave_one)))
    conditions = [value for row in per_seed.values() for value in row.values() if isinstance(value, bool)]
    directions = {row["mechanism_direction"] for row in per_seed.values()}
    repeated_direction = len(directions) == 1 and 0 not in directions
    same_contexts = bool(registered_contexts) and all(value == registered_contexts[0] for value in registered_contexts)
    repeated_contexts = set.intersection(*qualified_by_seed) if qualified_by_seed else set()
    required_cross_seed = math.ceil(len(registered_contexts[0]) * thresholds.minimum_repeat_fraction) if same_contexts else None
    repeated_joint_support = same_contexts and len(repeated_contexts) >= required_cross_seed
    passed = (len(seeds) >= thresholds.minimum_seeds and bool(conditions) and all(conditions)
              and repeated_direction and repeated_joint_support)
    return dict(status="F1_SOURCE_GATE_MET" if passed else "F1_SOURCE_GATE_NOT_MET",
                passed=passed, thresholds=asdict(thresholds), per_seed=per_seed,
                seeds=len(seeds), mechanism_direction_repeats_across_seeds=repeated_direction,
                registered_source_contexts_match_across_seeds=same_contexts,
                jointly_qualified_contexts_repeated_across_seeds=sorted(repeated_contexts),
                joint_support_repeats_across_seeds=repeated_joint_support,
                target_data_reads=0, new_algorithm_training_authorized_by_this_function=False,
                interpretation="source_screening_gate_with_dependent_contexts_no_causal_or_target_guarantee")
