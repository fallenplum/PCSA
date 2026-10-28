"""Frozen source-stratified physical-cell and protocol-group splits.

Only static census dictionaries are accepted.  Support qualification is a
boolean decision made upstream; this module has no target/cache file access.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import itertools
import json

import numpy as np

from .metadata import CATEGORY_FIELDS, NUMERIC_FIELDS


ROLES = ("train", "val", "test")
TARGET = {"train": .7, "val": .1, "test": .2}
TARGET_EXACT = {"train": Fraction(7, 10), "val": Fraction(1, 10), "test": Fraction(2, 10)}
MIN_GROUPS = {"train": 15, "val": 4, "test": 6}
MIN_CELLS = {"train": 30, "val": 8, "test": 12}
RATIO_BOUNDS = {"train": (.6, .8), "val": (.05, .2), "test": (.15, .3)}


def _static_rows(rows):
    """Copy a strict allow-list so even supplied target/error fields are ignored."""
    allowed = ("battery_id", "source_dataset", "physical_cell_id", "split_group_id",
               "protocol_family", "cathode_family") + NUMERIC_FIELDS
    result = [{key: row.get(key) for key in allowed} for row in rows if row.get("eligible", True)]
    if len({row["battery_id"] for row in result}) != len(result):
        raise ValueError("DUPLICATE_CENSUS_BATTERY_ID")
    for row in result:
        if not all(row.get(key) for key in allowed[:4]):
            raise ValueError("MISSING_SPLIT_OR_PHYSICAL_IDENTITY")
    return sorted(result, key=lambda row: row["battery_id"])


def _group_rows(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["split_group_id"]].append(row)
    return dict(sorted(result.items()))


def _assignment(groups, rng, nt, nv, *, first_test=None):
    names = np.asarray(list(groups), dtype=str)
    if first_test is None:
        order = list(rng.permutation(names))
        test = order[:nt]
        val = order[nt:nt + nv]
        train = order[nt + nv:]
    else:
        # G2 test draws only G1 non-test groups. G2 val may contain G1 test.
        available = np.asarray([name for name in names if name not in first_test], dtype=str)
        test = list(rng.permutation(available)[:nt])
        remaining = np.asarray([name for name in names if name not in test], dtype=str)
        order = list(rng.permutation(remaining))
        val, train = order[:nv], order[nv:]
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def _validate_assignment(assignment, groups):
    reasons = []
    rows = {role: [row for group in assignment[role] for row in groups[group]] for role in ROLES}
    total = sum(len(values) for values in rows.values())
    for role in ROLES:
        if len(assignment[role]) < MIN_GROUPS[role]:
            reasons.append(role + "_minimum_groups")
        if len(rows[role]) < MIN_CELLS[role]:
            reasons.append(role + "_minimum_cells")
        ratio = len(rows[role]) / total if total else 0
        low, high = RATIO_BOUNDS[role]
        if ratio < low - 1e-12 or ratio > high + 1e-12:
            reasons.append(role + "_cell_ratio")
    physical = {role: {row["physical_cell_id"] for row in rows[role]} for role in ROLES}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(assignment[left]) & set(assignment[right]):
            reasons.append("split_group_overlap")
        if physical[left] & physical[right]:
            reasons.append("physical_cell_overlap")
    train = rows["train"]
    for role in ("val", "test"):
        for field in CATEGORY_FIELDS:
            known = {row.get(field) for row in train}
            if any(row.get(field) not in known for row in rows[role]):
                reasons.append(role + "_unseen_core_category_" + field)
        for row in rows[role]:
            comparable = [other for other in train if other["protocol_family"] == row["protocol_family"]]
            for field in NUMERIC_FIELDS:
                value = row.get(field)
                if value is None:
                    continue
                reference = [other[field] for other in comparable if other.get(field) is not None]
                if not reference:
                    reasons.append(role + "_missing_train_factor_" + field)
                elif value < min(reference) - 1e-12 or value > max(reference) + 1e-12:
                    reasons.append(role + "_outside_train_range_" + field)
    # Exact rational proportions implement the required earliest-index tie break;
    # floating accumulation can spuriously distinguish equal cell-count scores.
    objective = sum(abs(Fraction(len(rows[role]), total) - TARGET_EXACT[role])
                    for role in ROLES) if total else float("inf")
    return sorted(set(reasons)), objective


def _source_search_state(rows, candidate_budget):
    groups = _group_rows(rows)
    n = len(groups)
    nv, nt = max(4, round(.1 * n)), max(6, round(.2 * n))
    output = {"candidate_budget": candidate_budget, "candidate_count": 0, "feasible_dual_count": 0,
              "feasible_single_count": 0, "eligible_cells": len(rows), "eligible_groups": n,
              "group_counts": {"train": n - nv - nt, "val": nv, "test": nt},
              "rejection_counts": {}, "selected_candidate_index": None,
              "selected_single_candidate_index": None}
    if len(rows) < 50 or n < 25 or n - nv - nt < 15 or n - nt < nt + nv:
        output["status"] = "BELOW_MINIMUM_SOURCE_SUPPORT"
        return output
    output["status"] = "SEARCH_PENDING"
    return output


def _search_global(rows, sources, seed, candidate_budget):
    """Generate at most 4096 GLOBAL candidates with a common candidate index."""
    by_source = {source: [row for row in rows if row["source_dataset"] == source] for source in sources}
    groups = {source: _group_rows(by_source[source]) for source in sources}
    states = {source: _source_search_state(by_source[source], candidate_budget) for source in sources}
    active = [source for source in sources if states[source]["status"] == "SEARCH_PENDING"]
    rng = np.random.default_rng(seed)
    rejected = {source: Counter() for source in sources}
    candidates = []
    for index in range(candidate_budget):
        candidate = {}
        for source in active:
            state = states[source]
            nv, nt = state["group_counts"]["val"], state["group_counts"]["test"]
            first = _assignment(groups[source], rng, nt, nv)
            second = _assignment(groups[source], rng, nt, nv, first_test=set(first["test"]))
            first_reasons, first_score = _validate_assignment(first, groups[source])
            second_reasons, second_score = _validate_assignment(second, groups[source])
            state["candidate_count"] += 1
            single_ok = not first_reasons
            reasons = ["G1/" + reason for reason in first_reasons] + ["G2/" + reason for reason in second_reasons]
            if set(first["test"]) & set(second["test"]):
                reasons.append("G1_G2_test_overlap")
            dual_ok = not reasons
            state["feasible_single_count"] += int(single_ok)
            state["feasible_dual_count"] += int(dual_ok)
            rejected[source].update(set(reasons))
            candidate[source] = {"G1": first, "G2": second, "single_ok": single_ok,
                                 "dual_ok": dual_ok, "single_score": first_score,
                                 "dual_score": first_score + second_score}
        if active:
            candidates.append(candidate)
    for source, state in states.items():
        state["rejection_counts"] = dict(sorted(rejected[source].items()))
        if source in active:
            state["status"] = "DUAL_FEASIBLE" if state["feasible_dual_count"] else (
                "SINGLE_ONLY" if state["feasible_single_count"] else "NO_FEASIBLE_CANDIDATE")

    # First retain the largest source subset admitting a common feasible global
    # candidate. Equal-size subsets use lexical source order, fixed before scores.
    # Reuse the same candidate pool: this fallback never draws extra splits.
    for kind in ("dual", "single"):
        available = [source for source in active if states[source]["feasible_" + kind + "_count"]]
        for size in range(len(available), 0, -1):
            for included in itertools.combinations(available, size):
                feasible = [(sum(candidate[source][kind + "_score"] for source in included), index)
                            for index, candidate in enumerate(candidates)
                            if all(candidate[source][kind + "_ok"] for source in included)]
                if not feasible:
                    continue
                score, chosen = min(feasible, key=lambda item: (item[0], item[1]))
                for source in included:
                    states[source]["selected_candidate_index"] = chosen
                return states, candidates[chosen], list(included), kind, {
                    "candidate_count": len(candidates), "selected_candidate_index": chosen,
                    "selected_objective": float(score), "selected_objective_exact": str(score),
                    "earliest_feasible_candidate_index": min(item[1] for item in feasible),
                    "global_feasible_count_for_final_sources": len(feasible),
                    "candidate_source_order": active,
                    "source_subset_rule": "maximum feasible source count, then lexical source order; same global candidate pool"}
    return states, {}, [], "none", {"candidate_count": len(candidates),
         "selected_candidate_index": None, "global_feasible_count_for_final_sources": 0,
         "selected_objective": None, "candidate_source_order": active}


def _random_physical_split(rows, seed):
    rng = np.random.default_rng(seed)
    result = {role: [] for role in ROLES}
    for source in sorted({row["source_dataset"] for row in rows}):
        physical = defaultdict(list)
        for row in rows:
            if row["source_dataset"] == source:
                physical[row["physical_cell_id"]].append(row["battery_id"])
        order = list(rng.permutation(np.asarray(sorted(physical), dtype=str)))
        nv, nt = max(1, round(.1 * len(order))), max(1, round(.2 * len(order)))
        assigned = {"test": order[:nt], "val": order[nt:nt + nv], "train": order[nt + nv:]}
        for role in ROLES:
            result[role].extend(bid for pid in assigned[role] for bid in physical[pid])
    return {role: sorted(result[role]) for role in ROLES}


def _support(splits, rows):
    by_id = {row["battery_id"]: row for row in rows}
    output = {}
    for name, split in splits.items():
        role_rows = {role: [by_id[bid] for bid in split[role]] for role in ROLES}
        source_summary = {}
        distances = []
        for source in sorted({row["source_dataset"] for row in rows}):
            total = sum(row["source_dataset"] == source for row in rows)
            source_summary[source] = {}
            for role in ROLES:
                subset = [row for row in role_rows[role] if row["source_dataset"] == source]
                source_summary[source][role] = {"cells": len(subset),
                    "physical_cells": len({row["physical_cell_id"] for row in subset}),
                    "groups": len({row["split_group_id"] for row in subset}),
                    "cell_fraction": len(subset) / total}
            training = [row for row in role_rows["train"] if row["source_dataset"] == source]
            training_groups = _group_rows(training)
            if name == "R":
                tested = [row for row in role_rows["test"] if row["source_dataset"] == source]
                for label, seen in (("train_seen_group", True), ("train_unseen_group", False)):
                    subset = [row for row in tested if (row["split_group_id"] in training_groups) == seen]
                    source_summary[source]["test_" + label] = {"cells": len(subset),
                        "groups": len({row["split_group_id"] for row in subset}),
                        "ids": [row["battery_id"] for row in subset]}
                continue
            for role in ("val", "test"):
                heldout = _group_rows([row for row in role_rows[role] if row["source_dataset"] == source])
                for gid, members in heldout.items():
                    # Keep each cell description within a coarse group; common
                    # pair/policy factors should normally be identical within it.
                    cell_descriptions = []
                    for row in members:
                        comparable = [other for other in training if other["protocol_family"] == row["protocol_family"]]
                        exact, new, available = [], [], []
                        scales = {}
                        for field in NUMERIC_FIELDS:
                            reference = [other[field] for other in comparable if other.get(field) is not None]
                            if row.get(field) is None or not reference:
                                continue
                            available.append(field)
                            mean = np.mean(reference)
                            std = float(np.std(reference))
                            scales[field] = std if std > 0 else 1.
                            (exact if any(abs(float(row[field]) - value) <= 1e-12 for value in reference) else new).append(field)
                        nearest, nearest_dims = None, []
                        for other in comparable:
                            dims = [field for field in available if other.get(field) is not None]
                            if not dims:
                                continue
                            distance = float(np.sqrt(np.mean([((row[field] - other[field]) / scales[field]) ** 2 for field in dims])))
                            if nearest is None or distance < nearest:
                                nearest, nearest_dims = distance, dims
                        cell_descriptions.append({"exact_seen_level_fields": exact,
                            "within_range_new_value_fields": new, "nearest_protocol_distance": nearest,
                            "distance_dimensions": nearest_dims})
                    distances.append({"source_dataset": source, "role": role, "split_group_id": gid,
                         "cells": len(members), "descriptions": cell_descriptions})
        output[name] = {"by_source": source_summary, "protocol_support": distances}
    return output


def assert_split_invariants(splits, rows):
    rows = _static_rows(rows)
    by_id = {row["battery_id"]: row for row in rows}
    for name, split in splits.items():
        ids = {role: set(split[role]) for role in ROLES}
        if any(ids[left] & ids[right] for left, right in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise AssertionError("BATTERY_ROLE_OVERLAP")
        if set.union(*ids.values()) != set(by_id):
            raise AssertionError("SPLIT_COHORT_MISMATCH")
        physical = {role: {by_id[bid]["physical_cell_id"] for bid in ids[role]} for role in ROLES}
        if any(physical[left] & physical[right] for left, right in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise AssertionError("PHYSICAL_ROLE_OVERLAP")
        if name != "R":
            for source in sorted({row["source_dataset"] for row in rows}):
                source_rows = [row for row in rows if row["source_dataset"] == source]
                assignment = {role: sorted({by_id[bid]["split_group_id"] for bid in ids[role]
                                           if by_id[bid]["source_dataset"] == source}) for role in ROLES}
                reasons, _ = _validate_assignment(assignment, _group_rows(source_rows))
                if reasons:
                    raise AssertionError("GROUP_SPLIT_INVALID:" + ",".join(reasons))
    if "G1" in splits and "G2" in splits:
        first = {by_id[bid]["split_group_id"] for bid in splits["G1"]["test"]}
        second = {by_id[bid]["split_group_id"] for bid in splits["G2"]["test"]}
        if first & second:
            raise AssertionError("G1_G2_TEST_GROUP_OVERLAP")


def generate_splits(rows, seed=20261028, candidate_budget=4096, random_seed=20261030):
    """Return ({R/G1/G2: {train/val/test: IDs}}, static-support-and-search-lock).

    Each global candidate contains all sources in sorted order. A single common
    candidate index minimizes the objective over both Gs, all retained sources,
    and all roles. Single-G fallback is fixed before training or score readout.
    """
    if not 1 <= candidate_budget <= 4096:
        raise ValueError("CANDIDATE_BUDGET_OUTSIDE_FROZEN_LIMIT")
    static = _static_rows(rows)
    sources = sorted({row["source_dataset"] for row in static})
    searches, selected, included, kind, global_search = _search_global(static, sources, seed, candidate_budget)
    names = ("G1", "G2") if kind == "dual" else ("G1",) if kind == "single" else ()
    cohort = [row for row in static if row["source_dataset"] in included]
    splits = {}
    if cohort:
        splits["R"] = _random_physical_split(cohort, random_seed)
        for name in names:
            split = {role: [] for role in ROLES}
            for source in included:
                assignment = selected[source][name]
                groups = _group_rows([row for row in cohort if row["source_dataset"] == source])
                for role in ROLES:
                    split[role].extend(row["battery_id"] for gid in assignment[role] for row in groups[gid])
            splits[name] = {role: sorted(split[role]) for role in ROLES}
        assert_split_invariants(splits, cohort)
    fingerprint = hashlib.sha256(json.dumps(static, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    support = {"status": "DUAL_G" if kind == "dual" else "SINGLE_G_PILOT" if kind == "single" else "NO_VALID_G",
               "seed": seed, "random_seed": random_seed, "source_order": sources,
               "global_candidate_budget": candidate_budget, "global_search": global_search, "source_search": searches,
               "included_sources": included, "excluded_sources": [source for source in sources if source not in included],
               "cohort_ids": sorted(row["battery_id"] for row in cohort),
               "static_input_sha256": fingerprint, "future_values_read": False,
               "candidate_tie_break": "minimum summed cell-ratio absolute deviation, then earliest candidate index",
               "candidate_objective_arithmetic": "exact fractions of integer cell counts and 7/10,1/10,2/10 targets",
               "range_interpretation": "same source and protocol family marginal min-max only; no convex-hull/density guarantee",
               "distance_interpretation": "train-only population standard deviation; pairwise shared legal dimensions; root mean squared standardized distance",
               "splits": _support(splits, cohort)}
    return splits, support
