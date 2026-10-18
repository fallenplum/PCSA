"""One frozen, zero-training sensitivity audit of the eight existing D models.

`prepare` binds code, protocol, selected checkpoints, prior receipts, frozen data
and scaler identities without running any forward pass. `run` requires that
manifest unchanged. Dense predictions/labels, identities and donor maps remain
private. These interventions diagnose sensitivity, not causal mechanisms or
new deployable models. In particular D-without-residual is not A.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_n36_reference_modulation as prior
import analyze_n36_level_shape as decomposition
from finalize_n36_reference_modulation import enrich_rows
from finalize_n36_mechanism_attribution import independent_summary, assert_summary
from src.models.n36_reference_modulation.model import condition_raw
from verify_n36_retrospective_cache import load_task_data

PUBLIC = ROOT / "results/n36_d_frozen_sensitivity"
PRIVATE = ROOT / ".cache/n36_d_frozen_sensitivity/attempt2"
MANIFEST = PUBLIC / "MANIFEST.json"
MODES = ("original_reference", "source_mean_reference", "matched_reference", "residual_off")
SLICES = ("full_future", "window_100_150", "tau50", "tau100", "tau200", "tau400")
METRICS = tuple(m for m in decomposition.METRICS if not m.startswith("oracle_"))
MATCHING = {
    "candidate_pool": "same_phase_same_evaluated_domain_other_battery",
    "distance": "mean_squared_source_standardized_8_SOH_prefix_features",
    "reference_features_used_for_matching": False,
    "support": "donor_prefix_valid_mask_superset_of_recipient_valid_mask",
    "tie": "smallest_lexicographic_battery_id_then_original_index",
    "threshold": None, "randomness": "none_deterministic", "singleton": "unavailable_no_replacement",
    "future_labels_life_length_error_or_model_output_used": False,
}


def array_sha(values):
    digest = hashlib.sha256()
    for value in values:
        value = np.asarray(value)
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def donor_map(soh_z, masks, ids, domains):
    """No target, future-length, lifetime or prediction argument is accepted."""
    z, mask = np.asarray(soh_z, dtype=np.float64), np.asarray(masks)
    ids, domains = list(map(str, ids)), list(map(str, domains))
    if z.shape != (len(ids), 8) or mask.shape != (len(ids), 100) or len(domains) != len(ids):
        raise ValueError("INVALID_MATCHING_INPUT_SHAPES")
    if not np.isfinite(z).all() or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("INVALID_PREFIX_MATCHING_INPUT")
    if len(set(zip(domains, ids))) != len(ids):
        raise ValueError("DUPLICATE_DOMAIN_BATTERY_ID")
    mask = mask.astype(bool)
    donor = np.full(len(ids), -1, dtype=np.int64)
    distance = np.full(len(ids), np.nan, dtype=np.float64)
    for i in range(len(ids)):
        candidates = [j for j in range(len(ids)) if ids[j] != ids[i] and domains[j] == domains[i]
                      and np.all(~mask[i] | mask[j])]
        if candidates:
            selected = min(candidates, key=lambda j: (float(np.mean((z[i] - z[j]) ** 2)), ids[j], j))
            donor[i], distance[i] = selected, float(np.mean((z[i] - z[selected]) ** 2))
    return donor, distance


def reference_deviation(reference, mean, std, low, high):
    x = np.asarray(reference, dtype=np.float64)
    mean, std, low, high = (np.asarray(v, dtype=np.float64) for v in (mean, std, low, high))
    if x.ndim != 2 or x.shape[1] != 45 or any(v.shape != (45,) for v in (mean, std, low, high)):
        raise ValueError("INVALID_REFERENCE_DEVIATION_SHAPES")
    if not all(np.isfinite(v).all() for v in (x, mean, std, low, high)) or np.any(std <= 0):
        raise ValueError("INVALID_SOURCE_REFERENCE_DISTRIBUTION")
    z = (x - mean) / std
    return {"reference_rms_z": np.sqrt(np.mean(z * z, axis=1)),
            "reference_max_abs_z": np.max(np.abs(z), axis=1),
            "reference_outside_source_range_fraction": np.mean((x < low) | (x > high), axis=1)}


class FrozenDIntervention(nn.Module):
    """Keep every trained D parameter; replace only the condition RAW summary.

    Only temporary hooks on the original D graph are used. Its parameter
    requires_grad flags are preserved because changing them switches a GPU
    numerical path even inside no_grad. Weights are nevertheless frozen:
    every call is inside no_grad, no optimizer exists, and state hashes must
    remain unchanged. D's original forward/history/pool/head are reused.
    """

    def __init__(self, model):
        super().__init__()
        if model.modulation_arm != "D":
            raise ValueError("EXISTING_D_REQUIRED")
        self.model = model
        self.model.eval()

    @property
    def query_positions(self):
        return self.model.query_positions

    def forward(self, curves, physical, mask, anchor, *, mode="original_reference", reference_z=None):
        if mode not in MODES:
            raise ValueError("UNREGISTERED_INTERVENTION")
        model = self.model
        if mode == "matched_reference":
            if reference_z is None or reference_z.shape != (curves.shape[0], 45):
                raise ValueError("MATCHED_REFERENCE_Z_REQUIRED")
            if not torch.isfinite(reference_z).all():
                raise ValueError("NONFINITE_MATCHED_REFERENCE")
        elif reference_z is not None:
            raise ValueError("REFERENCE_OVERRIDE_ONLY_FOR_MATCHED_MODE")
        handles, captured = [], {}

        def replace_reference(_module, inputs):
            normalized = inputs[0].clone()
            normalized[:, :45] = (0 if mode == "source_mean_reference" else reference_z.to(normalized))
            captured["condition_input"] = normalized
            return (normalized,)

        def remove_residual(_module, _inputs, output):
            return torch.zeros_like(output)

        try:
            if mode in {"source_mean_reference", "matched_reference"}:
                handles.append(model.condition_mlp.register_forward_pre_hook(replace_reference))
            elif mode == "residual_off":
                handles.append(model.interaction_up.register_forward_hook(remove_residual))
            with torch.no_grad():
                prediction, reps = model(curves, physical, mask, anchor)
            # Reps describe the actual MLP input after the temporary hook.
            if "condition_input" in captured:
                reps["condition_input"] = captured["condition_input"]
            return prediction, reps
        finally:
            for handle in handles:
                handle.remove()


def bound_manifest(protocol):
    protocol = protocol.resolve()
    if not protocol.is_relative_to(ROOT) or not protocol.is_file():
        raise RuntimeError("REVIEWABLE_LOCAL_PROTOCOL_REQUIRED")
    lock, lock_sha = prior.verify_lock()
    old_data_lock = json.loads((ROOT / "configs/N36_LOCK.json").read_text(encoding="utf-8"))
    units = []
    for unit in lock["units"]:
        if unit["arm"] != "D":
            continue
        source = prior.checked_receipt(unit, lock_sha, "source")
        inner = prior.checked_receipt(unit, lock_sha, "inner")
        if inner.get("selected_state_hash") != source.get("selected_state_hash"):
            # Older source receipt uses selected_state_hash too; fail closed.
            raise RuntimeError("SOURCE_INNER_SELECTED_D_IDENTITY_MISMATCH")
        units.append({**unit,
                      "source_receipt_sha256": prior.sha(prior.public_run(unit) / "source_receipt.json"),
                      "inner_receipt_sha256": prior.sha(prior.public_run(unit) / "inner_receipt.json"),
                      "selected_checkpoint_sha256": source["private_artifact_sha256"]["selected.pt"],
                      "selected_state_hash": source["selected_state_hash"],
                      "source_prediction_sha256": source["private_artifact_sha256"]["source_validation/predictions_labels_masks.npz"],
                      "inner_prediction_sha256": inner["private_artifact_sha256"]["inner/predictions_labels_masks.npz"],
                      "condition_stats_sha256": source["condition_stats_sha256"],
                      "scaler_sha256": source["private_artifact_sha256"]["source_train_scaler.npz"]})
    if len(units) != 8:
        raise RuntimeError("EXACT_EIGHT_FROZEN_D_MODELS_REQUIRED")
    amendment = ROOT / "report/n36_d_frozen_sensitivity/ENGINEERING_AMENDMENT.md"
    archived_manifest = PUBLIC / "MANIFEST_ATTEMPT_1.json"
    if not amendment.is_file() or not archived_manifest.is_file():
        raise RuntimeError("ATTEMPT1_ARCHIVE_AND_ENGINEERING_AMENDMENT_REQUIRED")
    files = [Path(__file__), ROOT / "tests/test_n36_d_frozen_sensitivity.py", protocol, amendment,
             PUBLIC / "ENGINEERING_REPLAY_AUDIT.json",
             ROOT / "scripts/analyze_n36_level_shape.py", ROOT / "scripts/finalize_n36_reference_modulation.py",
             ROOT / "scripts/finalize_n36_mechanism_attribution.py"]
    return {"status": "FROZEN_READY_ZERO_TRAINING_D_SENSITIVITY",
            "old_lock_sha256": lock_sha, "code_protocol_sha256": {prior.rel(p): prior.sha(p) for p in files},
            "execution_attempt": 2, "attempt1_manifest_sha256": prior.sha(archived_manifest),
            "attempt1_accounting": {"completed_model_phase_units": 2, "failed_original_replay_units": 1,
                                    "four_mode_forward_batches": 36, "original_only_engineering_forward_batches": 14,
                                    "optimizer_updates": 0, "partial_private_artifacts_preserved": True},
            "original_frozen_source_sha256": lock["source_code_sha256"],
            "data_contracts": {prior.taskname(task): {
                key: old_data_lock["source_contracts"][prior.taskname(task)][key]
                for key in ("task", "split_audit", "corpus_sha256", "stats_sha256")}
                for task in prior.TASKS},
            "units": units, "modes": list(MODES), "phases": ["source_validation", "inner"],
            "matching": MATCHING, "slices": list(SLICES),
            "prediction_replay_atol_encoded": 1e-6, "prediction_replay_metric_atol_pp": 1e-7,
            "source_distribution": "old source-train means/stds, observed source-train per-feature min/max; no thresholds fitted on inner",
            "scoring": "old L future mask and true SOH>.01; equal battery within domain; equal task/domain/seed",
            "mse_decomposition": "per-battery per-seed full-future mean error b; full MSE=b^2+residual MSE; window cross term retained",
            "paired_cohort": "all four interventions compared on donor-compatible recipients; original full cohort separately retained",
            "new_optimizer_updates": 0, "new_training_fits": 0, "outer_assessments": 0,
            "synthetic_acceptance": {"tests": 15, "optimizer_updates": 0, "real_data_used": False},
            "boundary": "sensitivity only; interventions may be OOD; D-residual-off is not A; source validation is selected-model data not OOF"}


def prepare(protocol):
    manifest = bound_manifest(protocol)
    if MANIFEST.exists():
        if json.loads(MANIFEST.read_text(encoding="utf-8")) != manifest:
            archived = PUBLIC / "MANIFEST_ATTEMPT_1.json"
            if archived.is_file() and MANIFEST.read_bytes() == archived.read_bytes() and manifest.get("execution_attempt") == 2:
                # Explicit engineering amendment, not an outcome-based change.
                prior.jwrite(MANIFEST, manifest)
            else:
                raise RuntimeError("EXISTING_MANIFEST_DIFFERS_DO_NOT_OVERWRITE")
    else:
        prior.jwrite(MANIFEST, manifest)
    return {"status": manifest["status"], "manifest_sha256": prior.sha(MANIFEST),
            "models": len(manifest["units"]), "forward_calls": 0, "optimizer_updates": 0}


def collect_conditions(dataset, stats):
    arrays, masks, ids, domains = [], [], [], []
    for start in range(0, len(dataset), 32):
        rows = dataset.rows[start:start + 32]
        values = condition_raw(torch.stack([r["curves"] for r in rows]),
                               torch.stack([r["physical"] for r in rows]),
                               torch.stack([r["cycle_mask"] for r in rows]),
                               stats["physical_mean"], stats["physical_std"])
        arrays.append(values.detach().cpu().numpy())
        masks.append(torch.stack([r["cycle_mask"] for r in rows]).numpy())
        ids.extend(r["battery_id"] for r in rows)
        domains.extend(r["dataset"] for r in rows)
    return np.concatenate(arrays), np.concatenate(masks), np.asarray(ids), np.asarray(domains)


def infer_modes(wrapper, dataset, normalized, donors, device):
    predictions = {mode: [] for mode in MODES}
    model = wrapper.model
    with torch.no_grad():
        loader = prior.make_loader(dataset, device)
        at = 0
        for raw in loader:
            batch = prior.original.bdev(raw, device)
            count = len(batch["curves"])
            selected = donors[at:at + count].copy()
            # Unavailable donor rows get own reference only as a private
            # computational placeholder, then NaN and exclusion from scoring.
            selected[selected < 0] = np.arange(at, at + count)[selected < 0]
            reference_z = torch.as_tensor(normalized[selected, :45], device=device, dtype=torch.float32)
            for mode in MODES:
                query, _ = wrapper(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"],
                                   mode=mode, reference_z=reference_z if mode == "matched_reference" else None)
                if not torch.isfinite(query).all():
                    raise RuntimeError("NONFINITE_INTERVENTION_QUERY")
                full = prior.original.n1a.interpolate_queries(query.float(), model.query_positions.float(), 5000)
                predictions[mode].append(full.cpu().numpy())
            at += count
    result = {mode: np.concatenate(values) for mode, values in predictions.items()}
    result["matched_reference"][donors < 0] = np.nan
    return result


def summarize_metric_rows(rows):
    keys = ("phase", "task", "outer_fold", "inner_holdout", "evaluated_domain", "seed", "cohort", "intervention", "slice")
    output = []
    for metadata, group in decomposition.grouped(rows, keys):
        supported = [r for r in group if r["valid_points"] > 0]
        values = {name: decomposition.mean(r[name] for r in supported) for name in METRICS}
        output.append({**metadata, "cohort_battery_count": len(group), "supported_battery_count": len(supported),
                       "valid_points": sum(r["valid_points"] for r in supported), **values,
                       "rms_bias": math.sqrt(values["level_mse"]) if supported else float("nan"),
                       "max_identity_error": max((r["identity_error"] for r in supported), default=float("nan"))})
    return output


def equal_domain_overall(rows):
    """Average domain summaries within each task, then four tasks, then seeds."""
    selected = []
    keys = ("phase", "seed", "cohort", "intervention", "slice")
    for meta, group in decomposition.grouped(rows, keys):
        tasks = defaultdict(list)
        for row in group:
            tasks[row["task"]].append(row)
        if len(tasks) != 4:
            raise RuntimeError("OVERALL_REQUIRES_ALL_FOUR_TASKS")
        values = {m: decomposition.mean(decomposition.mean(r[m] for r in domain_rows)
                                        for domain_rows in tasks.values()) for m in METRICS}
        selected.append({**meta, "aggregation": "equal_task_then_equal_evaluated_domain_within_task",
                         "task_count": 4, "domain_task_units": len(group),
                         "supported_battery_units": sum(r["supported_battery_count"] for r in group), **values})
    means = []
    for meta, group in decomposition.grouped(selected, ("phase", "cohort", "intervention", "slice")):
        if len(group) != 2 or {r["seed"] for r in group} != {42, 3407}:
            raise RuntimeError("EXACT_TWO_SEEDS_REQUIRED")
        means.append({**meta, "seed": "mean_two_seeds", "aggregation": "equal_seed_equal_task_equal_domain",
                      "task_count": 4, "domain_task_units": group[0]["domain_task_units"],
                      "supported_battery_units": group[0]["supported_battery_units"],
                      **{m: decomposition.mean(r[m] for r in group) for m in METRICS}})
    return selected + means


def paired_gains(domain_rows):
    keys = ("phase", "task", "outer_fold", "inner_holdout", "evaluated_domain", "seed", "cohort", "slice")
    output = []
    for meta, group in decomposition.grouped([r for r in domain_rows if r["cohort"] == "donor_compatible"], keys):
        by = {r["intervention"]: r for r in group}
        if set(by) != set(MODES):
            raise RuntimeError("FOUR_INTERVENTION_PAIRED_SUPPORT_REQUIRED")
        baseline = by["original_reference"]
        if len({(r["cohort_battery_count"], r["supported_battery_count"], r["valid_points"]) for r in group}) != 1:
            raise RuntimeError("INTERVENTION_SCORING_SUPPORT_CHANGED")
        for mode in MODES[1:]:
            candidate = by[mode]
            output.append({**meta, "intervention": mode, "control": "original_reference",
                           "supported_battery_count": baseline["supported_battery_count"], "valid_points": baseline["valid_points"],
                           **{f"gain_{m}": baseline[m] - candidate[m] for m in METRICS}})
    return output


def run(protocol, device):
    if not MANIFEST.is_file():
        raise RuntimeError("PREPARE_AND_COMMIT_MANIFEST_BEFORE_RUN")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest != bound_manifest(protocol):
        raise RuntimeError("FROZEN_DIAGNOSTIC_MANIFEST_CHANGED")
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("EXACT_ORIGINAL_REPLAY_REQUIRES_CUDA")
    completion = PUBLIC / "AUDIT.json"
    if completion.exists():
        audit = json.loads(completion.read_text(encoding="utf-8"))
        if audit.get("manifest_sha256") != prior.sha(MANIFEST):
            raise RuntimeError("COMPLETED_AUDIT_MANIFEST_MISMATCH")
        for relative, expected in audit["output_sha256"].items():
            if prior.sha(ROOT / relative) != expected:
                raise RuntimeError("COMPLETED_DIAGNOSTIC_OUTPUT_CHANGED")
        return {"status": audit["status"], "reused_verified_outputs": True, "new_forward_calls": 0}
    state_path = PUBLIC / "RUN_STATE.json"
    if state_path.exists():
        archived = PUBLIC / "RUN_STATE_ATTEMPT_1.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if not (archived.is_file() and state_path.read_bytes() == archived.read_bytes()
                and state.get("manifest_sha256") == manifest.get("attempt1_manifest_sha256")):
            raise RuntimeError("INCOMPLETE_PRIOR_DIAGNOSTIC_REQUIRES_EXPLICIT_EXECUTION_AUDIT")
    prior.jwrite(state_path, {"status": "RUNNING", "manifest_sha256": prior.sha(MANIFEST),
                             "model_phase_units_complete": 0, "optimizer_updates": 0})
    lock, lock_sha = prior.verify_lock()
    all_rows, deviations, coverage, evidence, source_distributions = [], [], [], [], []
    forward_batches = 0
    for task in prior.TASKS:
        data, tr, va, inner, corpus_path, data_audit, scaler = load_task_data(task, phase="inner")
        sets = {name: prior.FrozenDataset(data, ix, scaler) for name, ix in (("train", tr), ("source_validation", va), ("inner", inner))}
        del data
        gc.collect()
        stats, _, stats_sha = prior.condition_statistics(task, lock)
        train_raw, _, _, train_domains = collect_conditions(sets["train"], stats)
        low, high = train_raw[:, :45].min(0), train_raw[:, :45].max(0)
        training_deviation = reference_deviation(train_raw[:, :45], stats["condition_mean"][:45], stats["condition_std"][:45], low, high)
        for domain in ["ALL_SOURCE_TRAIN"] + sorted(set(map(str, train_domains))):
            chosen = np.ones(len(train_raw), dtype=bool) if domain == "ALL_SOURCE_TRAIN" else train_domains == domain
            source_distributions.append({"task": prior.taskname(task), "evaluated_domain": domain, "source_train_batteries": int(chosen.sum()),
                                         **{f"{name}_{q}": float(np.quantile(values[chosen], quantile))
                                            for name, values in training_deviation.items() for q, quantile in (("p50", .5), ("p90", .9), ("p100", 1.0))},
                                         **{f"{name}_mean": float(values[chosen].mean()) for name, values in training_deviation.items()}})
        source_private = PRIVATE / prior.taskname(task) / "source_reference_distribution.npz"
        source_private.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(source_private, source_reference_raw=train_raw[:, :45], source_domain=train_domains,
                            mean=stats["condition_mean"][:45], std=stats["condition_std"][:45], minimum=low, maximum=high)
        del sets["train"], train_raw
        phase_inputs = {}
        for phase in ("source_validation", "inner"):
            raw, prefix_mask, ids, domains = collect_conditions(sets[phase], stats)
            # Preserve the actual float32 D normalization before float64 distances.
            normalized = (raw - stats["condition_mean"]) / stats["condition_std"]
            donors, distances = donor_map(normalized[:, 45:], prefix_mask, ids, domains)
            phase_inputs[phase] = (raw, normalized, prefix_mask, ids, domains, donors, distances)
            for domain in sorted(set(map(str, domains))):
                at = domains == domain
                compatible = at & (donors >= 0)
                coverage.append({"task": prior.taskname(task), "phase": phase, "evaluated_domain": domain,
                                 "recipient_batteries": int(at.sum()), "compatible_batteries": int(compatible.sum()),
                                 "matched_fraction": float(compatible.sum() / at.sum()),
                                 "match_distance_mean": decomposition.mean(distances[compatible]),
                                 "match_distance_max": float(np.max(distances[compatible])) if compatible.any() else None})
            map_path = PRIVATE / prior.taskname(task) / phase / "prefix_matching.npz"
            map_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(map_path, battery_id=ids, domain=domains, donor_index=donors, distance=distances,
                                prefix_mask=prefix_mask, raw_condition=raw, normalized_condition=normalized)
            for mode in MODES:
                ref = raw[:, :45].copy()
                if mode == "source_mean_reference":
                    ref[:] = stats["condition_mean"][:45]
                elif mode == "matched_reference":
                    ref[donors >= 0] = ref[donors[donors >= 0]]
                dev = reference_deviation(ref, stats["condition_mean"][:45], stats["condition_std"][:45], low, high)
                for cohort in (["original_full_cohort", "donor_compatible"] if mode == "original_reference" else ["donor_compatible"]):
                    for domain in sorted(set(map(str, domains))):
                        chosen = domains == domain
                        if cohort == "donor_compatible":
                            chosen &= donors >= 0
                        if not chosen.any():
                            continue
                        deviations.append({"task": prior.taskname(task), "phase": phase, "evaluated_domain": domain,
                                           "intervention": mode, "cohort": cohort, "battery_count": int(chosen.sum()),
                                           "condition_reference_consumed": mode != "residual_off",
                                           **{f"{name}_{q}": float(np.quantile(values[chosen], quantile))
                                              for name, values in dev.items() for q, quantile in (("p50", .5), ("p90", .9), ("p100", 1.0))},
                                           **{f"{name}_mean": float(values[chosen].mean()) for name, values in dev.items()}})
        units = [u for u in lock["units"] if u["arm"] == "D" and u["task"] == task]
        for unit in units:
            model, _, _ = prior.build("D", int(unit["seed"]), device)
            prior.install_condition_statistics(model, task, lock)
            saved = prior.load_checkpoint(prior.private_run(unit) / "selected.pt", lock_sha)
            if saved.get("condition_stats_sha256") != stats_sha:
                raise RuntimeError("SELECTED_CHECKPOINT_CONDITION_STATS_CHANGED")
            model.load_state_dict(saved["model"], strict=True)
            before = prior.original.thash(model.state_dict())
            wrapper = FrozenDIntervention(model).to(device).eval()
            for phase in ("source_validation", "inner"):
                raw, normalized, prefix_mask, ids, domains, donors, distances = phase_inputs[phase]
                saved_path = prior.private_run(unit) / phase / "predictions_labels_masks.npz"
                with np.load(saved_path, allow_pickle=False) as archive:
                    baseline = {name: archive[name].copy() for name in archive.files}
                if not np.array_equal(ids.astype(str), baseline["battery_id"].astype(str)) or not np.array_equal(domains.astype(str), baseline["dataset"].astype(str)):
                    raise RuntimeError("SAVED_PREDICTION_ORDER_OR_COHORT_CHANGED")
                predictions = infer_modes(wrapper, sets[phase], normalized, donors, device)
                forward_batches += math.ceil(len(sets[phase]) / 32) * len(MODES)
                original = predictions["original_reference"]
                maximum = float(np.max(np.abs(original - baseline["prediction"])))
                if not np.allclose(original, baseline["prediction"], rtol=0, atol=1e-6):
                    raise RuntimeError("ORIGINAL_D_REPLAY_PREDICTION_MISMATCH")
                actual_rows = enrich_rows(original, baseline["target"], baseline["mask"], ids, domains)
                old_rows = enrich_rows(baseline["prediction"], baseline["target"], baseline["mask"], ids, domains)
                mape_gap = abs(independent_summary(actual_rows)["dataset_macro_mape_percent"] - independent_summary(old_rows)["dataset_macro_mape_percent"])
                if mape_gap > 1e-7:
                    raise RuntimeError("ORIGINAL_D_REPLAY_MAPE_MISMATCH")
                receipt = prior.checked_receipt(unit, lock_sha, "source" if phase == "source_validation" else "inner")
                recorded = receipt["source_validation" if phase == "source_validation" else "inner"]["overall"]
                assert_summary(independent_summary(actual_rows), recorded)
                evidence.append({"unit_id": unit["unit_id"], "phase": phase,
                                 "prediction_max_absolute_difference_encoded": maximum,
                                 "macro_mape_absolute_difference_pp": mape_gap,
                                 "prefix_summary_sha256": array_sha((raw, prefix_mask)),
                                 "donor_map_sha256": array_sha((donors, distances)),
                                 "source_reference_minmax_sha256": array_sha((low, high)), "passed": True})
                out = PRIVATE / unit["unit_id"] / phase
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / "predictions_labels_masks.npz", **{f"prediction_{m}": p for m, p in predictions.items()},
                                    target=baseline["target"], mask=baseline["mask"], battery_id=ids, dataset=domains,
                                    source_index=baseline["source_index"], anchor_soh=baseline["anchor_soh"],
                                    donor_index=donors, donor_compatible=donors >= 0)
                for cohort, chosen in (("original_full_cohort", np.ones(len(ids), dtype=bool)), ("donor_compatible", donors >= 0)):
                    for mode in MODES:
                        if cohort == "original_full_cohort" and mode != "original_reference":
                            continue
                        for i in np.flatnonzero(chosen):
                            for row in decomposition.decompose_one(predictions[mode][i], baseline["target"][i], baseline["mask"][i]):
                                if row["slice"] not in SLICES:
                                    continue
                                all_rows.append({"phase": phase, "task": prior.taskname(task), **task, "seed": int(unit["seed"]),
                                                 "evaluated_domain": str(domains[i]), "battery_id": str(ids[i]),
                                                 "cohort": cohort, "intervention": mode,
                                                 **{k: v for k, v in row.items() if not k.startswith("oracle_")}})
                print(json.dumps({"diagnostic_complete": unit["unit_id"], "phase": phase,
                                  "matched": int((donors >= 0).sum()), "recipient": len(ids)}), flush=True)
                prior.jwrite(state_path, {"status": "RUNNING", "manifest_sha256": prior.sha(MANIFEST),
                                         "model_phase_units_complete": len(evidence), "optimizer_updates": 0,
                                         "forward_batch_calls": forward_batches})
            if prior.original.thash(model.state_dict()) != before:
                raise RuntimeError("FROZEN_D_STATE_CHANGED_DURING_DIAGNOSTIC")
            del wrapper, model
            gc.collect()
            torch.cuda.empty_cache()
        del sets, phase_inputs
        gc.collect()
    if len(evidence) != 16:
        raise RuntimeError("EIGHT_MODELS_TIMES_TWO_PHASES_REQUIRED")
    decomposition.csvwrite(PRIVATE / "BATTERY_METRICS.csv", all_rows)
    domain_rows = summarize_metric_rows(all_rows)
    # Mean of per-battery component statistics, never square a mean seed bias.
    meanseed = []
    for meta, group in decomposition.grouped(domain_rows, ("phase", "task", "outer_fold", "inner_holdout", "evaluated_domain", "cohort", "intervention", "slice")):
        if len(group) != 2 or {r["seed"] for r in group} != {42, 3407}:
            raise RuntimeError("DOMAIN_MEANSEED_SUPPORT_MISMATCH")
        if len({(r["cohort_battery_count"], r["supported_battery_count"], r["valid_points"]) for r in group}) != 1:
            raise RuntimeError("CROSS_SEED_SUPPORT_CHANGED")
        meanseed.append({**meta, "seed": "mean_two_seeds", **{k: group[0][k] for k in ("cohort_battery_count", "supported_battery_count", "valid_points")},
                         **{m: decomposition.mean(r[m] for r in group) for m in METRICS}})
    decomposition.csvwrite(PUBLIC / "DOMAIN_SEED_METRICS.csv", domain_rows)
    decomposition.csvwrite(PUBLIC / "DOMAIN_MEANSEED_METRICS.csv", meanseed)
    decomposition.csvwrite(PUBLIC / "DOMAIN_PAIRED_GAINS.csv", paired_gains(domain_rows + meanseed))
    decomposition.csvwrite(PUBLIC / "OVERALL_METRICS.csv", equal_domain_overall(domain_rows))
    decomposition.csvwrite(PUBLIC / "REFERENCE_DEVIATION.csv", deviations)
    decomposition.csvwrite(PUBLIC / "SOURCE_REFERENCE_DISTRIBUTION.csv", source_distributions)
    decomposition.csvwrite(PUBLIC / "MATCH_COVERAGE.csv", coverage)
    outputs = list(PUBLIC.glob("*.csv")) + list(PRIVATE.rglob("*.npz")) + [PRIVATE / "BATTERY_METRICS.csv"]
    audit = {"status": "COMPLETE_FROZEN_D_ZERO_TRAINING_SENSITIVITY", "manifest_sha256": prior.sha(MANIFEST),
             "models": 8, "model_phase_replays": len(evidence), "interventions_per_phase": 4,
             "optimizer_updates": 0, "new_training_fits": 0, "outer_assessments": 0,
             "forward_batch_calls": forward_batches, "frozen_state_unchanged": True,
             "replay_evidence": evidence, "matching": MATCHING,
             "maximum_mse_identity_absolute_error": max(r["identity_error"] for r in all_rows if math.isfinite(r["identity_error"])),
             "output_sha256": {prior.rel(p): prior.sha(p) for p in outputs},
             "boundary": "No causal inference, model selection, routing/threshold fit or new candidate from interventions; source validation is selected-model data, not OOF."}
    prior.jwrite(completion, audit)
    prior.jwrite(state_path, {"status": "COMPLETE", "manifest_sha256": prior.sha(MANIFEST),
                             "model_phase_units_complete": len(evidence), "optimizer_updates": 0,
                             "forward_batch_calls": forward_batches, "audit_sha256": prior.sha(completion)})
    return {k: audit[k] for k in ("status", "models", "model_phase_replays", "optimizer_updates", "forward_batch_calls")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = prepare(args.protocol) if args.command == "prepare" else run(args.protocol, torch.device("cuda"))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
