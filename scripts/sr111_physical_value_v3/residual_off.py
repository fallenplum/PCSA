"""Frozen whole-residual sensitivity, separate from the five-model ranking.

Normal predictions and the historical F-physical OFF intervention are reused.
Only the 24 registered new source-selected models receive new OFF forwards.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np


TAG = "sr111_physical_value_v3"
OLD_TAG = "sr111_physical_view_v1"
PARENT_TAG = "sr111_fusion_attribution_v2"
FOLDS = {"MATR": 103, "HUST": 44, "MICH": 30, "ISU_ILCC": 142}
SEEDS = (11, 22, 33)
NEW_ARMS = ("F_MASK", "F_VIQ")
METRICS = ("MAPE", "MAE", "RMSE", "signed_bias")
ANCHOR_METRICS = (
    "anchor_error", "anchor_MAE", "anchor_MSE", "change_MAE", "change_RMSE",
    "change_signed_bias", "change_MSE", "MSE_cross_term", "trajectory_MSE",
)
IDENTITY_FIELDS = (
    "ids", "domains", "target_encoded", "score_mask", "anchor_label_encoded",
    "anchor_capacity_state", "query_records",
)


def _arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _equal_cohort(first, second):
    for field in IDENTITY_FIELDS:
        np.testing.assert_array_equal(first[field], second[field])


def _load_normal(c, root, tag, unit, *, original=False):
    name = unit["name"]
    public = root / "results" / tag
    private = root / ".cache" / tag
    report = root / "research" / tag
    if original:
        report /= "report"
    seal_path = report / "SOURCE_SELECTIONS_SEALED.json"
    seal = c.read(seal_path)
    specification = c.read(c.CONFIG / "SPEC.json")
    expected_seal = (specification["original_seal_sha256"] if original else
                     specification["parent_F0_seal_sha256"] if tag == PARENT_TAG else
                     c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json"))
    if c.sha(seal_path) != expected_seal:
        raise ValueError("OFF_NORMAL_REGISTERED_SOURCE_SEAL_CHANGED")
    fit_path = public / "fits" / (name + ".json")
    if c.sha(fit_path) != seal["fit_receipt_sha256"][name]:
        raise ValueError("OFF_NORMAL_SOURCE_RECEIPT_IDENTITY_MISMATCH")
    fit = c.read(fit_path)
    receipt_path = public / "evaluation_receipts" / (name + ".json")
    receipt = c.read(receipt_path)
    archive = private / "evaluations" / name / "target.npz"
    if (fit["status"] != "COMPLETE" or receipt["status"] != "COMPLETE"
            or receipt["unit"]["name"] != name
            or receipt["selected_checkpoint_sha256"] != fit["selected_checkpoint_sha256"]
            or receipt["source_seal_sha256"] != expected_seal
            or receipt["roles"]["target"]["archive_sha256"] != c.sha(archive)):
        raise ValueError("OFF_NORMAL_SELECTED_PREDICTION_IDENTITY_MISMATCH")
    return _arrays(archive), dict(
        source_seal_sha256=c.sha(report / "SOURCE_SELECTIONS_SEALED.json"),
        receipt_sha256=c.sha(receipt_path), archive_sha256=c.sha(archive),
        selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
        selected_update=fit["selected_update"],
    )


def _old_off(c, fold, seed, normal):
    name = f"{fold}_F_seed{seed}"
    public = c.PARENT / "results" / PARENT_TAG
    report = c.PARENT / "research" / PARENT_TAG / "report"
    global_receipt = c.read(report / "FROZEN_F_PATH_INTERVENTIONS_RECEIPT.json")
    if (global_receipt["status"] != "COMPLETE" or global_receipt["model_level_tasks"] != 24
            or global_receipt["optimizer_updates"] != 0
            or global_receipt["previous_source_seal_sha256"] != c.read(
                c.CONFIG / "SPEC.json")["original_seal_sha256"]
            or global_receipt["native_metric_summary_sha256"] != c.sha(
                public / "FROZEN_F_PATH_INTERVENTIONS.csv")
            or global_receipt["per_task_cost_sha256"] != c.sha(
                public / "FROZEN_F_PATH_INTERVENTION_COSTS.csv")):
        raise ValueError("AUTHENTICATED_PREVIOUS_OFF_SUMMARY_REQUIRED")
    folder = c.PARENT / ".cache" / PARENT_TAG / "interventions" / name / "all_physical_zero"
    complete = c.read(folder / "COMPLETE.json")
    if (complete["status"] != "COMPLETE" or complete["optimizer_updates"] != 0
            or complete["identity"]["intervention"] != "all_physical_zero"):
        raise ValueError("CERTIFIED_ORIGINAL_F_OFF_INTERVENTION_REQUIRED")
    for filename, digest in complete["sha256"].items():
        if c.sha(folder / filename) != digest:
            raise ValueError("ORIGINAL_F_OFF_BYTES_CHANGED")
    arrays = _arrays(folder / "predictions.npz")
    for key in ("ids", "domains"):
        np.testing.assert_array_equal(arrays[key], normal[key])
    if (complete["identity"]["original_prediction_sha256"]
            != c.sha(c.ORIGINAL / ".cache" / OLD_TAG / "evaluations" / name / "target.npz")):
        raise ValueError("ORIGINAL_F_OFF_NORMAL_PREDICTION_CHANGED")
    original_receipt = c.ORIGINAL / "results" / OLD_TAG / "evaluation_receipts" / (name + ".json")
    if complete["identity"]["original_receipt_sha256"] != c.sha(original_receipt):
        raise ValueError("ORIGINAL_F_OFF_NORMAL_RECEIPT_CHANGED")
    return arrays, c.sha(folder / "COMPLETE.json")


def _state_hash(network):
    digest = hashlib.sha256()
    for name, tensor in sorted(network.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(array.dtype).encode() + str(array.shape).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _event(path, entry):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()


def _forward_off(c, io, scorer, network, pack, folder, identity, device, microbatch):
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    identity_path = folder / "IDENTITY.json"
    if identity_path.is_file() and c.read(identity_path) != identity:
        raise ValueError("OFF_RESUME_IDENTITY_CHANGED")
    c.write(identity_path, identity)
    complete_path = folder / "COMPLETE.json"
    if complete_path.is_file():
        complete = c.read(complete_path)
        if complete["identity"] != identity or any(
                c.sha(folder / name) != digest for name, digest in complete["sha256"].items()):
            raise ValueError("COMPLETED_OFF_PREDICTIONS_CHANGED")
        return _arrays(folder / "predictions.npz"), complete
    if not hasattr(network, "residual_off"):
        raise ValueError("REGISTERED_WHOLE_ADAPTER_RESIDUAL_SWITCH_REQUIRED")
    network.residual_off = True
    network.eval().requires_grad_(False)
    before = _state_hash(network)
    queries, anchors = [], []
    events_path = folder / "FORWARD_EVENTS.jsonl"
    began = time.perf_counter()
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for first in range(0, len(pack["ids"]), microbatch):
            count = min(microbatch, len(pack["ids"]) - first)
            path = folder / f"batch_{first // microbatch:03d}.npz"
            if path.is_file():
                stored = _arrays(path)
            else:
                record = dict(first=first, cells=count, unix_seconds=time.time())
                _event(events_path, dict(event="FORWARD_BEGIN", **record))
                started = time.perf_counter()
                try:
                    out = network(**io.inputs(pack, slice(first, first + count), device))
                    stored = dict(queries=out["queries"].detach().cpu().numpy().astype(np.float32),
                                  anchor=out["anchor"].detach().cpu().numpy().astype(np.float32))
                    if (stored["queries"].shape != (count, 128)
                            or stored["anchor"].reshape(-1).shape != (count,)
                            or not all(np.isfinite(value).all() for value in stored.values())):
                        raise ValueError("FINITE_REGISTERED_OFF_GEOMETRY_REQUIRED")
                    scorer._save_arrays(path, stored)
                    _event(events_path, dict(event="FORWARD_STORED", **record,
                                            wall_seconds=time.perf_counter() - started))
                except Exception as error:
                    _event(events_path, dict(event="FORWARD_ERROR", **record,
                                            exception_class=type(error).__name__,
                                            wall_seconds=time.perf_counter() - started))
                    raise
            if (stored["queries"].shape != (count, 128)
                    or stored["anchor"].reshape(-1).shape != (count,)
                    or any(value.dtype != np.float32 or not np.isfinite(value).all()
                           for value in stored.values())):
                raise ValueError("INVALID_STORED_OFF_MICROBATCH")
            queries.append(stored["queries"])
            anchors.append(stored["anchor"].reshape(-1))
    if _state_hash(network) != before:
        raise ValueError("FROZEN_MODEL_STATE_CHANGED_DURING_OFF_DIAGNOSTIC")
    query, anchor = np.concatenate(queries), np.concatenate(anchors)
    arrays = dict(queries=query, anchor=anchor, prediction=scorer.dense_from_queries(query),
                  **{key: pack[key] for key in IDENTITY_FIELDS})
    scorer._save_arrays(folder / "predictions.npz", arrays)
    _, metric_rows = scorer.score_soh(arrays["prediction"], arrays["target_encoded"],
                                      arrays["score_mask"], arrays["domains"], arrays["ids"])
    anchor_rows = scorer.anchor_change_decomposition(
        arrays["prediction"], arrays["anchor"], arrays["target_encoded"],
        arrays["anchor_label_encoded"], arrays["score_mask"],
        arrays["anchor_capacity_state"] == 1, arrays["domains"], arrays["ids"])
    scorer.write_csv(folder / "cells.csv", metric_rows)
    scorer.write_csv(folder / "anchor_change.csv", anchor_rows)
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    begun = sum(row["event"] == "FORWARD_BEGIN" for row in events)
    stored = sum(row["event"] == "FORWARD_STORED" for row in events)
    errors = sum(row["event"] == "FORWARD_ERROR" for row in events)
    complete = dict(
        status="COMPLETE", identity=identity, attempted_forward_calls=begun,
        recorded_forward_completions=stored, recorded_forward_errors=errors,
        unresolved_forward_events=begun - stored - errors,
        unique_prediction_microbatches=len(queries),
        known_forward_seconds=sum(row.get("wall_seconds", 0.) for row in events),
        completed_invocation_wall_seconds=time.perf_counter() - began,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
        optimizer_updates=0, model_state_unchanged=True,
        sha256={name: c.sha(folder / name) for name in (
            "predictions.npz", "cells.csv", "anchor_change.csv", "FORWARD_EVENTS.jsonl")},
    )
    c.write(complete_path, complete)
    return arrays, complete


def _cell_metrics(scorer, arrays):
    _, cells = scorer.score_soh(arrays["prediction"], arrays["target_encoded"],
                               arrays["score_mask"], arrays["domains"], arrays["ids"])
    anchors = scorer.anchor_change_decomposition(
        arrays["prediction"], arrays["anchor"], arrays["target_encoded"],
        arrays["anchor_label_encoded"], arrays["score_mask"],
        arrays["anchor_capacity_state"] == 1, arrays["domains"], arrays["ids"])
    indexed = {(row["battery_id"], row["window"]): row for row in anchors}
    for row in cells:
        anchor = indexed.get((row["battery_id"], row["window"]))
        row["anchor_supported"] = anchor is not None
        row.update({metric: anchor[metric] if anchor else None for metric in ANCHOR_METRICS})
    return cells


def _paired_cells(scorer, arm, seed, normal, off, control):
    normal_rows, off_rows, control_rows = [_cell_metrics(scorer, arrays)
                                          for arrays in (normal, off, control)]
    paired = []
    for present, disabled, baseline in zip(normal_rows, off_rows, control_rows, strict=True):
        for key in ("battery_id", "domain", "window", "points", "anchor_supported"):
            if present[key] != disabled[key] or present[key] != baseline[key]:
                raise ValueError("EXACT_NORMAL_OFF_F0_PAIRED_SUPPORT_REQUIRED")
        row = {key: present[key] for key in (
            "battery_id", "domain", "window", "points", "anchor_supported")}
        row.update(arm=arm, seed=seed)
        for metric in METRICS + ANCHOR_METRICS:
            values = (present[metric], disabled[metric], baseline[metric])
            row.update({f"{label}_{metric}": value for label, value in zip(
                ("normal", "OFF", "F0"), values, strict=True)})
        paired.append(row)
    return paired


def _mean(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def _gain_fields(normal, off, baseline):
    if normal is None:
        if off is not None or baseline is not None:
            raise ValueError("NORMAL_OFF_F0_MISSING_METRIC_MISMATCH")
        return dict(normal=None, OFF=None, F0=None, OFF_minus_normal=None,
                    F0_minus_OFF=None, F0_minus_normal=None, additive_identity_error=None)
    left, right, total = off - normal, baseline - off, baseline - normal
    difference = abs(left + right - total)
    if not np.isclose(left + right, total, atol=1e-12, rtol=1e-10):
        raise ValueError("F0_OFF_NORMAL_ADDITIVE_IDENTITY_FAILED")
    return dict(normal=normal, OFF=off, F0=baseline, OFF_minus_normal=left,
                F0_minus_OFF=right, F0_minus_normal=total, additive_identity_error=difference)


def _summaries(cells, windows, *, subset="all_registered"):
    results = []
    for arm in (*NEW_ARMS, "F_phys"):
        for seed in (*SEEDS, "seed_mean"):
            selected = [row for row in cells if row["arm"] == arm
                        and (seed == "seed_mean" or row["seed"] == seed)]
            if seed == "seed_mean":
                grouped = defaultdict(list)
                for row in selected:
                    grouped[row["battery_id"], row["window"]].append(row)
                selected = []
                for group in grouped.values():
                    if len(group) != 3 or {row["seed"] for row in group} != set(SEEDS):
                        raise ValueError("THREE_PAIRED_SEEDS_REQUIRED_BEFORE_RISK_AVERAGING")
                    row = group[0].copy()
                    for label in ("normal", "OFF", "F0"):
                        for metric in METRICS + ANCHOR_METRICS:
                            row[f"{label}_{metric}"] = _mean(group, f"{label}_{metric}")
                    selected.append(row)
            for window in windows:
                window_rows = [row for row in selected if row["window"] == window]
                for domain in (*FOLDS, "ALL_FOUR_DOMAINS"):
                    domain_rows = [row for row in window_rows
                                   if domain == "ALL_FOUR_DOMAINS" or row["domain"] == domain]
                    for metric in METRICS + ANCHOR_METRICS:
                        supported = [row for row in domain_rows
                                     if row["points"] > 0 and row[f"normal_{metric}"] is not None]
                        domains = {row["domain"] for row in supported}
                        for aggregation in ("cell_equal", "domain_equal"):
                            values = {}
                            for label in ("normal", "OFF", "F0"):
                                key = f"{label}_{metric}"
                                if aggregation == "domain_equal" and domain == "ALL_FOUR_DOMAINS":
                                    values[label] = (float(np.mean([
                                        _mean([row for row in supported if row["domain"] == name], key)
                                        for name in FOLDS])) if domains == set(FOLDS) else None)
                                else:
                                    values[label] = _mean(supported, key)
                            results.append(dict(
                                arm=arm, seed=seed, domain=domain, window=window, subset=subset,
                                metric=metric, aggregation=aggregation,
                                registered_cells=len(domain_rows), cells=len(supported),
                                points=sum(row["points"] for row in supported),
                                supported_domains=len(domains),
                                **_gain_fields(values["normal"], values["OFF"], values["F0"]),
                            ))
    return results


def _same_cell(cells):
    result = []
    for far in ("far1000", "tail"):
        support = defaultdict(dict)
        for row in cells:
            if row["window"] in ("near", far):
                support[row["arm"], row["seed"], row["battery_id"]][row["window"]] = row
        matched = [row for group in support.values()
                   if len(group) == 2 and all(row["points"] > 0 for row in group.values())
                   for row in group.values()]
        result.extend(_summaries(matched, ("near", far), subset=f"same_cell_near_{far}"))
    return result


def run_diagnostics(device="cuda:0", microbatch=8, threads=2):
    from . import common as c, io
    from .model import initialized_model
    from scripts.sr111_physical_view_v1 import evaluate as scorer
    from scripts.common_flow_state_encoder_factorial.common import process_lock
    import torch

    # This guard precedes every target archive, input or label read.
    c.verify_source_seal()
    units = c.units()
    if (len(units) != 24 or {(u["fold"], u["seed"], u["arm"]) for u in units}
            != {(fold, seed, arm) for fold in FOLDS for seed in SEEDS for arm in NEW_ARMS}):
        raise ValueError("EXACT_24_REGISTERED_NEW_UNITS_REQUIRED")
    for unit in units:
        if not (c.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json")).is_file():
            raise RuntimeError("FINISH_ALL_NORMAL_TARGET_EVALUATIONS_BEFORE_OFF_DIAGNOSTICS")
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    private = c.PRIVATE / "residual_off"
    environment = dict(system=platform.system(), python=platform.python_version(),
                       torch=str(torch.__version__), numpy=str(np.__version__), device=device,
                       microbatch=microbatch, threads=threads, precision="FP32")
    if torch.device(device).type == "cuda":
        environment["GPU"] = torch.cuda.get_device_name(torch.device(device))
    code_sha = c.sha(Path(__file__))
    lock = c.verify_lock()
    source_seal_sha = c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json")
    started = time.perf_counter()
    costs, cells, reused = [], [], []
    with process_lock(private / "process.lock"):
        for fold in FOLDS:
            pack = io.load_data(fold, "test")
            if len(pack["ids"]) != FOLDS[fold] or set(pack["domains"].astype(str)) != {fold}:
                raise ValueError("REGISTERED_319_CELL_TARGET_COHORT_REQUIRED")
            for seed in SEEDS:
                control_unit = dict(name=f"{fold}_F0_seed{seed}")
                control, control_identity = _load_normal(c, c.PARENT, PARENT_TAG, control_unit)
                _equal_cohort(pack, control)
                for unit in (u for u in units if u["fold"] == fold and u["seed"] == seed):
                    normal, normal_identity = _load_normal(c, c.ROOT, TAG, unit)
                    _equal_cohort(normal, control)
                    network, _ = initialized_model(unit, lock)
                    checkpoint_path = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
                    if c.sha(checkpoint_path) != normal_identity["selected_checkpoint_sha256"]:
                        raise ValueError("OFF_SELECTED_CHECKPOINT_BYTES_MISMATCH")
                    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                    if (checkpoint["unit"] != unit or checkpoint["state"]["update"]
                            != normal_identity["selected_update"]):
                        raise ValueError("OFF_SELECTED_CHECKPOINT_METADATA_MISMATCH")
                    network.load_state_dict(checkpoint["model"], strict=True)
                    network.to(device).eval().requires_grad_(False)
                    identity = dict(unit=unit, intervention="whole_adapter_E_equals_zero",
                                    environment=environment, implementation_sha256=code_sha,
                                    source_seal_sha256=source_seal_sha,
                                    normal=normal_identity, F0=control_identity)
                    off, receipt = _forward_off(c, io, scorer, network, pack,
                        private / unit["name"], identity, device, microbatch)
                    _equal_cohort(normal, off)
                    cells.extend(_paired_cells(scorer, unit["arm"], seed, normal, off, control))
                    costs.append(dict(unit=unit["name"], arm=unit["arm"], domain=fold, seed=seed,
                                      **{key: receipt[key] for key in (
                                          "attempted_forward_calls", "recorded_forward_completions",
                                          "recorded_forward_errors", "unresolved_forward_events",
                                          "unique_prediction_microbatches", "known_forward_seconds",
                                          "completed_invocation_wall_seconds", "peak_gpu_allocated_bytes",
                                          "optimizer_updates")}))
                    print("FROZEN_RESIDUAL_OFF_COMPLETE", unit["name"], len(costs), flush=True)
                    del network, checkpoint
                old_unit = dict(name=f"{fold}_F_seed{seed}")
                normal, old_identity = _load_normal(c, c.ORIGINAL, OLD_TAG, old_unit, original=True)
                _equal_cohort(normal, control)
                off, old_receipt_sha = _old_off(c, fold, seed, normal)
                off = dict(off, **{key: normal[key] for key in IDENTITY_FIELDS})
                cells.extend(_paired_cells(scorer, "F_phys", seed, normal, off, control))
                reused.append(dict(domain=fold, seed=seed, normal=old_identity,
                                   OFF_receipt_sha256=old_receipt_sha, new_forward_calls=0))
            del pack
        if len(costs) != 24 or sum(row["unique_prediction_microbatches"] for row in costs) != 246:
            raise ValueError("EXACT_24_OFF_TASKS_AND_246_UNIQUE_MICROBATCHES_REQUIRED")
        scorer.write_csv(private / "paired_cells.csv", cells)
        scorer.write_csv(c.PUBLIC / "FROZEN_RESIDUAL_OFF.csv", _summaries(cells, scorer.WINDOWS))
        scorer.write_csv(c.PUBLIC / "FROZEN_RESIDUAL_OFF_SAME_CELL.csv", _same_cell(cells))
        scorer.write_csv(c.PUBLIC / "FROZEN_RESIDUAL_OFF_COSTS.csv", costs)
        files = ("FROZEN_RESIDUAL_OFF.csv", "FROZEN_RESIDUAL_OFF_SAME_CELL.csv",
                 "FROZEN_RESIDUAL_OFF_COSTS.csv")
        receipt = dict(
            status="COMPLETE", implementation_sha256=code_sha, source_seal_sha256=source_seal_sha,
            new_model_level_tasks=24, new_unique_prediction_microbatches=246,
            reused_old_F_OFF_tasks=12, reused_normal_tasks=36, reused_F0_tasks=12,
            optimizer_updates=0, normal_forward_calls=0, old_F_OFF_forward_calls=0,
            target_cells_per_seed=319, legal_anchor_cells_per_seed=307,
            normalization="native_FP32_affine_then_FP64_risk_accumulation",
            seed_aggregation="per_cell_risks_averaged_before_domain_or_battery_averaging",
            unsupported_four_domain_window_macro="NA_when_any_registered_domain_is_unsupported",
            relation="frozen_sensitivity_diagnostic_outside_main_model_ranking",
            old_F_OFF_reuse=reused, environment=environment,
            attempted_forward_calls=sum(row["attempted_forward_calls"] for row in costs),
            recorded_forward_completions=sum(row["recorded_forward_completions"] for row in costs),
            recorded_forward_errors=sum(row["recorded_forward_errors"] for row in costs),
            unresolved_forward_events=sum(row["unresolved_forward_events"] for row in costs),
            known_forward_seconds=sum(row["known_forward_seconds"] for row in costs),
            invocation_wall_seconds=time.perf_counter() - started,
            public_sha256={filename: c.sha(c.PUBLIC / filename) for filename in files},
            private_paired_cells_sha256=c.sha(private / "paired_cells.csv"),
        )
        c.write(c.REPORT / "FROZEN_RESIDUAL_OFF_RECEIPT.json", receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    options = parser.parse_args()
    if options.microbatch != 8 or options.threads < 1:
        parser.error("The registered OFF microbatch is eight; threads must be positive")
    run_diagnostics(options.device, options.microbatch, options.threads)


if __name__ == "__main__":
    main()
