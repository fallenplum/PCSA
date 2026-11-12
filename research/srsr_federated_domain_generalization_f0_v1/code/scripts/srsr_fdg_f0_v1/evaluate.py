"""Sealed 3-fold, seed-2024 F0 evaluation and independent array scoring.

Source replay completes for all 15 selected models before any target pack is
loaded. Identifiers, labels, predictions and per-cell rows remain private.
Public outputs contain only aggregate risks, supports, hashes and costs.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import time

import numpy as np
import torch

from . import common as c


WINDOWS = {"full": (101, 5000), "near": (101, 200), "mid": (201, 500),
           "far800": (501, 800), "far1000": (501, 1000), "tail": (1001, 5000)}
RISKS = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")
PARAMETERS = 100525
PARAMETER_BYTES = PARAMETERS * 4


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def native(encoded):
    """Historical inverse encoding with FP32 arithmetic before FP64 scoring."""
    value = np.asarray(encoded, dtype=np.float32)
    return (np.float32(.8) + np.float32(.2) * value).astype(np.float64)


def interpolate_queries(query):
    query = np.asarray(query, dtype=np.float64)
    _require(query.ndim == 2 and query.shape[1] == 128 and np.isfinite(query).all(),
             "FINITE_128_QUERY_ARRAY_REQUIRED")
    grid = np.linspace(101, 5000, 128).round().astype(np.int64)
    _require(np.array_equal(grid, c.QUERY), "FROZEN_QUERY_GRID_CHANGED")
    dense = np.empty((len(query), 5000), dtype=np.float64)
    coordinates = np.arange(1, 5001, dtype=np.int64)
    for index in range(len(query)):
        dense[index] = np.interp(coordinates, grid, query[index])
    return dense


def effective_mask(target_encoded, original_mask):
    target, mask = np.asarray(target_encoded), np.asarray(original_mask)
    _require(target.shape == mask.shape and target.ndim == 2 and target.shape[1] == 5000
             and mask.dtype == np.bool_, "FROZEN_SCORE_GEOMETRY_REQUIRED")
    _require(np.isfinite(target[mask]).all(), "FINITE_SUPPORTED_TARGET_REQUIRED")
    decoded = native(target)
    _require(np.isfinite(decoded[mask]).all(), "FINITE_SUPPORTED_NATIVE_TARGET_REQUIRED")
    result = mask.copy()
    result[:, :100] = False
    result &= decoded > .01
    return result


def independent_score(query, pack):
    """Independent implementation of the locked 6-window native evaluator.

    RMSE is computed per cell, then averaged within domain and across domains.
    It is never the square root of an already domain-averaged MSE.
    """
    dense = interpolate_queries(query)
    target = np.asarray(pack["target_encoded"])
    mask = effective_mask(target, pack["score_mask"])
    domains, ids = np.asarray(pack["domains"]).astype(str), np.asarray(pack["ids"]).astype(str)
    _require(dense.shape == target.shape and domains.shape == ids.shape == (len(dense),),
             "ALIGNED_BATTERY_ARRAYS_REQUIRED")
    _require(len(set(ids)) == len(ids), "UNIQUE_BATTERY_IDENTITIES_REQUIRED")
    prediction, truth = native(dense), native(target)
    _require(np.isfinite(prediction).all(), "FINITE_NATIVE_PREDICTION_REQUIRED")
    rows, aggregates = [], {}
    for window, (left, right) in WINDOWS.items():
        window_rows = []
        for index in range(len(dense)):
            selected = mask[index, left - 1:right]
            points = int(np.count_nonzero(selected))
            if points == 0:
                continue
            y = truth[index, left - 1:right][selected]
            error = prediction[index, left - 1:right][selected] - y
            bias = float(np.mean(error, dtype=np.float64))
            window_rows.append(dict(window=window, domain=str(domains[index]), battery_id=str(ids[index]),
                points=points, MAPE=float(np.mean(np.abs(error) / y, dtype=np.float64) * 100.),
                MAE=float(np.mean(np.abs(error), dtype=np.float64)),
                RMSE=float(np.sqrt(np.mean(error * error, dtype=np.float64))), signed_bias=bias,
                level_MSE=bias * bias, centered_MSE=float(np.mean((error - bias) ** 2, dtype=np.float64))))
        sources = {}
        for domain in sorted(set(row["domain"] for row in window_rows)):
            domain_rows = [row for row in window_rows if row["domain"] == domain]
            sources[domain] = dict(cells=len(domain_rows), points=sum(row["points"] for row in domain_rows),
                **{key: float(np.mean([row[key] for row in domain_rows])) for key in RISKS})
        total_points = sum(row["points"] for row in window_rows)
        aggregates[window] = dict(cells=len(window_rows), points=total_points, sources=sources,
            source_count=len(sources),
            point_MAPE=float(sum(row["MAPE"] * row["points"] for row in window_rows) / total_points)
                       if total_points else None,
            **{key: float(np.mean([source[key] for source in sources.values()])) if sources else None
               for key in RISKS})
        rows.extend(window_rows)
    _require(aggregates["full"]["cells"] == len(dense), "ALL_FROZEN_BATTERIES_REQUIRE_FUTURE_SUPPORT")
    return aggregates, rows


def _crosscheck(actual, expected, *, where="root"):
    """Recursive schema/value replay check with a tight FP64 tolerance."""
    if isinstance(expected, dict):
        _require(isinstance(actual, dict) and set(actual) == set(expected), "REPLAY_KEYS_CHANGED_" + where)
        return max((_crosscheck(actual[key], expected[key], where=where + "." + str(key))
                    for key in expected), default=0.)
    if isinstance(expected, list):
        _require(isinstance(actual, list) and len(actual) == len(expected), "REPLAY_LENGTH_CHANGED_" + where)
        return max((_crosscheck(left, right, where=where + ".item")
                    for left, right in zip(actual, expected)), default=0.)
    if isinstance(expected, (float, np.floating)):
        _require(actual is not None and math.isfinite(float(actual)) and math.isfinite(float(expected)),
                 "REPLAY_NONFINITE_VALUE_" + where)
        delta = abs(float(actual) - float(expected))
        _require(math.isclose(float(actual), float(expected), rel_tol=1e-11, abs_tol=1e-12),
                 "REPLAY_NUMERICAL_DIFFERENCE_" + where)
        return delta
    _require(actual == expected, "REPLAY_METADATA_CHANGED_" + where)
    return 0.


def verify_source_readiness():
    """Verify every registered source fit and both seals before target access."""
    lock_sha = c.verify_lock()
    seal_path = c.PUBLIC / "SOURCE_SELECTIONS_SEALED.json"
    analysis_path = c.PUBLIC / "SOURCE_ANALYSES_SEALED.json"
    _require(seal_path.exists() and analysis_path.exists(), "ALL_SOURCE_SELECTIONS_AND_ANALYSES_MUST_BE_SEALED")
    seal, analysis = c.read(seal_path), c.read(analysis_path)
    _require(seal["status"] == "ALL15_FORMAL_SOURCE_SELECTIONS_SEALED"
             and seal["target_used_for_selection"] is False and seal["lock_sha256"] == lock_sha,
             "INVALID_SOURCE_SELECTION_SEAL")
    _require(analysis["status"] == "SOURCE_ANALYSES_COMPLETE_BEFORE_TARGET"
             and analysis["source_seal_sha256"] == c.sha(seal_path)
             and analysis["diagnostic_sha256"] == c.sha(c.PUBLIC / "SOURCE_GRADIENT_DIAGNOSTICS.json"),
             "INVALID_SOURCE_ANALYSIS_SEAL")
    paths = sorted((c.PUBLIC / "fits").glob("*.json"))
    _require(len(paths) == 15 and set(seal["receipts"]) == {path.stem for path in paths},
             "ALL15_FORMAL_SOURCE_RECEIPTS_REQUIRED")
    receipts, seen = [], set()
    for path in paths:
        receipt = c.read(path)
        _require(c.sha(path) == seal["receipts"][path.stem], "SOURCE_RECEIPT_HASH_CHANGED")
        _require(receipt["unit"] == path.stem and receipt["unit"] not in (".", "..")
                 and "/" not in receipt["unit"] and "\\" not in receipt["unit"], "INVALID_SOURCE_UNIT_NAME")
        identity = (receipt["fold"], receipt["arm"])
        _require(identity in {(fold, arm) for fold in c.FOLDS for arm in c.ARMS} and identity not in seen,
                 "DUPLICATE_OR_UNREGISTERED_SOURCE_UNIT")
        _require(receipt["status"] == "COMPLETE" and receipt["phase"] == "formal"
                 and receipt["seed"] == c.SEED and receipt["lock_sha256"] == lock_sha
                 and receipt["rounds"] == c.ROUNDS and receipt["local_steps"] == c.LOCAL_STEPS
                 and receipt["gradient_equivalents"] == c.ROUNDS * c.LOCAL_STEPS * 9
                 and receipt["target_labels_read"] == 0, "INCOMPLETE_OR_CHANGED_FORMAL_SOURCE_FIT")
        directory = c.PRIVATE / "fits" / receipt["unit"]
        _require(c.sha(directory / "selected.pt") == receipt["selected_sha256"], "SELECTED_CHECKPOINT_HASH_CHANGED")
        _require(c.sha(directory / "source_validation.npz") == receipt["source_archive_sha256"],
                 "SOURCE_PREDICTION_ARCHIVE_HASH_CHANGED")
        seen.add(identity)
        receipts.append(receipt)
    return receipts, dict(lock_sha256=lock_sha, source_seal_sha256=c.sha(seal_path),
                          source_analysis_seal_sha256=c.sha(analysis_path))


def _selected(receipt):
    path = c.PRIVATE / "fits" / receipt["unit"] / "selected.pt"
    _require(c.sha(path) == receipt["selected_sha256"], "SELECTED_CHECKPOINT_HASH_CHANGED")
    selected = torch.load(path, map_location="cpu", weights_only=False)
    _require(selected["arm"] == receipt["arm"] and selected["unit"] == receipt["unit"]
             and selected["round"] == receipt["best_round"]
             and selected["lock_sha256"] == receipt["lock_sha256"], "SELECTED_CHECKPOINT_IDENTITY_CHANGED")
    weights = selected["client_weights"]
    _require(weights == receipt["client_weights"] and len(weights) == 9
             and all(math.isfinite(value) and value > 0 for value in weights.values())
             and math.isclose(math.fsum(weights.values()), 1., rel_tol=0., abs_tol=1e-12),
             "FROZEN_SOURCE_CLIENT_WEIGHTS_CHANGED")
    if receipt["arm"] == "LOCAL":
        _require(selected["global_model"] is None and set(selected["local_models"]) == set(weights),
                 "ALL_NINE_LOCAL_MODELS_REQUIRED")
    else:
        _require(selected["global_model"] is not None, "GLOBAL_SELECTED_MODEL_REQUIRED")
    return dict(global_model=selected["global_model"], local_models=selected["local_models"]), weights


def _predict(model, pack, device, selected, receipt, weights):
    from . import train
    # train.predictions currently names its restored global state 'global'.
    state = {"global": selected["global_model"], "local_models": selected["local_models"]}
    started = time.perf_counter()
    query, anchor = train.predictions(model, pack, device, state, receipt["arm"], weights)
    elapsed = time.perf_counter() - started
    query, anchor = np.asarray(query, dtype=np.float64), np.asarray(anchor, dtype=np.float64)
    _require(query.shape == (len(pack["ids"]), 128) and anchor.size == len(pack["ids"])
             and np.isfinite(query).all() and np.isfinite(anchor).all(), "FINITE_SELECTED_MODEL_PREDICTIONS_REQUIRED")
    return query, anchor.reshape(-1), elapsed


def checked_scores(query, pack):
    from . import train
    original_metrics, original_cells = train.score_predictions(query, pack)
    independent_metrics, independent_cells = independent_score(query, pack)
    difference = max(_crosscheck(independent_metrics, original_metrics),
                     _crosscheck(independent_cells, original_cells))
    return independent_metrics, independent_cells, difference


def _archive(directory, role, query, anchor, pack):
    dense = interpolate_queries(query)
    path = directory / (role + "_predictions.npz")
    c.save_arrays(path, query_positions=c.QUERY, queries=query, predicted_anchor_encoded=anchor,
        predicted_anchor_native=native(anchor), dense_encoded=dense, prediction_native=native(dense),
        target_encoded=pack["target_encoded"], target_native=native(pack["target_encoded"]),
        original_score_mask=pack["score_mask"], effective_score_mask=effective_mask(pack["target_encoded"], pack["score_mask"]),
        loss_mask=pack["loss_mask"], anchor_label_encoded=pack["anchor_label_encoded"],
        anchor_label_native=native(pack["anchor_label_encoded"]),
        anchor_label_mask=np.asarray(pack["anchor_capacity_state"]) == 1,
        ids=pack["ids"], domains=pack["domains"])
    return path


def replay_source(model, receipt, pack, device):
    selected, weights = _selected(receipt)
    original = c.PRIVATE / "fits" / receipt["unit"]
    _require(pack["archive_sha256"] == receipt["val_archive_sha256"], "SOURCE_PACK_IDENTITY_CHANGED")
    with np.load(original / "source_validation.npz", allow_pickle=False) as archive:
        query, anchors = archive["queries"], archive["anchors"].reshape(-1)
        for key in ("ids", "domains", "target_encoded", "score_mask"):
            _require(np.array_equal(archive[key], pack[key], equal_nan=archive[key].dtype.kind in "fc"),
                     "SAVED_SOURCE_ARRAY_CHANGED_" + key)
    scores, cells, difference = checked_scores(query, pack)
    saved = c.read(original / "source_scores.json")
    difference = max(difference, _crosscheck(scores, saved["metrics"]), _crosscheck(cells, saved["cells"]))
    _require(math.isclose(scores["full"]["point_MAPE"], receipt["selected_source_point_MAPE"],
                         rel_tol=1e-11, abs_tol=1e-12), "SOURCE_SELECTION_SCORE_CHANGED")
    replay_query, replay_anchor, seconds = _predict(model, pack, device, selected, receipt, weights)
    _require(np.array_equal(query, replay_query) and np.array_equal(anchors, replay_anchor),
             "SELECTED_SOURCE_FORWARD_REPLAY_NOT_EXACT")
    directory = c.PRIVATE / "evaluation" / receipt["unit"]
    archive = _archive(directory, "source", query, anchors, pack)
    details = dict(metrics=scores, cells=cells, array_replay_max_abs_difference=difference,
                   exact_selected_forward_replay=True, source_replay_seconds=seconds)
    c.write(directory / "source_scores.json", details)
    return dict(receipt=receipt, **details, prediction_archive_sha256=c.sha(archive),
                private_scores_sha256=c.sha(directory / "source_scores.json"))


def evaluate_target(model, receipt, pack, device):
    _require(np.all(np.asarray(pack["domains"]).astype(str) == receipt["fold"]),
             "LODO_TARGET_DOMAIN_CHANGED")
    selected, weights = _selected(receipt)
    query, anchor, seconds = _predict(model, pack, device, selected, receipt, weights)
    scores, cells, difference = checked_scores(query, pack)
    directory = c.PRIVATE / "evaluation" / receipt["unit"]
    archive = _archive(directory, "target", query, anchor, pack)
    details = dict(metrics=scores, cells=cells, array_replay_max_abs_difference=difference,
                   target_inference_seconds=seconds, target_archive_sha256=pack["archive_sha256"])
    c.write(directory / "target_scores.json", details)
    return dict(receipt=receipt, **details, prediction_archive_sha256=c.sha(archive),
                private_scores_sha256=c.sha(directory / "target_scores.json"))


def domain_macro(results):
    rows = []
    for arm in c.ARMS:
        selected = [result for result in results if result["receipt"]["arm"] == arm]
        _require({result["receipt"]["fold"] for result in selected} == set(c.FOLDS), "ALL_THREE_FOLDS_REQUIRED")
        for window in WINDOWS:
            valid = [result for result in selected if result["metrics"][window]["cells"]]
            cells = [row for result in valid for row in result["cells"] if row["window"] == window]
            rows.append(dict(arm=arm, window=window, seed=c.SEED, supported_folds=len(valid),
                supported_cells=len(cells), points=sum(row["points"] for row in cells),
                **{key: float(np.mean([result["metrics"][window][key] for result in valid])) if valid else None
                   for key in RISKS},
                **{"battery_equal_" + key: float(np.mean([row[key] for row in cells])) if cells else None
                   for key in ("MAPE", "MAE", "RMSE")}))
    return rows


def fold_rows(results, role):
    return [dict(role=role, fold=result["receipt"]["fold"], arm=result["receipt"]["arm"], seed=c.SEED,
                 window=window, **result["metrics"][window])
            for result in results for window in WINDOWS]


def paired_near_tail(results):
    private_rows, public_rows = [], []
    by_identity = {(result["receipt"]["fold"], result["receipt"]["arm"]): result for result in results}
    for fold in c.FOLDS:
        for arm in c.ARMS:
            base = {(row["battery_id"], row["window"]): row
                    for row in by_identity[fold, "CENTRAL"]["cells"] if row["window"] in ("near", "tail")}
            model = {(row["battery_id"], row["window"]): row
                     for row in by_identity[fold, arm]["cells"] if row["window"] in ("near", "tail")}
            ids = sorted({key[0] for key in base} & {key[0] for key in model})
            ids = [identity for identity in ids if all((identity, window) in base and (identity, window) in model
                                                      for window in ("near", "tail"))]
            paired = []
            for identity in ids:
                row = dict(fold=fold, arm=arm, battery_id=identity)
                for window in ("near", "tail"):
                    for metric in ("MAPE", "MAE", "RMSE"):
                        row[window + "_" + metric] = model[identity, window][metric]
                        row[window + "_CENTRAL_" + metric] = base[identity, window][metric]
                        row[window + "_gain_" + metric] = base[identity, window][metric] - model[identity, window][metric]
                    row[window + "_points"] = model[identity, window]["points"]
                paired.append(row)
            private_rows.extend(paired)
            summary = dict(fold=fold, arm=arm, paired_cells=len(paired),
                           near_points=sum(row["near_points"] for row in paired),
                           tail_points=sum(row["tail_points"] for row in paired))
            for window in ("near", "tail"):
                for metric in ("MAPE", "MAE", "RMSE"):
                    for tag in ("", "CENTRAL_", "gain_"):
                        key = window + "_" + tag + metric
                        summary[key] = float(np.mean([row[key] for row in paired])) if paired else None
            summary.update(near_MAE_improved=sum(row["near_gain_MAE"] > 0 for row in paired),
                tail_MAE_improved=sum(row["tail_gain_MAE"] > 0 for row in paired),
                both_MAE_improved=sum(row["near_gain_MAE"] > 0 and row["tail_gain_MAE"] > 0 for row in paired),
                opposite_MAE_directions=sum(row["near_gain_MAE"] * row["tail_gain_MAE"] < 0 for row in paired))
            public_rows.append(summary)
    return private_rows, public_rows


def label_support(results):
    rows = []
    for result in results:
        receipt = result["receipt"]
        for window, value in result["metrics"].items():
            points = [row["points"] for row in result["cells"] if row["window"] == window]
            rows.append(dict(fold=receipt["fold"], arm=receipt["arm"], seed=c.SEED, window=window,
                cells=value["cells"], points=value["points"],
                minimum_points_per_supported_cell=min(points) if points else None,
                maximum_points_per_supported_cell=max(points) if points else None))
    return rows


def unit_cost(receipt, *, validation_cells):
    """Logical FP32 parameter payload, with validation and deployment separate."""
    arm, rounds = receipt["arm"], receipt["rounds"]
    federated = arm in ("FEDAVG", "FEDPROX", "SCAFFOLD")
    model_payload = rounds * 9 * 2 * PARAMETER_BYTES if federated else 0
    controls = model_payload if arm == "SCAFFOLD" else 0
    local_models = 9 if arm == "LOCAL" else 1
    return dict(unit=receipt["unit"], fold=receipt["fold"], arm=arm, seed=receipt["seed"],
        phase=receipt["phase"], rounds=rounds, selected_round=receipt["best_round"],
        parameters_per_model=PARAMETERS, deployment_models=local_models,
        deployment_parameter_scalars=local_models * PARAMETERS,
        deployment_parameter_fp32_bytes=local_models * PARAMETER_BYTES,
        model_communication_fp32_bytes=model_payload, control_communication_fp32_bytes=controls,
        total_parameter_and_control_communication_fp32_bytes=model_payload + controls,
        source_validation_calls=rounds, source_validation_batteries=validation_cells,
        source_validation_full_cohort_model_passes=rounds * local_models,
        source_validation_microbatch_forward_calls=rounds * local_models * math.ceil(validation_cells / c.MICROBATCH),
        source_validation_device_to_host_prediction_fp32_bytes=rounds * local_models * validation_cells * 129 * 4,
        source_validation_actual_network_bytes=0,
        communication_estimate_excludes_buffers_metadata_protocol_and_source_input_transfer=True,
        communication_is_logical_payload_in_single_machine_simulation=True,
        gradient_equivalents=receipt["gradient_equivalents"], optimizer_updates=receipt["optimizer_updates"],
        sample_presentations=receipt["sample_presentations"], label_presentations=receipt["label_presentations"],
        training_seconds=receipt["training_seconds"],
        max_cuda_allocated_bytes=receipt.get("max_cuda_allocated_bytes"))


def costs(results):
    formal = [unit_cost(result["receipt"], validation_cells=result["metrics"]["full"]["cells"])
              for result in results]
    validation_counts = {result["receipt"]["fold"]: result["metrics"]["full"]["cells"] for result in results}
    pilots = []
    for path in sorted((c.PUBLIC / "pilots").glob("*.json")):
        receipt = c.read(path)
        _require(receipt["status"] == "COMPLETE" and receipt["phase"] == "pilot"
                 and receipt["rounds"] == 2 and receipt["target_labels_read"] == 0,
                 "INVALID_PILOT_COST_RECEIPT")
        pilots.append(unit_cost(receipt, validation_cells=validation_counts[receipt["fold"]]))
    controller = c.PRIVATE / "CONTROLLER.json"
    attempts = c.read(controller).get("attempts", []) if controller.exists() else []
    failed_attempts = [attempt for attempt in attempts if attempt.get("exit_code") not in (None, 0)]
    return dict(formal=formal, completed_pilots=pilots, completed_pilot_count=len(pilots),
        controller_attempts=len(attempts), failed_controller_attempts=len(failed_attempts),
        pending_or_active_controller_attempts=sum(attempt.get("exit_code") is None for attempt in attempts),
        failed_attempt_partial_compute_included=False,
        failed_attempt_partial_compute_note="Failed-attempt partial updates need their private logs; completed receipts alone cannot measure them.",
        formal_gradient_equivalents=sum(row["gradient_equivalents"] for row in formal),
        formal_optimizer_updates=sum(row["optimizer_updates"] for row in formal),
        completed_pilot_gradient_equivalents=sum(row["gradient_equivalents"] for row in pilots),
        completed_pilot_optimizer_updates=sum(row["optimizer_updates"] for row in pilots),
        formal_training_seconds=sum(row["training_seconds"] for row in formal),
        completed_pilot_training_seconds=sum(row["training_seconds"] for row in pilots))


def _public_write(path, payload):
    def validate(value):
        if isinstance(value, dict):
            forbidden = {"battery_id", "ids", "queries", "anchors", "target_encoded", "target_native",
                         "prediction_native", "score_mask", "original_score_mask", "effective_score_mask",
                         "global_model", "local_models"}
            _require(not (set(value) & forbidden), "PRIVATE_FIELDS_IN_PUBLIC_RESULT")
            for nested in value.values():
                validate(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                validate(nested)
        elif isinstance(value, str):
            normalized = value.replace("\\", "/")
            _require(not normalized.startswith(("/home/", "/root/", "/mnt/", "/data/"))
                     and not (len(normalized) > 2 and normalized[1:3] == ":/"), "PRIVATE_ABSOLUTE_PATH_IN_PUBLIC_RESULT")
    validate(payload)
    c.write(path, payload)


def _csv(path, rows):
    scalar_rows = [{key: value for key, value in row.items() if not isinstance(value, (dict, list))} for row in rows]
    if not scalar_rows:
        return
    fields = list(dict.fromkeys(key for row in scalar_rows for key in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(scalar_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stream.getvalue(), encoding="utf-8")


def write_summary(summary):
    main = {row["arm"]: row for row in summary["target_domain_macro"] if row["window"] == "full"}
    lines = ["# SR-Mamba 联邦域泛化 F0 技术筛查", "", "## 执行与证据范围", "",
        "本轮固定 UL_PUR、RWTH、ISU_ILCC 三个 LODO 目标域及 seed 2024。全部15个 source 训练与 source 机制分析封存后，先完成15个 selected 的源域评分和独立恢复复算，再统一评价目标域。",
        "", "该结果属于三域单种子的技术筛查。目标域已有历史研发曝光，现有结果的证据范围限于本轮固定实现和协议。", "",
        "## 目标域总体风险", "", "| 模型 | 三域等权MAPE % | native MAE | native RMSE | 电池等权MAPE % |", "|---|---:|---:|---:|---:|"]
    for arm in c.ARMS:
        row = main[arm]
        lines.append(f"| {arm} | {row['MAPE']:.6f} | {row['MAE']:.8f} | {row['RMSE']:.8f} | {row['battery_equal_MAPE']:.6f} |")
    lines.extend(["", "RMSE先对每块电池有效时距误差开方，再计算域内均值和三域等权均值。电池等权MAPE另列，保留不同域样本量带来的聚合差异。", "",
                  "## 逐域结果", "", "| 目标域 | 模型 | MAPE % | native MAE | native RMSE | 电池数 | 合法点数 |", "|---|---|---:|---:|---:|---:|---:|"])
    full_rows = [row for row in summary["target_fold_windows"] if row["window"] == "full"]
    for fold in c.FOLDS:
        for arm in c.ARMS:
            row = next(value for value in full_rows if value["fold"] == fold and value["arm"] == arm)
            lines.append(f"| {fold} | {arm} | {row['MAPE']:.6f} | {row['MAE']:.8f} | {row['RMSE']:.8f} | {row['cells']} | {row['points']} |")
    lines.extend(["", "## 相对集中训练的描述性比较", ""])
    for arm in c.ARMS:
        if arm == "CENTRAL":
            continue
        gains = []
        for fold in c.FOLDS:
            base = next(row for row in full_rows if row["fold"] == fold and row["arm"] == "CENTRAL")
            model = next(row for row in full_rows if row["fold"] == fold and row["arm"] == arm)
            gains.append((fold, base["MAPE"] - model["MAPE"]))
        domain_text = "，".join(f"{fold} {gain:+.6f}" for fold, gain in gains)
        lines.append(f"- {arm} 的总体MAPE收益为 {main['CENTRAL']['MAPE'] - main[arm]['MAPE']:+.6f} 个百分点，逐域收益为 {domain_text}。正值表示误差下降。")
    lines.extend(["", "## 同电池近端与尾段", "",
        "下表仅使用同一电池同时具有101–200与1001–5000合法标签的交集。完整近端队列和该交集的支持数分别保留。正收益为CENTRAL误差减当前模型误差。", "",
        "| 域 | 模型 | 配对电池 | 近端MAE收益 | 尾段MAE收益 | 近尾方向相反数 |", "|---|---|---:|---:|---:|---:|"])
    for row in summary["same_battery_near_tail"]:
        near = "缺失" if row["near_gain_MAE"] is None else f"{row['near_gain_MAE']:+.8f}"
        tail = "缺失" if row["tail_gain_MAE"] is None else f"{row['tail_gain_MAE']:+.8f}"
        lines.append(f"| {row['fold']} | {row['arm']} | {row['paired_cells']} | {near} | {tail} | {row['opposite_MAE_directions']} |")
    cost = summary["cost"]
    lines.extend(["", "## 成本与部署边界", "",
        f"正式训练共15个单元，累计 {cost['formal_gradient_equivalents']} 个客户端batch梯度等价，{cost['formal_optimizer_updates']} 次参数更新。已完成pilot另计 {cost['completed_pilot_count']} 个单元、{cost['completed_pilot_gradient_equivalents']} 个梯度等价及 {cost['completed_pilot_optimizer_updates']} 次更新。",
        "", f"控制器共登记 {cost['controller_attempts']} 次启动，其中失败退出 {cost['failed_controller_attempts']} 次。失败尝试的部分计算量需要结合私有日志单独追溯，完成receipt的成本合计仅覆盖已完成单元。",
        "", "单个全局模型具有100,525个参数，对应402,100字节FP32参数。LOCAL部署保留9个模型，共904,725个参数、3,618,900字节FP32参数。每个22轮的FedAvg或FedProx单元，参数双向payload估算为159,231,600字节。SCAFFOLD还需同量控制变量payload，总计318,463,200字节。",
        "", "这些通信量按完整参与、双向FP32参数与控制变量估算，排除了buffers、协议开销、元数据和source输入传输。当前实现是单机模拟，实际网络传输量未测。source-validation前向次数及device-to-host预测payload单独保留。",
        "", "## 验收与局限", "",
        "源域selected前向与原归档逐值一致，原评分与独立数组评分交叉复算通过。逐电池预测、标签、mask、近尾配对明细保存在私有目录；公开文件仅保留聚合指标、支持数和认证摘要。",
        "", "共享source-validation电池可在多个LODO上下文重复出现。source表的上下文支持数与去重电池数分别记录，跨上下文均值的解释以这些固定任务为限。",
        "", "优势在于同一骨干、同一信息、配对batch及客户端梯度预算使本轮优化机制比较可追溯。风险包括单种子、三个刻意挑选的困难来源、历史开发曝光、来源样本量差异和有效标签分母差异。实际收益与机制因果需要更多独立证据。工程验收的置信度为高，本轮总体研究判断的置信度为低。", ""])
    c.REPORT.mkdir(parents=True, exist_ok=True)
    (c.REPORT / "FINAL_REPORT_ZH.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_all(device="cuda"):
    c.math_flags()
    receipts, identities = verify_source_readiness()
    ordered = sorted(receipts, key=lambda row: (c.FOLDS.index(row["fold"]), c.ARMS.index(row["arm"])))
    model, _ = c.build(device)
    source_results, source_ids = [], set()
    source_context_counts = {}
    # Every source checkpoint and score is replayed before the first test load.
    for fold in c.FOLDS:
        pack = c.load_role(fold, "val")
        source_ids.update(np.asarray(pack["ids"]).astype(str))
        source_context_counts[fold] = len(pack["ids"])
        for receipt in ordered:
            if receipt["fold"] == fold:
                source_results.append(replay_source(model, receipt, pack, device))
    source_replay = dict(status="ALL15_SELECTED_SOURCE_SCORES_AND_FORWARDS_REPLAYED", **identities,
        units=[dict(unit=result["receipt"]["unit"], prediction_archive_sha256=result["prediction_archive_sha256"],
                    private_scores_sha256=result["private_scores_sha256"],
                    array_replay_max_abs_difference=result["array_replay_max_abs_difference"],
                    exact_selected_forward_replay=result["exact_selected_forward_replay"]) for result in source_results],
        unique_source_validation_batteries=len(source_ids), source_validation_context_counts=source_context_counts,
        source_validation_battery_contexts=sum(source_context_counts.values()), target_data_reads=0)
    _public_write(c.PUBLIC / "SOURCE_SCORE_REPLAY.json", source_replay)
    # Recheck both global source seals after completing all replay work.
    verify_source_readiness()
    target_results, target_ids = [], set()
    for fold in c.FOLDS:
        pack = c.load_role(fold, "test")
        ids = set(np.asarray(pack["ids"]).astype(str))
        _require(not target_ids.intersection(ids), "BATTERY_APPEARS_IN_MULTIPLE_TARGET_FOLDS")
        target_ids.update(ids)
        for receipt in ordered:
            if receipt["fold"] == fold:
                result = evaluate_target(model, receipt, pack, device)
                target_results.append(result)
                _public_write(c.PUBLIC / "evaluations" / (receipt["unit"] + ".json"), dict(
                    status="TARGET_EVALUATED_AFTER_ALL_SOURCE_SEALS", fold=fold, arm=receipt["arm"], seed=c.SEED,
                    unit=receipt["unit"], selected_sha256=receipt["selected_sha256"], **identities,
                    prediction_archive_sha256=result["prediction_archive_sha256"],
                    private_scores_sha256=result["private_scores_sha256"], metrics=result["metrics"],
                    target_archive_sha256=result["target_archive_sha256"],
                    target_inference_seconds=result["target_inference_seconds"],
                    array_replay_max_abs_difference=result["array_replay_max_abs_difference"]))
    _require(len(source_results) == len(target_results) == 15, "ALL15_SOURCE_AND_TARGET_RESULTS_REQUIRED")
    pair_private, pair_public = paired_near_tail(target_results)
    c.write(c.PRIVATE / "evaluation" / "SAME_BATTERY_NEAR_TAIL.json", pair_private)
    summary = dict(status="COMPLETE_F0_3FOLD_SEED2024", **identities, formal_source_fits=15, target_units=15,
        folds=list(c.FOLDS), seeds=[c.SEED], evidence_scope="technical_screening_historically_exposed_three_domains_one_seed",
        independent_10domain_confirmation=False, target_used_for_selection=False,
        source_validation_unique_batteries=len(source_ids), source_validation_context_counts=source_context_counts,
        source_validation_battery_contexts=sum(source_context_counts.values()), target_unique_batteries=len(target_ids),
        source_fold_windows=fold_rows(source_results, "source_validation"),
        target_fold_windows=fold_rows(target_results, "target"), target_domain_macro=domain_macro(target_results),
        source_label_support=label_support(source_results), target_label_support=label_support(target_results),
        same_battery_near_tail=pair_public, cost=costs(source_results),
        scoring_definition=dict(native_inverse="float32(0.8)+float32(0.2)*float32(encoded), then float64 errors",
            RMSE="per_cell_sqrt_mean_squared_error_then_domain_cell_mean_then_available_domain_mean",
            MAPE="100*mean_absolute_native_error_over_positive_native_target; cell_then_domain_equal",
            point_MAPE="native_valid_point_weighted_MAPE; source_checkpoint_selection_only",
            windows=WINDOWS, coordinates="provided_record_indices"))
    _public_write(c.PUBLIC / "FINAL_RESULTS.json", summary)
    _csv(c.PUBLIC / "TARGET_FOLD_WINDOW_METRICS.csv", summary["target_fold_windows"])
    _csv(c.PUBLIC / "SOURCE_FOLD_WINDOW_METRICS.csv", summary["source_fold_windows"])
    _csv(c.PUBLIC / "TARGET_DOMAIN_MACRO.csv", summary["target_domain_macro"])
    _csv(c.PUBLIC / "SAME_BATTERY_NEAR_TAIL.csv", pair_public)
    _csv(c.PUBLIC / "FORMAL_COST.csv", summary["cost"]["formal"])
    _csv(c.PUBLIC / "PILOT_COST.csv", summary["cost"]["completed_pilots"])
    write_summary(summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluate_all(args.device)
