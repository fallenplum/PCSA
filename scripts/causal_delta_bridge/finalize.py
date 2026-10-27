"""Barrier-gated inner evaluation and saved-prediction P1 aggregation.

No fitting, alpha selection, publication, P2 training or outer access occurs
here. P1b reuses authenticated P1a neural predictions and all Ridge predictions.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import time

import numpy as np

from . import common as c, data, decisions, metrics


ARCHIVE_KEYS = ("queries", "prediction", "target_encoded", "target_mask", "provenance",
                "ids", "domains", "anchor", "query_cycles", "query_indices")


def _path(root, relative):
    c.require(isinstance(relative, str) and relative and ":" not in relative and
              not Path(relative).is_absolute() and ".." not in Path(relative).parts,
              "SAFE_PRIVATE_RELATIVE_PATH_REQUIRED")
    result = (Path(root) / relative).resolve()
    c.require(result.is_relative_to(Path(root).resolve()), "PRIVATE_PATH_ESCAPE")
    return result


def _relative(path):
    return Path(path).resolve().relative_to(c.ROOT.resolve()).as_posix()


def _jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def _csv(path, rows):
    c.require(bool(rows), "NONEMPTY_PUBLIC_AGGREGATE_TABLE_REQUIRED")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    c.public_guard({key: None for key in keys})
    for row in rows:
        c.public_guard(row)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def independent_full_metrics(archive):
    """Independent decoded-native implementation of the three main metrics.

    First average each battery's supported future error, then equally weight
    supported domains. No query flattening or seed sample multiplication.
    """
    pred, target, mask = (np.asarray(archive[key]) for key in ("prediction", "target_encoded", "target_mask"))
    c.require(pred.shape == target.shape == mask.shape and pred.ndim == 2 and pred.shape[1] == 5000 and
              mask.dtype == np.bool_ and not mask[:, :100].any(), "INDEPENDENT_SCORER_SCHEMA_CHANGED")
    c.require(len(archive["ids"]) == len(archive["domains"]) == len(pred) and
              len(set(map(str, archive["ids"]))) == len(pred), "INDEPENDENT_SCORER_IDENTITIES_CHANGED")
    domain_rows = defaultdict(list)
    unsupported = 0
    for i, domain in enumerate(archive["domains"]):
        valid = mask[i]
        if not valid.any():
            unsupported += 1
            continue
        truth = .8 + .2 * target[i, valid].astype(np.float64)
        estimate = .8 + .2 * pred[i, valid].astype(np.float64)
        c.require(np.isfinite(truth).all() and np.isfinite(estimate).all(), "NONFINITE_INDEPENDENT_MAIN_SCORE")
        absolute = np.abs(estimate - truth)
        domain_rows[str(domain)].append({"points": int(valid.sum()),
            "mape": float(100. * np.sum(absolute / np.maximum(np.abs(truth), 1e-6)) / len(absolute)),
            "mae": float(np.sum(absolute) / len(absolute)),
            "rmse": math.sqrt(float(np.sum(absolute ** 2) / len(absolute)))})
    by_domain = {}
    for domain in sorted(set(map(str, archive["domains"]))):
        values = domain_rows[domain]
        by_domain[domain] = {"batteries": len(values), "points": sum(r["points"] for r in values),
            **{key: metrics.mean([r[key] for r in values]) for key in ("mape", "mae", "rmse")}}
    supported = [r for r in by_domain.values() if r["batteries"]]
    return {"batteries": sum(r["batteries"] for r in supported),
        "unsupported_batteries": unsupported, "points": sum(r["points"] for r in supported),
        "domains": len(supported), "by_domain": by_domain,
        **{key: metrics.mean([r[key] for r in supported]) for key in ("mape", "mae", "rmse")}}


def _independent_comparison(full, recomputed):
    differences = []
    for key in ("batteries", "unsupported_batteries", "points", "domains"):
        c.require(full[key] == recomputed[key], "INDEPENDENT_MAIN_SUPPORT_CHANGED")
    c.require(set(full["by_domain"]) == set(recomputed["by_domain"]), "INDEPENDENT_MAIN_DOMAINS_CHANGED")
    for old, new in [(full, recomputed), *[(full["by_domain"][d], recomputed["by_domain"][d]) for d in full["by_domain"]]]:
        for key in ("mape", "mae", "rmse"):
            if old[key] is None:
                c.require(new[key] is None, "INDEPENDENT_MAIN_NA_CHANGED")
            else:
                difference = abs(float(old[key]) - float(new[key]))
                c.require(math.isclose(float(old[key]), float(new[key]), rel_tol=1e-10, abs_tol=1e-11),
                          "INDEPENDENT_NATIVE_MAIN_METRIC_DISAGREES")
                differences.append(difference)
    return max(differences, default=0.)


def _archive(path, expected, source_support):
    with np.load(path, allow_pickle=False) as saved:
        c.require(set(saved.files) == set(ARCHIVE_KEYS), "EXACT_INNER_PREDICTION_SCHEMA_REQUIRED")
        values = {key: saved[key].copy() for key in ARCHIVE_KEYS}
    for key in ("ids", "domains", "anchor", "target_encoded", "target_mask", "provenance"):
        c.require(np.array_equal(values[key], expected[key]), "INNER_PREDICTION_TARGET_COHORT_OR_ANCHOR_CHANGED")
    c.require(np.array_equal(values["query_cycles"], c.query_cycles()) and
              np.array_equal(values["query_indices"], c.query_indices()), "INNER_INTEGER_QUERY_GRID_CHANGED")
    exact_dense = metrics.dense_from_queries(values["queries"])
    c.require(np.array_equal(exact_dense, values["prediction"]), "SAVED_INNER_INTERPOLATION_NOT_EXACT")
    summary, rows = metrics.score(values["prediction"], values["target_encoded"], values["target_mask"],
        values["ids"], values["domains"], source_support=source_support,
        provenance=values["provenance"], offset_group=expected["origin_offset_group"])
    independent = independent_full_metrics(values)
    difference = _independent_comparison(summary["full"], independent)
    cohort = c.array_sha({key: values[key] for key in ("ids", "domains", "anchor", "target_encoded", "target_mask", "provenance")})
    return summary, rows, {"independent_native_main_metric_max_absolute_difference": difference,
        "independent_main_metric_recomputations": 1, "cohort_sha256": cohort,
        "saved_prediction_sha256": c.sha(path), "model_forwards_during_saved_recompute": 0}


def _barrier(stage):
    c.require(stage in ("p1a", "p1b"), "ONLY_REGISTERED_STAGE_ALLOWED")
    path = c.PUBLIC / (stage.upper() + "_SOURCE_COMPLETE.json")
    # Authenticate every source selection before inner data/model construction.
    barrier = data._verify_source_barrier(path)
    c.require(barrier["stage"] == stage, "STAGE_SOURCE_BARRIER_MISMATCH")
    return path, barrier


def _source_items(barrier):
    return {u["unit_id"]: u for u in barrier["units"]}


def _check_inner_receipt(unit, item, lock_sha, current_barrier, *, stage):
    directory = c.PRIVATE / "inner" / unit["unit_id"]
    path = directory / "receipt.json"
    receipt = c.read(path)
    c.require(receipt.get("status") == "COMPLETE" and receipt.get("unit_id") == unit["unit_id"] and
              receipt.get("lock_sha256") == lock_sha and receipt.get("selected_checkpoint_sha256") == item["selected_sha256"] and
              receipt.get("source_receipt_sha256") == item["receipt_sha256"] and
              receipt.get("source_external_receipt_sha256") == item["external_receipt_sha256"],
              "INNER_SELECTED_SOURCE_IDENTITY_CHANGED")
    allowed = {c.sha(current_barrier)}
    if stage == "p1b" and unit["seed"] in (42, 3407):
        old = c.PUBLIC / "P1A_SOURCE_COMPLETE.json"
        data._verify_source_barrier(old)
        allowed.add(c.sha(old))
    c.require(receipt["source_barrier_sha256"] in allowed, "INNER_ORIGINAL_SELECTION_BARRIER_CHANGED")
    for name, digest in receipt["private_artifact_sha256"].items():
        c.require(Path(name).name == name and c.sha(directory / name) == digest, "INNER_PRIVATE_ARTIFACT_CHANGED")
    return receipt


def _neural_inner(unit, item, lock, source_barrier, pack, support, *, stage, resume):
    directory = c.PRIVATE / "inner" / unit["unit_id"]
    receipt_path, prediction_path = directory / "receipt.json", directory / "predictions.npz"
    lock_sha = c.sha(c.LOCK)
    if receipt_path.exists():
        receipt = _check_inner_receipt(unit, item, lock_sha, source_barrier, stage=stage)
        summary, rows, audit = _archive(prediction_path, pack, support)
        metrics.assert_same(receipt["summary"], summary)
        c.require(audit["cohort_sha256"] == receipt["recompute"]["cohort_sha256"], "REUSED_INNER_COHORT_CHANGED")
        return receipt, summary, rows, audit, True
    if stage == "p1b" and unit["seed"] in (42, 3407):
        raise RuntimeError("P1B_REQUIRES_AUTHENTICATED_P1A_PREDICTIONS_NO_OLD_SEED_REFORWARD")
    directory.mkdir(parents=True, exist_ok=True)
    claim_path = directory / "claim.json"
    claim = {"unit_id": unit["unit_id"], "lock_sha256": lock_sha,
        "selected_checkpoint_sha256": item["selected_sha256"],
        "source_receipt_sha256": item["receipt_sha256"],
        "source_external_receipt_sha256": item["external_receipt_sha256"],
        "source_barrier_sha256": c.sha(source_barrier), "inner_evaluation_attempts_started": 0}
    if claim_path.exists():
        c.require(resume, "PARTIAL_INNER_EVALUATION_REQUIRES_EXPLICIT_RESUME")
        old = c.read(claim_path)
        c.require(all(old.get(k) == v for k, v in claim.items() if k != "inner_evaluation_attempts_started"),
                  "PARTIAL_INNER_IDENTITY_CHANGED")
        claim = old
    else:
        c.write(claim_path, claim, exclusive=True)
    if not prediction_path.exists():
        import torch
        from .train import evaluate_model, save_evaluation
        from src.models.causal_delta_bridge.model import build, state_hash
        selected_path = _path(c.PRIVATE, item["selected_path"])
        c.require(c.sha(selected_path) == item["selected_sha256"], "SELECTED_STATE_CHANGED_BEFORE_INNER")
        device = torch.device(lock["device"])
        state = torch.load(selected_path, map_location=device, weights_only=False)
        c.require(state["lock_sha256"] == lock_sha and state["unit"] == unit and
                  state_hash(state["model"]) == state["model_state_sha256"], "INNER_CHECKPOINT_METADATA_CHANGED")
        model, _, _ = build(unit["arm"], int(unit["seed"]), device)
        model.load_state_dict(state["model"], strict=True)
        claim["inner_evaluation_attempts_started"] += 1
        c.write(claim_path, claim)
        queries, prediction, original_summary, _ = evaluate_model(model, pack, device, source_support=support)
        save_evaluation(prediction_path, queries, prediction, pack)
        del model, state
    else:
        c.require(resume, "PARTIAL_SAVED_INNER_PREDICTIONS_REQUIRE_EXPLICIT_RESUME")
        original_summary = None
    summary, rows, audit = _archive(prediction_path, pack, support)
    if original_summary is not None:
        metrics.assert_same(original_summary, summary)
    rows_path = directory / "metrics_rows.jsonl"
    _jsonl(rows_path, rows)
    receipt = {"status": "COMPLETE", "phase": "inner", "unit_id": unit["unit_id"],
        "task": unit["task"], "arm": unit["arm"], "seed": unit["seed"], "lock_sha256": lock_sha,
        "selected_checkpoint_sha256": item["selected_sha256"], "source_receipt_sha256": item["receipt_sha256"],
        "source_external_receipt_sha256": item["external_receipt_sha256"],
        "source_barrier_sha256": c.sha(source_barrier), "summary": summary, "recompute": audit,
        "inner_evaluation_attempts_started": claim["inner_evaluation_attempts_started"],
        "private_artifact_sha256": {"predictions.npz": c.sha(prediction_path),
                                   "metrics_rows.jsonl": c.sha(rows_path), "claim.json": c.sha(claim_path)},
        "predictor_receives_only_prefix_features": True, "outer_evaluations": 0,
        "neural_fits": 0, "optimizer_updates": 0}
    c.write(receipt_path, receipt)
    return receipt, summary, rows, audit, False


def _domain_table(records):
    out = []
    for record in records:
        for window, group in record["summary"].items():
            for domain, values in group["by_domain"].items():
                out.append({"task": record["task"], "seed": record["seed"], "model": record["model"],
                    "domain": domain, "window": window, "batteries": values["batteries"], "points": values["points"],
                    **{metric: values[metric] for metric in metrics.METRICS}})
    return out


def _aggregate_table(table):
    """Seed-average each task/domain, then equal domains; never pool points."""
    tasks = defaultdict(list)
    for row in table:
        tasks[row["model"], row["task"], row["domain"], row["window"]].append(row)
    means = []
    for (model, task, domain, window), group in sorted(tasks.items()):
        c.require(len({(r["batteries"], r["points"]) for r in group}) == 1, "AGGREGATED_SEED_SUPPORT_CHANGED")
        first = group[0]
        means.append({"scope": "task_seed_mean", "model": model, "task": task, "domain": domain,
            "seed": "mean" if model.startswith("NEURAL_") else "unseeded", "window": window,
            "batteries": first["batteries"], "points": first["points"], "supported_domains": int(first["batteries"] > 0),
            **{m: metrics.mean([r[m] for r in group]) if first["batteries"] else None for m in metrics.METRICS}})
    out = list(means)
    for model in sorted({r["model"] for r in table}):
        for window in sorted({r["window"] for r in table}):
            supported = [r for r in means if r["model"] == model and r["window"] == window and r["batteries"]]
            out.append({"scope": "global_seed_mean", "model": model, "task": "all", "domain": "equal_domain",
                "seed": "mean" if model.startswith("NEURAL_") else "unseeded", "window": window,
                "batteries": sum(r["batteries"] for r in supported), "points": sum(r["points"] for r in supported),
                "supported_domains": len(supported), **{m: metrics.mean([r[m] for r in supported]) for m in metrics.METRICS}})
            for seed in sorted({str(r["seed"]) for r in table if r["model"] == model}):
                supported = [r for r in table if r["model"] == model and r["window"] == window and
                             str(r["seed"]) == seed and r["batteries"]]
                out.append({"scope": "global_single_seed", "model": model, "task": "all", "domain": "equal_domain",
                    "seed": seed, "window": window, "batteries": sum(r["batteries"] for r in supported),
                    "points": sum(r["points"] for r in supported), "supported_domains": len(supported),
                    **{m: metrics.mean([r[m] for r in supported]) for m in metrics.METRICS}})
    return out


def _offset_table(records):
    buckets = defaultdict(list)
    for record in records:
        for row in record["rows"]:
            buckets[record["model"], record["task"], record["seed"], row["domain"], row["window"], row["offset_group"]].append(row)
    out = []
    for (model, task, seed, domain, window, offset), rows in buckets.items():
        supported = [r for r in rows if r["points"]]
        out.append({"model": model, "task": task, "seed": seed, "domain": domain, "window": window,
            "source_defined_origin_offset_group": offset, "batteries": len(supported),
            "points": sum(r["points"] for r in supported), "unsupported_batteries": len(rows) - len(supported),
            **{m: metrics.mean([r[m] for r in supported]) for m in metrics.METRICS}})
    return out


def _paired_table(records, best_ridge):
    buckets = defaultdict(list)
    for record in records:
        for row in record["rows"]:
            if row["points"]:
                buckets[record["model"], record["task"], row["domain"], row["window"], row["battery_id"]].append(row)
    risks = {key: {"points": values[0]["points"], **{m: metrics.mean([r[m] for r in values]) for m in ("mape", "mae", "rmse")}}
             for key, values in buckets.items()}
    comparisons = [("NEURAL_A", "NEURAL_N"), ("NEURAL_D", "NEURAL_N"), ("NEURAL_D", "NEURAL_A"),
                   ("RIDGE_A", "RIDGE_S"), ("RIDGE_D", "RIDGE_S"), ("RIDGE_D", "RIDGE_A"),
                   ("NEURAL_D", "RIDGE_" + best_ridge)]
    out = []
    for candidate, reference in comparisons:
        paired = defaultdict(list)
        for (model, task, domain, window, bid), value in risks.items():
            if model != candidate:
                continue
            c.require((reference, task, domain, window, bid) in risks, "PAIR_BATTERY_SUPPORT_CHANGED")
            old = risks[reference, task, domain, window, bid]
            c.require(old["points"] == value["points"], "PAIR_VALID_POINT_SUPPORT_CHANGED")
            paired[task, domain, window].append((value, old))
        for (task, domain, window), values in paired.items():
            out.append({"candidate": candidate, "reference": reference, "task": task, "domain": domain,
                "window": window, "risk_aggregation": "mean_seed_risk_per_battery_before_pairing; Ridge_unseeded",
                "paired_batteries": len(values), "points": sum(v[0]["points"] for v in values),
                **{m + "_improved_batteries": sum(new[m] < old[m] for new, old in values) for m in ("mape", "mae", "rmse")},
                **{m + "_improvement_fraction": metrics.mean([float(new[m] < old[m]) for new, old in values]) for m in ("mape", "mae", "rmse")},
                **{m + "_candidate_minus_reference": metrics.mean([new[m] - old[m] for new, old in values]) for m in ("mape", "mae", "rmse")}})
    return out


def _execution_counts(barrier, source_receipts):
    ledgers, shuffle, seen_arms, initial = [], {}, defaultdict(set), {}
    by_id = {r["unit_id"]: r for r in source_receipts}
    for item in barrier["units"]:
        directory = _path(c.PRIVATE, item["receipt_path"]).parent
        receipt = by_id[item["unit_id"]]
        for name in ("attempt_ledger.json", "orders.json", "history.json"):
            c.require(c.sha(directory / name) == receipt["private_artifact_sha256"][name],
                      "SOURCE_ACCOUNTING_OR_SAMPLE_ORDER_ARTIFACT_CHANGED")
        ledger, orders, history = (c.read(directory / name) for name in
                                    ("attempt_ledger.json", "orders.json", "history.json"))
        c.require(len(orders) == len(history) == receipt["completed_epochs"], "SOURCE_HISTORY_LENGTH_CHANGED")
        for row in orders:
            key = item["task"], item["seed"], row["epoch"]
            c.require(key not in shuffle or shuffle[key] == row["sample_order_sha256"],
                      "N_A_D_COMMON_EPOCH_SHUFFLE_DIFFERS")
            shuffle[key] = row["sample_order_sha256"]
            seen_arms[key].add(item["arm"])
        key = item["task"], item["seed"]
        value = receipt["initial_state_sha256"], receipt["shared_initial_sha256"]
        c.require(key not in initial or initial[key] == value, "N_A_D_SOURCE_INITIALIZATION_DIFFERS")
        initial[key] = value
        ledgers.append(ledger)
    attempts = [a for ledger in ledgers for a in ledger["attempts"]]
    parameter_audit = {}
    for arm in c.ARMS:
        group = [r for r in source_receipts if r["arm"] == arm]
        parameter_audit[arm] = {
            "registered_counts": sorted({r["registered_parameters"] for r in group}),
            "known_unused_registered_counts": sorted({r["known_unused_registered_parameters"] for r in group}),
            "observed_gradient_path_parameter_range": [min(r["forward_gradient_parameters"] for r in group),
                                                       max(r["forward_gradient_parameters"] for r in group)],
            "observed_nonzero_gradient_parameter_range": [min(r["nonzero_gradient_parameters"] for r in group),
                                                          max(r["nonzero_gradient_parameters"] for r in group)]}
    return {"formal_valid_neural_configurations": len(barrier["units"]), "completed": len(source_receipts),
        "failed_final_neural_configurations": 0, "not_started_in_this_stage": 0,
        "training_fit_attempts": sum(r["fit_process_attempts"] for r in source_receipts),
        "additional_training_fit_attempts": sum(r["fit_process_attempts"] - 1 for r in source_receipts),
        "failed_or_interrupted_training_fit_attempt_records": sum(a["status"] != "COMPLETE" for a in attempts),
        "cache_return_worker_processes_not_counted_as_training_fit_attempts": True,
        "checkpointed_effective_epochs": sum(r["completed_epochs"] for r in source_receipts),
        "effective_optimizer_step_attempts": sum(r["effective_step_attempts"] for r in source_receipts),
        "effective_successful_updates": sum(r["effective_successful_updates"] for r in source_receipts),
        "effective_AMP_skipped_steps": sum(r["effective_amp_skips"] for r in source_receipts),
        "physical_optimizer_step_attempts_recorded": sum(r["physical_step_attempts"] for r in source_receipts),
        "physical_successful_updates_recorded": sum(r["physical_successful_updates"] for r in source_receipts),
        "physical_AMP_skipped_steps_recorded": sum(r["physical_amp_skips"] for r in source_receipts),
        "empty_batches_skipped": sum(r["skipped_empty_batches"] for r in source_receipts),
        "debug_optimizer_updates": sum(r.get("debug_optimizer_updates", 0) for r in source_receipts),
        "source_checkpointed_training_seconds": math.fsum(r["seconds"] for r in source_receipts),
        "source_sample_order_task_seed_epoch_keys": len(shuffle),
        "three_arm_common_epoch_order_checks": sum(len(arms) == 3 for arms in seen_arms.values()),
        "parameter_audit_by_arm": parameter_audit,
        "outer_evaluations": 0, "new_neural_fits_during_finalization": 0,
        "new_optimizer_updates_during_finalization": 0}


def _write_reports(stage, decision, aggregates, execution, audit):
    report_path = c.REPORT / ("RESULTS_" + stage + ".md")
    full = {(r["model"], r["window"]): r for r in aggregates if r["scope"] == "global_seed_mean"}
    lines = ["# 合法前缀 → legacy processed future：" + stage, "",
        "本轮是既有开发域上的桥接与归因，不是独立盲测或新算法。输入为canonical supplied-cycle 1–100的记录局部VIQ/SOH；原processed prefix未用于输入或anchor。标签为原分母/原数值的processed SOH，主mask排除没有实际提供记录坐标支持的派生/外推点。这里的causal仅指已提供数据产品内部计算依赖，不认证未知上游仪器流程。", "",
        "**终点限制：旧终点是processed序列末端，未统一核实为80% EOL；不能宣称已验证完整80% EOL轨迹。第5000圈之后不在本轮范围。**", "",
        "|模型|等域MAPE %|MAE（SOH比例）|RMSE（SOH比例）|近端MAE|中端MAE|远端MAE|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(v):
        return "NA" if v is None else f"{v:.8f}"
    def ratio(v):
        return "NA" if v is None else f"{v * 100:.6f}%"
    for model in ("NEURAL_N", "NEURAL_A", "NEURAL_D", "RIDGE_S", "RIDGE_A", "RIDGE_D"):
        row = full[model, "full"]
        lines.append("|" + "|".join([model, fmt(row["mape"]), fmt(row["mae"]), fmt(row["rmse"]),
            *[fmt(full[model, w]["mae"]) for w in ("near", "mid", "far")]]) + "|")
    comparisons = decision["comparisons"]
    lines += ["", "## 本轮必须回答的五个问题", "",
        f"1. RAW增量：A相对N的完整MAPE相对改善={ratio(comparisons['A_vs_N']['full']['MAPE_relative_gain'])}，D相对N={ratio(comparisons['D_vs_N']['full']['MAPE_relative_gain'])}。正数为改善，负数为恶化；这是相同SOH/anchor/共同mask之外的数值内容比较，N仍含缺测信息。", "",
        f"2. 差分是否优于绝对输入：D相对A的完整MAPE相对改善={ratio(comparisons['D_vs_A']['full']['MAPE_relative_gain'])}；差分稳定GO={decision['p1_delta_go']}，评估状态={decision['p1_delta_go_assessment']}。D/A同时改变静态水平、范数和优化条件，不解释为纯物理因果。", "",
        f"3. 简单Ridge是否获得相同收益：全四域MAPE最小变体={decision['ridge']['strongest_variant']}；D−Ridge MAPE={fmt(decision['ridge']['D_minus_strongest_Ridge_MAPE'])}个百分点，标签={decision['ridge']['neural_advantage_label']}。这个参照也在同一开发数据上选择，不能称独立确认；Ridge使用固定摘要，不是神经编码器充分利用全部RAW的严格反证。", "",
        "4. 跨域与近远端代价：逐域/seed/跨度/源监督0域、1域、多域及origin-offset分层见CSV。MAPE/MAE/RMSE先逐电池、再域内、再四inner域与seed等权；NA跨度只按共同有支持域汇总并保留数量，不能作为整组风险门槛通过。源监督分组以不晚于该位置的最近query节点域数固定分段，不能把它过度解释为插值两端均无监督。删去任一域的方向保存在P1_DECISION，逐电池先平均同模型seed风险再配对，不把seed当独立电池。", "",
        f"5. 下一阶段进入条件：P2四条件全满足={decision['p2_entry']['all_four_conditions_met']}；缺失项={', '.join(decision['p2_entry']['missing_conditions'])}。本轮不自动训练P2/P3，也不把配准难点或全文精读写成已完成。", "",
        "## 门槛、诊断与执行账", "",
        f"阶段决定：**{decision['status']}**；扩展第三seed={decision['extension_allowed']}，允许新增fits={decision['additional_neural_fits']}。未过项：{', '.join(decision['failed_checks']) or '无'}。门槛是资源决策规则，不是成功概率或统计显著性。比例阈值不是MAPE百分点。", "",
        "Level/shape沿用旧N36定义：对每块电池，e=预测−真实(native SOH)，b=完整有效未来mean(e)；level=b²，shape_W=mean_W((e−b)²)，cross_W=2b·mean_W(e−b)，MSE_W=level+shape_W+cross_W。分窗口仍使用完整未来b，所以交叉项可以不为0，诊断不替代主指标。", "",
        "origin-offset分组边界仅由source-train分位点冻结；group=-1为缺少可定位的processed SOH100，不按inner标签选择路由或阈值。未知清洗来源与声明清洗标志可能重叠，不能把SOH_original当作仪器原值。", "",
        f"已完成有效神经配置{execution['completed']}；本阶段未启动0、最终失败0；训练ledger拟合尝试{execution['training_fit_attempts']}，失败/中断训练尝试记录{execution['failed_or_interrupted_training_fit_attempt_records']}，有效epoch{execution['checkpointed_effective_epochs']}，有效成功更新{execution['effective_successful_updates']}，物理记录成功更新{execution['physical_successful_updates_recorded']}，AMP跳步{execution['physical_AMP_skipped_steps_recorded']}，调试更新{execution['debug_optimizer_updates']}。额外训练尝试不是额外科学配置，恢复/失效记录保留；直接返回已有完成缓存的worker启动不计入训练ledger，因此这些次数不等于OS进程总数，实际退出记录另存execution外部账。", "",
        f"本次保存预测复算{audit['saved_prediction_recomputations']}个神经/Ridge包，独立native主指标最大绝对差{audit['maximum_independent_native_main_absolute_difference']:.3g}。P1b复用P1a的24个模型内域预测及已有Ridge，不重训、不重新选alpha。置信区间本入口未计算；提供种子波动、逐域与逐电池配对比例，不能把开发选择或任务暴露通过普通重采样消除。", "",
        "优势：合法前缀、统一标签坐标与评分集合，N/A/D同图同初值及训练规则，且配套三种同合同Ridge。风险：旧开发域反复曝光、观测支持不齐、标签清洗/终点语义有限，差分尺度及优化条件仍不同。结果只约束这套数据、模型和预算，不能宣称RAW理论上无信息、唯一物理机制或任意新域泛化。", "",
        "本轮到P1结束；不新增窗口、loss、骨干、额外seed或outer评价。", ""]
    if execution.get("parameter_audit_by_arm"):
        lines += ["参数审计（注册总数不等于有效容量；梯度路径/非零梯度范围来自source首epoch实际记录）：", "",
            "|臂|注册参数计数|已知未使用注册参数|有梯度路径参数范围|非零梯度参数范围|",
            "|---|---|---|---|---|"]
        for arm, value in execution["parameter_audit_by_arm"].items():
            lines.append(f"|{arm}|{value['registered_counts']}|{value['known_unused_registered_counts']}|"
                         f"{value['observed_gradient_path_parameter_range']}|{value['observed_nonzero_gradient_parameter_range']}|")
        lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines))
    next_lines = ["# 下一阶段机制研究进入条件", "",
        "本页是证据清单，不是P2模型完成声明或训练授权。", "",
        "|条件|满足|证据状态|", "|---|---|---|"]
    for key, value in decision["p2_entry"]["conditions"].items():
        next_lines.append(f"|{key}|{value['met']}|{value['assessment']}|")
    next_lines += ["", "P1稳定差分门槛与神经优势标签分开：" + decision["ridge"]["neural_advantage_label"], "",
        "缺少的最小工作是补齐未满足条件的证据。若P1未GO，保留失败/风险结果，不启动配准模型；若P1_GO但几何困难、最近邻全文差异或单一冻结机制协议未建立，也不能自动进入P2。没有在本入口新增配准超参搜索或假定已完成文献精读。", "",
        "P2/P3及outer训练/评估不在本轮执行范围。", ""]
    next_path = c.REPORT / ("NEXT_RESEARCH_DECISION_" + stage + ".md")
    with next_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(next_lines))
    paths = [_relative(report_path), _relative(next_path)]
    if not decision["extension_allowed"]:
        terminal = c.REPORT / "NEXT_RESEARCH_DECISION.md"
        with terminal.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(next_lines))
        paths.append(_relative(terminal))
    return paths


def finalize_stage(stage, *, resume=False):
    """Evaluate only after the complete source barrier; never publish or train."""
    from .execution import checked_lock
    lock, lock_sha = checked_lock()
    source_barrier, barrier = _barrier(stage)
    c.require(barrier["lock_sha256"] == lock_sha, "FINALIZER_SOURCE_LOCK_CHANGED")
    phase = c.PRIVATE / "finalization" / stage
    done_path = phase / "DONE.json"
    if done_path.exists():
        done = c.read(done_path)
        c.require(done["lock_sha256"] == lock_sha and done["source_barrier_sha256"] == c.sha(source_barrier),
                  "COMPLETED_FINALIZATION_IDENTITY_CHANGED")
        for item in done["public_files"]:
            c.require(c.sha(_path(c.ROOT, item["path"])) == item["sha256"], "COMPLETED_FINALIZATION_REPORT_CHANGED")
        return {"status": done["status"], "decision": c.read(c.PUBLIC / ("P1_DECISION_" + stage + ".json")),
                "public_paths": [item["path"] for item in done["public_files"]]}
    claim = phase / "CLAIM.json"
    if claim.exists():
        old = c.read(claim)
        c.require(resume and old["lock_sha256"] == lock_sha and old["source_barrier_sha256"] == c.sha(source_barrier),
                  "PARTIAL_FINALIZATION_REQUIRES_SAME_CONFIG_RESUME")
    else:
        c.write(claim, {"stage": stage, "lock_sha256": lock_sha, "source_barrier_sha256": c.sha(source_barrier),
                        "new_fits": 0, "optimizer_updates": 0}, exclusive=True)
    records, neural, ridge_records, source_receipts, supports_public = [], [], [], [], []
    audits, reused_neural = [], 0
    began = time.monotonic()
    try:
        selected_items = _source_items(barrier)
        expected = {(u["task"], u["arm"], u["seed"]) for u in barrier["units"]}
        units = [u for u in lock["units"] if (u["task"], u["arm"], u["seed"]) in expected]
        c.require(len(units) == barrier["expected_units"], "LOCK_AND_SOURCE_STAGE_MATRIX_CHANGED")
        cohort_hashes = {}
        for task in c.TASKS:
            manifest = data.load_manifest(task)
            support = c.source_domain_counts(manifest)
            for row in manifest["source_query_support"]:
                for domain, count in row["by_domain"].items():
                    supports_public.append({"task": task, "query_cycle": row["query_cycle"],
                        "source_batteries": row["battery_count"], "source_domains": row["domain_count"],
                        "source_domain": domain, "source_domain_batteries": count})
            prefix = data.load_pack(task, "inner_prefix", allow_inner=True)
            target = data.load_inner_target(task, source_barrier=source_barrier)
            c.require(np.array_equal(prefix["ids"], target["ids"]) and np.array_equal(prefix["domains"], target["domains"]),
                      "INNER_PREFIX_TARGET_IDENTITY_ORDER_CHANGED")
            pack = {**prefix, **target}
            for unit in [u for u in units if u["task"] == task]:
                item = selected_items[unit["unit_id"]]
                source_receipt = c.read(_path(c.PRIVATE, item["receipt_path"]))
                source_receipts.append(source_receipt)
                receipt, summary, rows, audit, reused = _neural_inner(
                    unit, item, lock, source_barrier, pack, support, stage=stage, resume=resume)
                reused_neural += int(reused)
                c.require(task not in cohort_hashes or cohort_hashes[task] == audit["cohort_sha256"],
                          "MATCHED_INNER_SCORING_COHORT_CHANGED")
                cohort_hashes[task] = audit["cohort_sha256"]
                audits.append(audit)
                neural.append({"task": task, "arm": unit["arm"], "seed": unit["seed"], "summary": summary,
                    "data_valid": True, "numerical_valid": source_receipt["effective_successful_updates"] > 0})
                records.append({"task": task, "model": "NEURAL_" + unit["arm"], "seed": unit["seed"],
                    "summary": summary, "rows": rows})
            from .ridge_runs import evaluate_inner
            for variant in c.RIDGES:
                ridge_receipt = evaluate_inner(task, variant, prefix, target, lock, source_barrier=source_barrier)
                c.require(ridge_receipt["status"] == "COMPLETE" and ridge_receipt["lock_sha256"] == lock_sha and
                          ridge_receipt["task"] == task and ridge_receipt["variant"] == variant,
                          "RIDGE_INNER_IDENTITY_CHANGED")
                path = _path(c.PRIVATE, ridge_receipt["predictions_path"])
                c.require(c.sha(path) == ridge_receipt["predictions_sha256"], "RIDGE_SAVED_PREDICTIONS_CHANGED")
                summary, rows, audit = _archive(path, pack, support)
                metrics.assert_same(summary, ridge_receipt["summary"])
                c.require(cohort_hashes[task] == audit["cohort_sha256"], "RIDGE_NEURAL_INNER_COHORT_CHANGED")
                audits.append(audit)
                ridge_records.append({"task": task, "variant": variant, "summary": summary,
                                      "data_valid": True, "numerical_valid": True})
                records.append({"task": task, "model": "RIDGE_" + variant, "seed": "unseeded",
                                "summary": summary, "rows": rows})
        decision = decisions.decide_p1(neural, ridge_records, stage=stage)
        decision["expand"] = decision["extension_allowed"]  # data-barrier compatibility.
        execution = _execution_counts(barrier, source_receipts)
        audit = {"saved_prediction_recomputations": len(audits),
            "maximum_independent_native_main_absolute_difference": max(a["independent_native_main_metric_max_absolute_difference"] for a in audits),
            "neural_inner_predictions_reused_without_model_forward": reused_neural,
            "new_neural_inner_evaluations_completed": len(neural) - reused_neural,
            "cohort_sha256_by_task": cohort_hashes, "new_neural_fits": 0, "outer_evaluations": 0,
            "new_optimizer_updates": 0}
        decision.update(lock_sha256=lock_sha, source_barrier_sha256=c.sha(source_barrier),
            execution=execution, recomputation_audit=audit,
            label_name="legacy_processed_SOH_on_observed_supplied_cycle_support_not_certified_RPT",
            endpoint_limit="legacy_processed_sequence_end_not_uniformly_verified_80_percent_EOL")
        table = _domain_table(records)
        aggregate = _aggregate_table(table)
        tables = {"METRICS": table, "AGGREGATES": aggregate, "OFFSET_RISK": _offset_table(records),
                  "PAIRED_IMPROVEMENT": _paired_table(records, decision["ridge"]["strongest_variant"]),
                  "SOURCE_QUERY_SUPPORT": supports_public}
        public_paths = []
        for name, rows in tables.items():
            path = c.PUBLIC / (name + "_" + stage + ".csv")
            _csv(path, rows)
            public_paths.append(_relative(path))
        decision_path = c.PUBLIC / ("P1_DECISION_" + stage + ".json")
        c.public_guard(decision)
        c.write(decision_path, decision)
        public_paths.append(_relative(decision_path))
        public_paths += _write_reports(stage, decision, aggregate, execution, audit)
        done = {"status": "COMPLETE_INNER_EVALUATION_AND_SAVED_PREDICTION_RECOMPUTATION", "stage": stage,
            "lock_sha256": lock_sha, "source_barrier_sha256": c.sha(source_barrier),
            "decision_sha256": c.sha(decision_path), "execution": execution,
            "recomputation_audit": audit, "seconds": time.monotonic() - began,
            "public_files": [{"path": p, "sha256": c.sha(c.ROOT / p)} for p in public_paths]}
        c.write(done_path, done)
        return {"status": done["status"], "decision": decision, "public_paths": public_paths}
    except BaseException as error:
        c.write(phase / "FAILED.json", {"stage": stage, "lock_sha256": lock_sha,
            "error_type": type(error).__name__, "error": str(error), "seconds": time.monotonic() - began,
            "new_neural_fits": 0, "new_optimizer_updates": 0, "outer_evaluations": 0,
            "completed_neural_inner_units_this_invocation": len(neural)})
        raise
