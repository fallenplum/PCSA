"""Post-lock descriptive evaluation of all fixed LOCAL ensemble members.

No fitting or member selection is performed. The ensemble-selected round and
its nine source-count weights remain fixed. Target input access requires the
complete 15-model main evaluation and both global source seals.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

LOCK_SHA = "778302008d9de15648f1be27e44eec009a74440f57c6f658ca88f4ebcebad201"
NAME = "local_members_fixed_ensemble_round_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def analysis_spec():
    return dict(schema_version=1, analysis=NAME, registered_after_main_scientific_lock=True,
        scientific_lock_sha256=LOCK_SHA, analysis_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="descriptive_single_source_members_at_fixed_ensemble_selected_round",
        folds=["UL_PUR", "RWTH", "ISU_ILCC"], seed=2024, local_members_per_fold=9, evaluated_members=27,
        roles=["source_validation_all", "source_client_validation", "target"],
        original_ensemble_weights_and_round_preserved=True, new_training=0, optimizer_updates=0,
        new_checkpoint_or_member_selection=False, target_used_for_selection=False,
        model_ranking_by_target_for_deployment=False,
        missing_client_validation="retain_zero_support_and_null_metrics",
        aggregation="same_locked_native_FP32_and_six_windows; no_pooling_over_overlapping_source_contexts",
        uncertainty="descriptive_3fold_single_seed_with_historical_target_exposure")


def verify_completed_main(c, evaluation):
    receipts, identities = evaluation.verify_source_readiness()
    require(identities["lock_sha256"] == LOCK_SHA, "REGISTERED_FDG_SCIENTIFIC_LOCK_REQUIRED")
    final_path = c.PUBLIC / "FINAL_RESULTS.json"
    require(final_path.exists(), "ALL15_MAIN_TARGET_EVALUATIONS_MUST_COMPLETE_FIRST")
    final = c.read(final_path)
    require(final["status"] == "COMPLETE_F0_3FOLD_SEED2024" and final["formal_source_fits"] == 15
            and final["target_units"] == 15 and final["folds"] == list(c.FOLDS) and final["seeds"] == [c.SEED]
            and final["target_used_for_selection"] is False
            and all(final[key] == value for key, value in identities.items()),
            "MAIN_TARGET_EVALUATION_IDENTITY_OR_COMPLETENESS_CHANGED")
    replay = c.read(c.PUBLIC / "SOURCE_SCORE_REPLAY.json")
    require(replay["status"] == "ALL15_SELECTED_SOURCE_SCORES_AND_FORWARDS_REPLAYED"
            and replay["target_data_reads"] == 0 and len(replay["units"]) == 15
            and all(replay[key] == value for key, value in identities.items()), "ALL15_SOURCE_REPLAYS_REQUIRED")
    source_units = {unit["unit"]: unit for unit in replay["units"]}
    require(set(source_units) == {row["unit"] for row in receipts}, "MAIN_SOURCE_REPLAY_REGISTRY_CHANGED")
    target_paths = list((c.PUBLIC / "evaluations").glob("*.json"))
    require(len(target_paths) == 15 and {path.stem for path in target_paths} == set(source_units),
            "ALL15_MAIN_TARGET_RECEIPTS_REQUIRED")
    target_records = {}
    for receipt in receipts:
        unit = receipt["unit"]
        path = c.PUBLIC / "evaluations" / (unit + ".json")
        record = c.read(path)
        require(record["status"] == "TARGET_EVALUATED_AFTER_ALL_SOURCE_SEALS"
                and record["unit"] == unit and record["fold"] == receipt["fold"]
                and record["arm"] == receipt["arm"] and record["seed"] == c.SEED
                and record["selected_sha256"] == receipt["selected_sha256"]
                and all(record[key] == value for key, value in identities.items()), "MAIN_TARGET_RECEIPT_CHANGED")
        directory = c.PRIVATE / "evaluation" / unit
        require(c.sha(directory / "target_predictions.npz") == record["prediction_archive_sha256"]
                and c.sha(directory / "target_scores.json") == record["private_scores_sha256"],
                "MAIN_TARGET_PRIVATE_ARTIFACT_CHANGED")
        source = source_units[unit]
        require(source["exact_selected_forward_replay"] is True
                and c.sha(directory / "source_predictions.npz") == source["prediction_archive_sha256"]
                and c.sha(directory / "source_scores.json") == source["private_scores_sha256"],
                "MAIN_SOURCE_PRIVATE_ARTIFACT_CHANGED")
        target_records[unit] = record
    require(len(receipts) == 15 and sum(row["arm"] == "LOCAL" for row in receipts) == 3,
            "THREE_FIXED_LOCAL_ENSEMBLES_REQUIRED")
    return receipts, identities, target_records


def load_ensemble(c, unit, role, pack):
    path = c.PRIVATE / "evaluation" / unit / (role + "_predictions.npz")
    with np.load(path, allow_pickle=False) as archive:
        for old, new in (("ids", "ids"), ("domains", "domains"), ("target_encoded", "target_encoded"),
                         ("original_score_mask", "score_mask")):
            require(np.array_equal(archive[old], pack[new], equal_nan=archive[old].dtype.kind in "fc"),
                    "MAIN_ENSEMBLE_COHORT_OR_SUPPORT_CHANGED_" + old)
        return archive["queries"], archive["predicted_anchor_encoded"].reshape(-1)


def subset(pack, indices):
    n = len(pack["ids"])
    return {name: value[indices] if isinstance(value, np.ndarray) and value.ndim and len(value) == n else value
            for name, value in pack.items()}


def empty_scores(evaluation):
    return {window: dict(cells=0, points=0, source_count=0, sources={}, point_MAPE=None,
                         **{metric: None for metric in evaluation.RISKS}) for window in evaluation.WINDOWS}


def scored(evaluation, queries, pack):
    if len(pack["ids"]) == 0:
        return empty_scores(evaluation), [], 0.
    return evaluation.checked_scores(queries, pack)


def _public_rows(scores, ensemble_scores, *, fold, client, train_n, alpha, role, selected_round):
    domain = "ALL_SOURCE_DOMAIN_MACRO" if role == "source_validation_all" else client if role == "source_client_validation" else fold
    rows = []
    for window, values in scores.items():
        control = ensemble_scores[window]
        require(values["cells"] == control["cells"] and values["points"] == control["points"],
                "MEMBER_ENSEMBLE_SCORING_SUPPORT_DIFFER")
        row = dict(fold=fold, domain=domain, client=client, train_n=train_n, ensemble_weight=alpha,
                   role=role, window=window, seed=2024, selected_ensemble_round=selected_round,
                   cells=values["cells"], points=values["points"], supported_domains=values["source_count"])
        for metric in ("MAE", "RMSE", "MAPE"):
            row[metric] = values[metric]
            row["ensemble_" + metric] = control[metric]
            row["ensemble_minus_member_" + metric] = control[metric] - values[metric] if values[metric] is not None else None
        rows.append(row)
    return rows


def write_report(c, summary):
    rows = summary["rows"]
    lines = ["# 固定LOCAL ensemble轮次的逐来源单体诊断", "", "## 范围与支持", "",
        "本分析在15个主评价单元全部完成后执行，使用既有LOCAL ensemble选中轮次的9个来源模型。每个单体都在全source-validation、自身来源validation和目标域上评价。所有单体完整列出，新增训练和选模均为0。", "",
        "自身来源validation缺失时保留零支持及缺失指标。全source-validation风险为支持来源的等域风险；不同LODO中的重复source电池按上下文报告。", "",
        "## 单体目标域风险及训练规模", "",
        "| 目标域 | 训练来源 | train n | ensemble权重 | 单体MAPE % | ensemble MAPE % | 单体MAE | 单体RMSE | 评分电池 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["role"] == "target" and row["window"] == "full":
            lines.append(f"| {row['fold']} | {row['client']} | {row['train_n']} | {row['ensemble_weight']:.6f} | {row['MAPE']:.6f} | {row['ensemble_MAPE']:.6f} | {row['MAE']:.8f} | {row['RMSE']:.8f} | {row['cells']} |")
    lines.extend(["", "## 两块训练电池来源的支持与代价", "",
        "| 目标域 | 训练来源 | 评价队列 | 支持电池 | 单体MAPE % | ensemble MAPE % |", "|---|---|---|---:|---:|---:|"])
    small = [row for row in rows if row["train_n"] == 2 and row["window"] == "full"]
    for row in small:
        member = "缺失" if row["MAPE"] is None else f"{row['MAPE']:.6f}"
        ensemble = "缺失" if row["ensemble_MAPE"] is None else f"{row['ensemble_MAPE']:.6f}"
        lines.append(f"| {row['fold']} | {row['client']} | {row['role']} | {row['cells']} | {member} | {ensemble} |")
    if not small:
        lines.append("本轮已核对的LOCAL训练来源中，没有train n恰为2的上下文。")
    lines.extend(["", "## 解释边界", "",
        "优势在于同一已选轮次、冻结权重和相同评分支持，使单体与ensemble的差异可以直接追溯。全部9个单体加权重组后恢复原ensemble预测。", "",
        "风险在于train n与来源分布、标签支持、退化范围和工况共同变化，因此单体风险与样本量的对应属于描述性证据。仅有两块训练电池的来源也需要结合其validation支持解释。本分析保留源域选定的ensemble轮次，单体本身没有独立选模。", "",
        "结果限于三个已暴露目标域、单种子和本轮固定模型。单体目标表现不能用于选择部署成员，也不能证明样本不足是来源风险的唯一原因。工程一致性验收的置信度为高，样本量机制解释的置信度为低。", ""])
    (c.REPORT / "LOCAL_MEMBER_DIAGNOSTIC_ZH.md").write_text("\n".join(lines), encoding="utf-8")


def analyze(c, evaluation, train, device="cuda"):
    c.math_flags()
    spec = analysis_spec()
    evaluation._public_write(c.PUBLIC / "LOCAL_ONLY_POST_LOCK_ANALYSIS_SPEC.json", spec)
    receipts, identities, target_receipts = verify_completed_main(c, evaluation)
    local_receipts = sorted((row for row in receipts if row["arm"] == "LOCAL"), key=lambda row: c.FOLDS.index(row["fold"]))
    model, _ = c.build(device)
    rows, artifacts, supports = [], {}, []
    for receipt in local_receipts:
        fold, unit = receipt["fold"], receipt["unit"]
        selected, weights = evaluation._selected(receipt)
        counts = receipt["client_training_batteries"]
        require(set(counts) == set(weights) and len(counts) == 9
                and all(type(value) is int and value > 0 for value in counts.values()), "FIXED_NINE_LOCAL_TRAIN_COUNTS_REQUIRED")
        total = sum(counts.values())
        require(all(abs(weights[name] - counts[name] / total) <= 1e-12 for name in counts), "LOCAL_SAMPLE_COUNT_WEIGHTS_CHANGED")
        for client in weights:
            require(client not in (".", "..") and "/" not in client and "\\" not in client and ":" not in client,
                    "SAFE_TRAIN_SOURCE_ORIGIN_REQUIRED")
        val, target = c.load_role(fold, "val"), c.load_role(fold, "test")
        require(val["archive_sha256"] == receipt["val_archive_sha256"]
                and target["archive_sha256"] == target_receipts[unit]["target_archive_sha256"], "SOURCE_OR_TARGET_INPUT_ARCHIVE_CHANGED")
        ensemble = {"source": load_ensemble(c, unit, "source", val), "target": load_ensemble(c, unit, "target", target)}
        ensemble_full = {role: scored(evaluation, ensemble[role][0], pack)[0] for role, pack in (("source", val), ("target", target))}
        reconstructed = {role: [np.zeros_like(value) for value in values] for role, values in ensemble.items()}
        supports.append(dict(fold=fold, source_validation_cells=len(val["ids"]), target_cells=len(target["ids"]),
                             source_training_cells=total, clients=9))
        for client, alpha in weights.items():
            model.load_state_dict(selected["local_models"][client], strict=True)
            source_query, source_anchor = train.query_predictions(model, val, device)
            target_query, target_anchor = train.query_predictions(model, target, device)
            source_anchor, target_anchor = source_anchor.reshape(-1), target_anchor.reshape(-1)
            for role, values in (("source", (source_query, source_anchor)), ("target", (target_query, target_anchor))):
                for index, value in enumerate(values):
                    reconstructed[role][index] += alpha * value
            own_indices = np.flatnonzero(np.asarray(val["domains"]).astype(str) == client)
            own = subset(val, own_indices)
            contexts = (("source_validation_all", val, source_query, source_anchor, ensemble_full["source"]),
                        ("source_client_validation", own, source_query[own_indices], source_anchor[own_indices],
                         scored(evaluation, ensemble["source"][0][own_indices], own)[0]),
                        ("target", target, target_query, target_anchor, ensemble_full["target"]))
            directory = c.PRIVATE / "post_lock_analysis" / NAME / fold / client
            for role, pack, query, anchor, control_scores in contexts:
                scores, cells, difference = scored(evaluation, query, pack)
                archive = evaluation._archive(directory, role, query, anchor, pack)
                detail_path = directory / (role + "_scores.json")
                c.write(detail_path, dict(metrics=scores, cells=cells, array_replay_max_abs_difference=difference,
                                         selected_ensemble_round=receipt["best_round"], train_n=counts[client]))
                key = fold + "/" + client + "/" + role
                artifacts[key] = dict(prediction_archive_sha256=c.sha(archive), score_json_sha256=c.sha(detail_path))
                rows.extend(_public_rows(scores, control_scores, fold=fold, client=client, train_n=counts[client],
                                         alpha=alpha, role=role, selected_round=receipt["best_round"]))
        for role in ensemble:
            require(all(np.array_equal(given, rebuilt) for given, rebuilt in zip(ensemble[role], reconstructed[role])),
                    "FIXED_MEMBERS_DO_NOT_EXACTLY_RECONSTRUCT_MAIN_ENSEMBLE_" + role)
    summary = dict(status="COMPLETE_ALL27_FIXED_LOCAL_MEMBER_DIAGNOSTICS", **identities,
        analysis_code_sha256=spec["analysis_code_sha256"], analysis_spec_sha256=c.sha(c.PUBLIC / "LOCAL_ONLY_POST_LOCK_ANALYSIS_SPEC.json"),
        main_final_results_sha256=c.sha(c.PUBLIC / "FINAL_RESULTS.json"), evaluated_members=27,
        role_contexts=81, rows=rows, supports=supports, private_artifact_hashes=artifacts,
        main_ensemble_reconstruction_exact=True, new_training=0, optimizer_updates=0,
        new_checkpoint_or_member_selection=False, target_used_for_selection=False,
        single_source_risks_are_descriptive=True, source_contexts_are_not_independent_batteries=True)
    evaluation._public_write(c.PUBLIC / "LOCAL_MEMBER_DIAGNOSTICS.json", summary)
    evaluation._csv(c.PUBLIC / "LOCAL_MEMBER_METRICS.csv", rows)
    write_report(c, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    package = "scripts.srsr_fdg_f0_v1"
    c = importlib.import_module(package + ".common")
    evaluation = importlib.import_module(package + ".evaluate")
    train = importlib.import_module(package + ".train")
    require(c.ROOT.resolve() == root, "REQUESTED_SERVER_PROJECT_ROOT_CHANGED")
    analyze(c, evaluation, train, args.device)


if __name__ == "__main__":
    main()
