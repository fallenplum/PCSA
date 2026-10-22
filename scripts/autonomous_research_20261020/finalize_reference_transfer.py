"""Score frozen source-held predictions once, after the published full barrier."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import reference_transfer_common as c
import reference_transfer_analysis as analysis
import run_reference_transfer as runner


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_saved_prediction(pack, values):
    fields = {"queries", "prediction", "ids", "domains", "anchor_encoded", "query_positions"}
    need(set(pack) == fields, "UNSCORED_PREDICTION_FIELDS_CHANGED_OR_LABELS_INCLUDED")
    n = len(values["ids"])
    for key, shape in (("queries", (n, 128)), ("prediction", (n, 5000)), ("anchor_encoded", (n,)), ("query_positions", (128,))):
        need(pack[key].shape == shape and pack[key].dtype == np.float32 and np.isfinite(pack[key]).all(), "INVALID_PREDICTION_SCHEMA_OR_FINITE")
    need(np.array_equal(pack["ids"], values["ids"]) and np.array_equal(pack["domains"], values["domains"]), "HELD_PREDICTION_ORDER_CHANGED")
    need(np.array_equal(pack["anchor_encoded"], values["z100"]), "HELD_ANCHOR_CHANGED")
    need(np.array_equal(pack["query_positions"], c.old.query_positions().numpy()), "QUERY_GRID_CHANGED")
    need(np.array_equal(pack["prediction"], c.old.dense_from_queries(pack["queries"], values["soh_encoded"])), "DENSE_QUERY_HISTORY_RELATION_CHANGED")


def independently_check_rows(prediction, values, rows):
    """math.fsum formulas on saved arrays, not the training scorer/replay."""
    target = values["target"].astype(np.float64)
    real = target * .2 + .8
    valid = values["mask"].copy() & (real > .01)
    valid[:, :100] = False
    error = (prediction.astype(np.float64)-target) * .2
    grid = dict(c.old.WINDOWS)
    grid.update({f"tau{tau}": (99+tau, 100+tau) for tau in c.old.TAUS})
    records = {(row["battery_id"], row["horizon"]): row for row in rows}
    need(len(records) == len(rows) == len(target)*len(grid), "METRIC_ROW_IDENTITY_OR_COUNT_CHANGED")
    checks, maximum = 0, 0.
    avg = lambda numbers: math.fsum(float(x) for x in numbers)/len(numbers)
    for i, uid in enumerate(values["ids"].tolist()):
        full = error[i, valid[i]]
        bias = avg(full) if len(full) else None
        for name, (start, stop) in grid.items():
            row = records[uid, name]
            support = valid[i, start:stop]
            need(row["domain"] == str(values["domains"][i]) and row["support"] == int(support.sum()), "INDEPENDENT_SUPPORT_OR_DOMAIN_MISMATCH")
            if not support.any():
                continue
            e = error[i, start:stop][support]
            residual = e-bias
            y = real[i, start:stop][support]
            p = prediction[i, start:stop][support].astype(np.float64)*.2+.8
            expected = {"mae": avg(abs(e)), "mape": avg(abs(e)/abs(y))*100,
                        "rmse": math.sqrt(avg(e*e)), "mse": avg(e*e), "bias": avg(e),
                        "level_mse": bias*bias, "residual_mse": avg(residual*residual),
                        "cross_term": 2*bias*avg(residual), "negative_prediction_fraction": avg(p < 0)}
            for key, value in expected.items():
                difference = abs(float(row[key])-value)
                maximum = max(maximum, difference)
                need(math.isclose(float(row[key]), value, rel_tol=1e-12, abs_tol=1e-12), "INDEPENDENT_SAVED_METRIC_RECOMPUTATION_MISMATCH")
                checks += 1
    return {"checks": checks, "max_absolute_difference": maximum}


def verify_barrier(lock, lock_sha):
    path = c.PUBLIC / "SOURCE_COMPLETION.json"
    barrier = c.read(path)
    need(barrier.get("status") == "COMPLETE_288_UNITS_416_FITS_UNSCORED" and barrier.get("lock_sha256") == lock_sha,
         "COMPLETE_UNSCORED_BARRIER_REQUIRED")
    need(c.read(c.PRIVATE / "SOURCE_COMPLETION_PUBLICATION.json").get("sha256") == c.sha(path), "BARRIER_PUBLICATION_NOT_ATTESTED")
    need(barrier.get("completed_units") == 288 and barrier.get("completed_formal_fits") == 416 and
         barrier.get("held_scores_computed") == 0 and len(barrier["units"]) == 288, "BARRIER_ACCOUNTING_CHANGED")
    need([row["unit"] for row in barrier["units"]] == c.units(), "BARRIER_UNIT_SEQUENCE_CHANGED")
    receipts = []
    for unit, row in zip(c.units(), barrier["units"]):
        receipt = runner.checked_receipt(unit, lock_sha)
        need(row["source_receipt_sha256"] == c.sha(c.receipt_path(unit)) and row["held_prediction_sha256"] ==
             receipt["private_artifact_sha256"]["held_predictions.npz"], "BARRIER_PREDICTION_OR_RECEIPT_CHANGED")
        receipts.append(receipt)
    need(sum(row["attempt"]["formal_fit_attempts"] for row in receipts) == 416 and
         sum(row["attempt"]["completed_formal_fits"] for row in receipts) == 416, "ACTUAL_FORMAL_ACCOUNTING_CHANGED")
    by_identity = {(u["fold_id"], u.get("seed"), u["group"]): row for u, row in zip(c.units(), receipts) if u["kind"] == "MLP"}
    common_epochs = 0
    for fid in [f"F{i:03d}" for i in range(1, 33)]:
        for seed in c.SEEDS:
            group = [by_identity[fid, seed, g] for g in c.GROUPS]
            need(len({row["initial_state_sha256"] for row in group if row["unit"]["group"] != "H_STRONG"}) == 1,
                 "MATCHED_GRAPH_INITIAL_STATE_CHANGED")
            need(len({row["common_head_initial_sha256"] for row in group}) == 1, "COMMON_HEAD_INITIAL_STATE_CHANGED")
            histories = [c.read(c.private_run(row["unit"])/"history.json")["epochs"] for row in group]
            for epoch in range(min(map(len, histories))):
                need(len({h[epoch]["shuffle_order_sha256"] for h in histories}) == 1 and
                     len({h[epoch]["train_query_labels"] for h in histories}) == 1, "COMMON_TRAIN_ORDER_OR_QUERY_SUPPORT_CHANGED")
                common_epochs += 1
    accounting = {"formal_model_fits": 416, "neural_fits": 256, "ridge_fits": 160,
                  "formal_epochs": sum(row["attempt"]["completed_epochs"] for row in receipts),
                  "optimizer_updates": sum(row["attempt"]["optimizer_updates"] for row in receipts),
                  "debug_optimizer_updates": sum(row["attempt"]["debug_optimizer_updates"] for row in receipts),
                  "synthetic_optimizer_updates": sum(row["attempt"]["synthetic_optimizer_updates"] for row in receipts),
                  "failed_units": 0, "unstarted_units": 0, "fit_retries": 0,
                  "matched_graph_initialization_triplets": 64, "common_head_groups": 64,
                  "common_shuffle_query_epochs": common_epochs,
                  "private_artifact_hashes_verified": sum(len(row["private_artifact_sha256"]) for row in receipts)}
    need(accounting["debug_optimizer_updates"] == accounting["synthetic_optimizer_updates"] == 0, "UNREGISTERED_DEBUG_OPTIMIZER_UPDATES")
    return barrier, accounting


def write_tables(result):
    fields = ["scope", "key", "group", "horizon", "mae", "rmse", "mape", "bias", "level_mse", "residual_mse", "cross_term",
              "supported_battery_occurrences", "points_without_seed_duplication"]
    rows = []
    for group, windows in result["overall"].items():
        rows.extend({"scope": "overall", "key": "ALL", "group": group, "horizon": h, **{k: item[k] for k in fields[4:]}} for h, item in windows.items())
    for scope, mapping in (("task", result["by_task"]), ("domain", result["by_domain"])):
        for key, groups in mapping.items():
            for group, windows in groups.items():
                rows.extend({"scope": scope, "key": key, "group": group, "horizon": h, **{k: item[k] for k in fields[4:]}} for h, item in windows.items())
    with (c.PUBLIC / "SUMMARY.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n"); writer.writeheader(); writer.writerows(rows)


def render_report(result, accounting, audit):
    gate = result["gate"]
    text = ["# 静态早期参考：source整域留出预测资格结果", "",
            f"**{gate['decision']}**。完成256神经＋160Ridge＝416正式拟合，288执行单元；失败/未启动/fit重试0。",
            f"正式{accounting['formal_epochs']}epoch、{accounting['optimizer_updates']}optimizer更新；调试/合成optimizer均0。", "",
            "本轮只评分已封存的source内部留出预测，不运行inner/outer；数据来源域粗、四任务交叠且历史暴露不消除。C为提供运行容量代理，非统一RPT SOH或不可逆健康真值。", "",
            "|组|全程MAE|RMSE|MAPE(%)|near MAE|", "|---|---:|---:|---:|---:|"]
    for group in analysis.GROUPS:
        full, near = result["overall"][group]["full"], result["overall"][group]["near_100_150"]
        fmt = lambda value: "NA" if value is None else f"{value:.9f}"
        text.append(f"|{group}|{fmt(full['mae'])}|{fmt(full['rmse'])}|{fmt(full['mape'])}|{fmt(near['mae'])}|")
    text += ["", "|固定比较|全程MAE相对收益|先平均seed风险的电池改善比例|", "|---|---:|---:|"]
    for name, comparison in result["comparisons"].items():
        item = comparison["overall"]["full"]
        text.append(f"|{name}|{item['relative_mae_gain']}|{item['paired_seed_mean']['fraction_task_fold_equal']}|")
    text += ["", f"主比较有利任务{gate['favorable_tasks']}/4、有利独特域{gate['favorable_distinct_domains']}/10；这些是点估计方向，不是独立泛化证明。", "",
             "未通过门槛：" + ("、".join(k for k, v in gate["checks"].items() if not v) or "无"), "",
             "域、任务、种子、窗口、tau和支持完整保留在RESULTS/SUMMARY。主比较HMR对HM检验条件预测资格；强H/Ridge及near约束检验整体方案是否值得推进。后一类失败不等于R没有增量，前者通过也不能覆盖整体风险。", "",
             "H/HM/HMR的400图/初值完全相同，但禁用输入槽造成有效活跃权重和优化条件不同。H_STRONG保留约93k实际计算的强H，Ridge在每fold非held selection内选原5值网格；这些控制仍不构成纯信息量或物理因果证明。", "",
             f"独立保存数组math.fsum复算{audit['independent_metric_checks']}项PASS，最大绝对差{audit['maximum_independent_absolute_difference']:.4g}；{audit['scored_prediction_records']}个模型记录均与同fold同一held目标/mask按ID配对。", "",
             "复算无新模型forward、权重反序列化、拟合、optimizer或原标签生成；标签来自已登记source_target的白名单解码。恢复回执沿用训练时同一推理实现，不冒称另一物理标签管线。", "",
             "优势是实际折内统计、强直接函数参考、统一预测屏障和逐电池/近端风险检查。风险是C标签语义、既往暴露、粗域和2/5块小域、重复任务及活跃参数/优化差异；未分开协议代理与个体退化状态。执行和复算置信度高；机制、独立outer泛化与CCF B/A创新尚未证明。", "",
             "本轮完成后停止，不增加seed、loss、骨干、D修复、联合微调或outer。若失败，保留当前静态表示的迁移边界，不反推全部RAW无信息；若通过，仅把问题列入针对性结构设计候选，不宣布新颖性。", ""]
    return "\n".join(text)


def finalize():
    lock, lock_sha = c.verify_lock()
    need(not (c.PRIVATE / "FINALIZATION_CLAIM.json").exists() and not (c.PUBLIC / "RESULTS.json").exists(), "DO_NOT_RETRY_OR_OVERWRITE_FINALIZATION")
    barrier, accounting = verify_barrier(lock, lock_sha)
    manifest = c.read(c.input_paths()["read_manifest"])
    with (c.PRIVATE / "FINALIZATION_CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"lock_sha256": lock_sha, "barrier_sha256": c.sha(c.PUBLIC / "SOURCE_COMPLETION.json")}, stream)
    counts = {"target_file_open_attempts": 0, "source_target_arrays_decoded": {"target": 0, "mask": 0},
              "scored_prediction_records": 0, "independent_metric_checks": 0,
              "maximum_independent_absolute_difference": 0., "model_fits": 0, "model_forwards": 0,
              "optimizer_updates": 0, "input_statistic_fits": 0, "inner_outer_evaluations": 0}
    records = []
    def ledger(status):
        c.jwrite(c.PRIVATE / "FINALIZATION_LEDGER.json", {"status": status, "lock_sha256": lock_sha, "consumption": counts})
    try:
        ledger("RUNNING")
        for fold in manifest["folds"]:
            labels = c.load_held_labels_after_barrier(lock, fold["fold_id"], counts)
            directory = c.PRIVATE / "scored" / fold["fold_id"]
            c.old.save_npz(directory / "held_labels.npz", **labels)
            for unit in [u for u in c.units() if u["fold_id"] == fold["fold_id"]]:
                inputs = c.load_held_inputs(lock, unit)
                need(np.array_equal(inputs["ids"], labels["ids"]) and np.array_equal(inputs["domains"], labels["domains"]), "HELD_LABEL_INPUT_ORDER_MISMATCH")
                with np.load(c.private_run(unit) / "held_predictions.npz", allow_pickle=False) as archive:
                    saved = {key: archive[key].copy() for key in archive.files}
                verify_saved_prediction(saved, inputs)
                # Exactly the same labels and pointwise mask object for all nine predictions.
                summary, cells, valid = c.old.score_predictions(saved["prediction"], labels)
                audit = independently_check_rows(saved["prediction"], labels, cells)
                counts["scored_prediction_records"] += 1
                counts["independent_metric_checks"] += audit["checks"]
                counts["maximum_independent_absolute_difference"] = max(counts["maximum_independent_absolute_difference"], audit["max_absolute_difference"])
                record = {"fold_id": fold["fold_id"], "task": fold["task"], "held_domain": fold["held_domain"],
                          "group": "RIDGE" if unit["kind"] == "RIDGE_GRID" else unit["group"], "seed": unit.get("seed"),
                          "cells": cells, "summary": summary}
                c.jwrite(directory / (unit["unit_id"] + "_metrics.json"), record)
                records.append(record); ledger("RUNNING")
        result = analysis.analyze(records, manifest["folds"])
        c.jwrite(c.PRIVATE / "HELD_CELL_RECORDS.json", records)
        result.update(accounting=accounting, input_qualification_sha256=lock["input_qualification_sha256"],
                      lock_sha256=lock_sha, source_completion_sha256=c.sha(c.PUBLIC / "SOURCE_COMPLETION.json"),
                      pointwise_support_scope="one frozen held target/mask per fold reused identically for all nine predictions; exact IDs checked",
                      historical_development_exposure_retained=True, inner_evaluations=0, outer_evaluations=0)
        c.jwrite(c.PUBLIC / "RESULTS.json", result)
        c.jwrite(c.PUBLIC / "GATE_DECISION.json", result["gate"])
        c.jwrite(c.PUBLIC / "INDEPENDENT_RECOMPUTATION.json", {"status": "PASS", **counts,
                 "scope": "math.fsum saved-array metrics; original source-target labels reused, no independent label regeneration or new model replay"})
        write_tables(result)
        (c.REPORT / "RESULTS_REPORT.md").write_bytes(render_report(result, accounting, counts).encode())
        output = {name: c.sha(c.PUBLIC / name) for name in ("RESULTS.json", "GATE_DECISION.json", "INDEPENDENT_RECOMPUTATION.json", "SUMMARY.csv")}
        output["report/RESULTS_REPORT.md"] = c.sha(c.REPORT / "RESULTS_REPORT.md")
        c.jwrite(c.PUBLIC / "FINALIZATION_DONE.json", {"status": "COMPLETE", "lock_sha256": lock_sha,
                 "decision": result["gate"]["decision"], "output_sha256": output, "accounting": accounting, "scoring_consumption": counts})
        ledger("COMPLETE")
        return result
    except BaseException as error:
        ledger("FAILED")
        c.jwrite(c.PRIVATE / "FINALIZATION_FAILURE.json", {"error_class": type(error).__name__, "message": str(error), "consumption": counts})
        c.jwrite(c.PUBLIC / "FINALIZATION_FAILURE.json", {"status": "STOP_SCORING", "lock_sha256": lock_sha,
                 "error_class": type(error).__name__, "private_failure_sha256": c.sha(c.PRIVATE / "FINALIZATION_FAILURE.json"), "consumption": counts})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("finalize",))
    parser.parse_args()
    result = finalize()
    print(json.dumps({"decision": result["gate"]["decision"], "formal_fits": 416}))
