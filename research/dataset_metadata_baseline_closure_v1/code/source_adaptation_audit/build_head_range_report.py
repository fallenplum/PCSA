"""Build aggregate reports solely from the completed source-only receipt."""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SUPPORTS = {
    "query_supervision_K100": "query",
    "anchor_supervision_K100": "anchor",
    "dense_source_selection_score_K100": "dense_score",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    receipt_path = HERE / "SOURCE_HEAD_RANGE_AUDIT.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    require(receipt["status"] == "COMPLETE_SOURCE_ONLY_HEAD_RANGE_AUDIT"
            and len(receipt["contexts"]) == len(receipt["source_role_load_calls"]) == 20
            and receipt["target_role_calls"] == receipt["model_forward_calls"]
            == receipt["backward_calls"] == receipt["optimizer_updates"] == 0
            and receipt["target_labels_read"] is False and receipt["target_inputs_read"] is False,
            "COMPLETED_ZERO_UPDATE_SOURCE_ONLY_RECEIPT_REQUIRED")
    contexts, domain_rows = [], []
    pool = defaultdict(list)
    for context in receipt["contexts"]:
        require(context["role"] in ("train", "val"), "SOURCE_ROLE_REQUIRED")
        for key, support in SUPPORTS.items():
            row = context["summaries"][key]
            record = dict(fold=context["source_fold"], role=context["role"], support=support,
                cells=row["cells"], cells_with_legal_support=row["cells_with_legal_support"],
                legal_points=row["legal_points"], above_one=row["above_one"], below_zero=row["below_zero"],
                above_one_fraction=row["above_one_fraction"], below_zero_fraction=row["below_zero_fraction"],
                native_minimum=row["native_minimum"], native_maximum=row["native_maximum"],
                point_MAE_lower_bound=row["range_MAE_lower_bound_point_weighted"],
                point_MAPE_lower_bound_percent=row["range_MAPE_lower_bound_point_weighted_percent"],
                cell_equal_MAE_lower_bound=row["cell_equal_MAE_lower_bound"]["mean"],
                cell_equal_MAPE_lower_bound_percent=row["cell_equal_MAPE_lower_bound_percent"]["mean"],
                source_domain_equal_cell_MAE_lower_bound=row["source_domain_equal_cell_MAE_lower_bound"],
                source_domain_equal_cell_MAPE_lower_bound_percent=row["source_domain_equal_cell_MAPE_lower_bound_percent"],
                cells_with_range_conflict=row["cells_with_range_conflict"],
                source_role_archive_sha256=context["role_archive_sha256"])
            contexts.append(record)
            pool[(context["role"], support)].append(record)
            for domain, values in row["domains"].items():
                domain_rows.append(dict(fold=context["source_fold"], role=context["role"], support=support,
                                        source_domain=domain, **values))
    for filename, rows in (("SOURCE_HEAD_RANGE_BY_CONTEXT.csv", contexts),
                           ("SOURCE_HEAD_RANGE_BY_SOURCE_DOMAIN.csv", domain_rows)):
        with (HERE / filename).open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    pooled = []
    for (role, support), rows in pool.items():
        points = sum(row["legal_points"] for row in rows)
        cells = sum(row["cells_with_legal_support"] for row in rows)
        require(points > 0 and cells > 0, "NONEMPTY_REGISTERED_SOURCE_SUPPORT_REQUIRED")
        pooled.append(dict(role=role, support=support, context_count=len(rows), point_occurrences=points,
            cell_occurrences=cells, above_one_occurrences=sum(row["above_one"] for row in rows),
            below_zero_occurrences=sum(row["below_zero"] for row in rows),
            above_one_fraction=sum(row["above_one"] for row in rows) / points,
            point_MAE_lower_bound=sum(row["point_MAE_lower_bound"] * row["legal_points"] for row in rows) / points,
            point_MAPE_lower_bound_percent=sum(row["point_MAPE_lower_bound_percent"] * row["legal_points"] for row in rows) / points,
            cell_equal_MAE_lower_bound=sum(row["cell_equal_MAE_lower_bound"] * row["cells_with_legal_support"] for row in rows) / cells,
            cell_equal_MAPE_lower_bound_percent=sum(row["cell_equal_MAPE_lower_bound_percent"] * row["cells_with_legal_support"] for row in rows) / cells))
    with (HERE / "SOURCE_HEAD_RANGE_CONTEXT_POOL.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(pooled[0]))
        writer.writeheader()
        writer.writerows(pooled)

    # Compare repeated source-domain records before giving a domain summary.
    by_domain = defaultdict(list)
    for row in domain_rows:
        if row["role"] == "val" and row["support"] == "dense_score":
            by_domain[row["source_domain"]].append(row)
    invariant = True
    for rows in by_domain.values():
        for row in rows[1:]:
            for key in ("cells", "points", "above_one", "below_zero", "point_MAE_lower_bound",
                        "point_MAPE_lower_bound_percent", "cell_equal_MAE_lower_bound", "cell_equal_MAPE_lower_bound_percent"):
                invariant = invariant and row[key] == rows[0][key]
    require(invariant, "REPEATED_SOURCE_DOMAIN_SUMMARIES_DIFFER")
    selected_sha = sha(receipt_path)
    lines = ["# source标签与预测头范围兼容性结果", "",
        "**SambaMixer的[0,1]输出闭包与这套source合法SOH标签存在真实冲突。全部20个source上下文的query、anchor及dense评分支持均包含高于1的标签，低于0的数量为0。**", "",
        "## 原始证据", "", "已完成十折train与val共20个固定上下文。调用target、模型forward、反向与optimizer的次数均为0。按原FP32执行0.8加0.2乘encoded后用FP64累加，沿用原source合法mask。", "",
        "SOURCE_HEAD_RANGE_AUDIT.json的SHA为`" + selected_sha + "`。范围下界依据末端Sigmoid的闭包[0,1]计算，保留每个监督点最优取值的乐观假设。", "",
        "## 十折上下文汇总", "",
        "下表把各fold的source上下文累加。点数与电池数均为出现次数，重叠source数据继续按其上下文记录。", "",
        "| 角色 | 支持 | 合法点出现次数 | 高于1的比例 | MAE下界 | point-MAPE下界 | cell-MAPE下界 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for row in pooled:
        lines.append(f"| {row['role']} | {row['support']} | {row['point_occurrences']:,} | {100 * row['above_one_fraction']:.4f}% | {row['point_MAE_lower_bound']:.8f} | {row['point_MAPE_lower_bound_percent']:.6f}% | {row['cell_equal_MAPE_lower_bound_percent']:.6f}% |")
    val_dense = pool[("val", "dense_score")]
    lines += ["", "source验证dense评分的逐fold point-MAPE下界为"
        + f"{min(row['point_MAPE_lower_bound_percent'] for row in val_dense):.6f}%–{max(row['point_MAPE_lower_bound_percent'] for row in val_dense):.6f}%，"
        + "native MAE下界为"
        + f"{min(row['point_MAE_lower_bound'] for row in val_dense):.8f}–{max(row['point_MAE_lower_bound'] for row in val_dense):.8f}。"
        + "各折名称表示其LODO任务身份，统计对象为该折source池。", "",
        "## source验证中的来源差异", "",
        "重复出现的同来源统计逐项相等。下表每来源只列一次，覆盖该来源仍处于source池的折。", "",
        "| source来源 | 电池数 | 合法dense点 | 高于1的点 | point-MAE下界 | point-MAPE下界 | cell-MAPE下界 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for domain, rows in sorted(by_domain.items()):
        row = rows[0]
        lines.append(f"| {domain} | {row['cells']} | {row['points']:,} | {row['above_one']:,} | {row['point_MAE_lower_bound']:.8f} | {row['point_MAPE_lower_bound_percent']:.6f}% | {row['cell_equal_MAPE_lower_bound_percent']:.6f}% |")
    anchor = {domain: next(row for row in domain_rows if row["role"] == "val" and row["support"] == "anchor"
                          and row["source_domain"] == domain) for domain in ("HUST", "Stanford_2")}
    for row in anchor.values():
        require(row["above_one"] == row["points"] == row["cells"], "REPORTED_SOURCE_ANCHOR_CONFLICT_CHANGED")
    lines += ["", f"HUST source验证集{anchor['HUST']['cells']}块电池的有效anchor均高于1，anchor MAE下界为{anchor['HUST']['point_MAE_lower_bound']:.8f}、MAPE下界为{anchor['HUST']['point_MAPE_lower_bound_percent']:.6f}%。"
        + f"Stanford_2 source验证集{anchor['Stanford_2']['cells']}块电池的anchor均高于1，对应下界为{anchor['Stanford_2']['point_MAE_lower_bound']:.8f}和{anchor['Stanford_2']['point_MAPE_lower_bound_percent']:.6f}%。其余来源与每折query、anchor、dense明细保存在CSV。", "",
        "## 结论与限制", "",
        "- 该上界约束是SambaMixer在当前native SOH任务中的实质表达限制，训练query和anchor都受到影响。原source选模point-MAPE也具有正的不可达下界。", 
        "- 这些数值为仅由范围约束推出的保守下界。实际模型还受表征、优化、轨迹耦合和迁移误差影响，当前未计算它们在观测误差中的占比。",
        "- RUL-Mamba的SOH末端为Linear，内部SE的Sigmoid仅参与门控。当前范围结论不能用于解释RUL的跨域误差。",
        "- MambaSL官方源码SHA已核验，所有返回路径都返回线性logit或其池化结果；gating的Softmax只加权token logits，末端无固定[0,1]限制。完整静态证据另见HEAD_RANGE_STATIC_AUDIT。",
        "- 本次复用冻结source合同，保留原标签、网络和训练结果。没有据此修改头、删除标签或追加训练。", "",
        "## 证据强度", "", "source范围冲突与保守下界的置信度高，依据认证source数据及独立原评分算术验收。其对未知来源风险的定量解释仍待对应模型误差证据。", "",
        "## 交付", "",
        "SOURCE_HEAD_RANGE_BY_CONTEXT.csv含60行，逐fold、role及query/anchor/dense保留支持与三种聚合。SOURCE_HEAD_RANGE_BY_SOURCE_DOMAIN.csv保留相同上下文的来源分层。SOURCE_HEAD_RANGE_CONTEXT_POOL.csv为上述六行上下文加权汇总。"]
    (HERE / "SOURCE_HEAD_RANGE_REPORT_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    qa = dict(status="PASS_COMPLETED_SOURCE_RECEIPT_AGGREGATE_REPLAY", source_receipt_sha256=selected_sha,
        report_builder_sha256=sha(Path(__file__)), contexts=20, context_support_rows=len(contexts), source_domain_rows=len(domain_rows),
        all_primary_contexts_have_upper_range_conflict=all(row["above_one"] > 0 for row in contexts),
        lower_than_zero_points=sum(row["below_zero"] for row in contexts),
        repeated_validation_domain_statistics_identical=invariant, real_arrays_opened=0, target_arrays_opened=0,
        optimizer_updates=0, model_forward_calls=0,
        files={name: sha(HERE / name) for name in ("SOURCE_HEAD_RANGE_BY_CONTEXT.csv", "SOURCE_HEAD_RANGE_BY_SOURCE_DOMAIN.csv",
            "SOURCE_HEAD_RANGE_CONTEXT_POOL.csv", "SOURCE_HEAD_RANGE_REPORT_ZH.md")})
    require(qa["all_primary_contexts_have_upper_range_conflict"] and qa["lower_than_zero_points"] == 0, "SOURCE_RANGE_SUMMARY_DISAGREES")
    (HERE / "SOURCE_HEAD_RANGE_REPORT_QA.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qa, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
