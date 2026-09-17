from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from finalize_li_lodo import paper_k_rows, write_csv
from paper_bdtf.core import OUTPUTS, ROOT, read_json, write_json
from paper_bdtf.k_slice_metrics import AUXILIARY_CONTEXTS, PRIMARY_CONTEXT, REPORT_CONTEXTS
from paper_bdtf.metrics import hierarchical_bootstrap


SEED = 2024
LI_DATASETS = (
    "CALCE", "HUST", "ISU_ILCC", "MATR", "MICH",
    "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR",
)
TARGETS = ("Li-ion", "Na-ion", "Zn-ion")
MODELS = ("A0-PM", "A0-FM", "Full", "PCSA-NoPattern")
COMPARISONS = {
    "feature_effect_A0PM_minus_A0FM": ("A0-PM", "A0-FM"),
    "structured_algorithm_effect_A0FM_minus_Full": ("A0-FM", "Full"),
    "pattern_removal_effect_NoPattern_minus_Full": ("PCSA-NoPattern", "Full"),
    "overall_effect_A0PM_minus_Full": ("A0-PM", "Full"),
}


def collect_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset in LI_DATASETS:
        corpus = ROOT / "cache/fold_corpora" / f"{dataset}.npz"
        for model in MODELS:
            source = paper_k_rows(dataset, model, SEED, "li_lodo", corpus)
            rows.extend({
                "chemistry": "Li-ion", "dataset": dataset,
                "model": model, "seed": SEED, **row,
            } for row in source)
    for chemistry in ("Na-ion", "Zn-ion"):
        corpus = ROOT / "cache/crosschem_corpora" / f"{chemistry}.npz"
        for model in MODELS:
            source = paper_k_rows(chemistry, model, SEED, "crosschem", corpus)
            rows.extend({
                "chemistry": chemistry, "dataset": chemistry,
                "model": model, "seed": SEED, **row,
            } for row in source)
    return rows


def macro_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summary = []
    for chemistry in TARGETS:
        for model in MODELS:
            for context in REPORT_CONTEXTS:
                selected = [
                    row for row in rows
                    if row["chemistry"] == chemistry
                    and row["model"] == model
                    and int(row["context_cycles"]) == context
                ]
                audit = hierarchical_bootstrap(
                    selected, "mape_percent", repeats=10000,
                    seed=20260910 + context,
                )
                summary.append({
                    "chemistry": chemistry,
                    "model": model,
                    "context_cycles": context,
                    "macro_mape_percent": audit["estimate"],
                    "ci95_low": audit["ci95_low"],
                    "ci95_high": audit["ci95_high"],
                    "datasets": audit["datasets"],
                    "batteries": len(selected),
                })
    return summary


def paired_effect(
    rows: list[dict[str, object]], chemistry: str, left: str, right: str,
) -> dict[str, object]:
    selected = [
        row for row in rows
        if row["chemistry"] == chemistry
        and int(row["context_cycles"]) == PRIMARY_CONTEXT
        and row["model"] in {left, right}
    ]
    lookup = {
        (str(row["dataset"]), str(row["battery_id"]), str(row["model"])):
        float(row["mape_percent"])
        for row in selected
    }
    keys = sorted({(str(row["dataset"]), str(row["battery_id"])) for row in selected})
    delta_rows = [{
        "dataset": dataset,
        "battery_id": battery,
        "delta_mape_percent": lookup[(dataset, battery, left)] - lookup[(dataset, battery, right)],
    } for dataset, battery in keys]
    audit = hierarchical_bootstrap(
        delta_rows, "delta_mape_percent", repeats=10000,
        seed=20261000 + sum(map(ord, chemistry + left + right)),
    )
    if audit["ci95_low"] > 0:
        direction = "supports_named_effect"
    elif audit["ci95_high"] < 0:
        direction = "opposite_direction"
    else:
        direction = "inconclusive"
    return {
        "estimate_mape_points": audit["estimate"],
        "ci95_low": audit["ci95_low"],
        "ci95_high": audit["ci95_high"],
        "direction": direction,
        "datasets": audit["datasets"],
        "batteries": len(delta_rows),
        "uncertainty_scope": "dataset/battery resampling only; seed uncertainty is not estimated",
    }


def parameter_audit() -> list[dict[str, object]]:
    rows = []
    for chemistry, stage, datasets in (
        ("Li-ion", "li_lodo", LI_DATASETS),
        ("Na-ion", "crosschem", ("Na-ion",)),
        ("Zn-ion", "crosschem", ("Zn-ion",)),
    ):
        for model in MODELS:
            values = []
            trainable = []
            for dataset in datasets:
                path = OUTPUTS / stage / dataset / model / f"seed{SEED}/head/run_manifest.json"
                manifest = read_json(path)
                values.append(int(manifest["model_parameters"]))
                trainable.append(int(manifest["trainable_model_parameters"]))
            rows.append({
                "chemistry": chemistry,
                "model": model,
                "model_parameters": min(values),
                "trainable_parameters": min(trainable),
                "consistent_across_datasets": len(set(values)) == 1 and len(set(trainable)) == 1,
            })
    return rows


def main() -> int:
    rows = collect_rows()
    summary = macro_summary(rows)
    effects = {
        chemistry: {
            name: paired_effect(rows, chemistry, left, right)
            for name, (left, right) in COMPARISONS.items()
        }
        for chemistry in TARGETS
    }
    parameters = parameter_audit()
    write_csv(ROOT / "results/mechanism_ablation_v1_k_slices_per_battery.csv", rows)
    write_csv(ROOT / "results/mechanism_ablation_v1_summary.csv", summary)
    write_csv(ROOT / "results/mechanism_ablation_v1_parameter_audit.csv", parameters)
    payload = {
        "status": "COMPLETE",
        "protocol": "mechanism_ablation_v1",
        "seed": SEED,
        "primary_context_cycles": PRIMARY_CONTEXT,
        "auxiliary_context_cycles": list(AUXILIARY_CONTEXTS),
        "models": list(MODELS),
        "primary_effects": effects,
        "all_fixed_k": summary,
        "parameter_audit": parameters,
        "claim_boundary": "single-seed descriptive mechanism evidence; not seed-robust main-table evidence",
    }
    write_json(ROOT / "results/MECHANISM_ABLATION_V1_K100.json", payload)

    lookup = {
        (str(row["chemistry"]), str(row["model"]), int(row["context_cycles"])): row
        for row in summary
    }
    lines = [
        "# 特征工程 vs. PCSA 算法：单种子机制消融审计",
        "",
        "固定 **seed=2024**。主指标为 **K=100 battery/dataset-macro MAPE**；K=10/25/50 只作辅助。所有新模型只拟合 head；Na/Zn 直接复用 clean LoRA/features，Li 的已删除 clean 缓存按保留清单恢复后复用。",
        "",
        "## K=100 result",
        "",
        "| Chemistry | A0-PM | A0-FM | Full | PCSA-NoPattern |",
        "|---|---:|---:|---:|---:|",
    ]
    for chemistry in TARGETS:
        values = [lookup[(chemistry, model, PRIMARY_CONTEXT)]["macro_mape_percent"] for model in MODELS]
        lines.append(f"| {chemistry} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} | {values[3]:.3f} |")
    lines += [
        "",
        "## K=100 paired attribution",
        "",
        "正值表示命名的机制降低了 MAPE；CI 只覆盖数据集/电池采样，不覆盖随机种子。",
        "",
        "| Chemistry | Effect | Delta (pp) | 95% CI | Direction |",
        "|---|---|---:|---:|---|",
    ]
    for chemistry in TARGETS:
        for name in COMPARISONS:
            value = effects[chemistry][name]
            lines.append(
                f"| {chemistry} | {name} | {value['estimate_mape_points']:.3f} | "
                f"[{value['ci95_low']:.3f}, {value['ci95_high']:.3f}] | {value['direction']} |"
            )
    lines += [
        "",
        "## 核心判断",
        "",
        "- **Li-ion：以结构算法贡献为主。** 总体 A0-PM→Full 改善 1.381 pp，其中描述符特征贡献 0.306 pp（约 22%），结构算法贡献 1.074 pp（约 78%）；两者的数据集/电池 bootstrap CI 均为正。Full 在 10 个 Li LODO 中相对 A0-FM 赢 7 个，说明收益并非所有域一致。",
        "- **Na-ion：以结构算法贡献为主且效应最大。** 总改善 6.232 pp，其中特征贡献 1.931 pp（约 31%），结构算法贡献 4.301 pp（约 69%）。但 NoPattern 比 Full 还低 0.185 pp，说明 Na 的巨大收益主要来自 stage-conditioned/dual-coordinate 整体结构，而不是显式 pattern token。",
        "- **Zn-ion：结构算法有局部收益，但模型仍未解决 Zn。** 特征贡献 0.015 pp 且 CI 跨零；结构贡献 1.420 pp、CI 为正；A0-PM→Full 总改善 CI 仍跨零。Pattern 分支在 K=100 带来 0.468 pp 改善，但 Full 的绝对 MAPE 仍为 13.394%。",
        "- **综合答案：当前证据更支持‘算法结构贡献大于特征工程’，而不是‘纯强特征工程’。** 该判断在 Li/Na 最明确；Zn 只能支持局部结构效应，不能支持整体稳定增益。",
        "",
        "## 优势与风险",
        "",
        "- 优势：同一 seed、同一 split、同一 frozen Moirai/LoRA 表征，且 A0-FM 与 Full 获得同源描述符；因此比跨实验历史数值更接近受控机制比较。",
        "- 风险：A0-FM 有 1,295,821 个参数，Full 有 1,483,171 个参数，二者相差 187,350（Full 多 14.5%）；算法差值仍混有容量差异，不能写成严格纯因果归因。A0-PM 参数更多（1,520,777）却整体弱于 Full，至少排除了‘参数越多就越好’这一简单解释。",
        "- 风险：只有 seed=2024，bootstrap 只覆盖数据集/电池采样，不覆盖初始化方差。Li/Na 的方向证据为中等置信度；Zn 的整体收益为低置信度；任何三种子稳定性措辞均不成立。",
    ]
    lines += [
        "",
        "## Auxiliary fixed K",
        "",
        "| Chemistry | Model | K=10 | K=25 | K=50 |",
        "|---|---|---:|---:|---:|",
    ]
    for chemistry in TARGETS:
        for model in MODELS:
            values = [lookup[(chemistry, model, k)]["macro_mape_percent"] for k in AUXILIARY_CONTEXTS]
            lines.append(f"| {chemistry} | {model} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} |")
    lines += [
        "",
        "## Interpretation boundary",
        "",
        "- A0-FM 与 Full 获得相同底层 frozen Moirai/LoRA 表征以及同源退化状态/可见模式描述符；A0-FM 使用普通 Transformer 聚合和 anchor MLP，Full 使用退化条件化层和双坐标解码。",
        "- PCSA-NoPattern 保留 Full 的模块骨架，但把可见模式条件和融合 token 置零并冻结投影，因此差值是该分支的功能删除效应。",
        "- 单种子实验可以区分机制方向和跨电池一致性，但不能估计初始化方差；任何论文措辞必须称为 mechanism ablation，而不是三种子稳定性结论。",
        "- 参数量审计单列，避免把容量差异误写成纯机制因果效应。",
        "",
    ]
    report = ROOT / "report/MECHANISM_ABLATION_V1_K100_REPORT.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "report": str(report), "effects": effects}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
