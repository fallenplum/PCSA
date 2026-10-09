"""Generate the M7 evidence report and publication-ready audit figures."""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/m7_local_mixing_oof"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, records):
    fields = list(dict.fromkeys(k for r in records for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def main():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pymupdf

    cfg = read_json(ROOT / "configs/M7_LOCAL_MIXING_OOF_LOCK.json")
    verification = read_json(ROOT / "audit/M7_DELIVERY_VERIFICATION.json")
    replay = read_json(ROOT / "audit/M7_SELECTED_WEIGHT_REPLAY.json")
    assert verification["status"] == "PASS"
    assert replay["status"] == "PASS" and replay["replayed_cells"] == 36

    cell_rows = read_csv(OUT / "CELL_METRICS.csv")
    variants = tuple(cfg["variants"])
    cell_summary = []
    for variant in variants:
        values = [float(r["dataset_macro_mape_percent"]) for r in cell_rows if r["variant"] == variant]
        cell_summary.append({
            "variant": variant,
            "cv_seed_cells": len(values),
            "dataset_macro_mape_percent": statistics.mean(values),
            "cell_sd_pp": statistics.stdev(values),
        })
    write_csv(OUT / "M7_MODEL_SUMMARY.csv", cell_summary)

    effects = read_csv(OUT / "M7_VERIFIED_EFFECTS.csv")
    labels = {
        "LOCAL_ON_GATE_ON": "Local on, gate on",
        "LOCAL_ON_GATE_OFF": "Local on, gate off",
        "LOCAL_ON_MAIN": "Local main effect",
        "GATE_ON_MAIN": "Gate main effect",
    }
    main_contrasts = ["LOCAL_ON_GATE_ON", "LOCAL_ON_GATE_OFF", "LOCAL_ON_MAIN"]
    figdir = ROOT / "report/figures/m7_local_mixing_oof"
    figdir.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.6), layout="constrained")
    names = list(variants)
    variant_labels = ["A: k4 + gate", "B: k1 + gate", "C: k4, no gate", "D: k1, no gate"]
    colors = ["#6c8dac", "#aaaaaa", "#a2babb", "#d2bca5"]
    means = [float(next(r for r in cell_summary if r["variant"] == v)["dataset_macro_mape_percent"]) for v in names]
    axes[0].barh(np.arange(4), means, color=colors)
    axes[0].invert_yaxis()
    axes[0].set_yticks(np.arange(4), variant_labels)
    axes[0].set_xlim(0, max(means) + 0.22)
    axes[0].set_xlabel("MAPE (%) — mean of 9 CV × seed cells")
    axes[0].set_title("a   OOF prediction error", loc="left", weight="bold")
    for i, value in enumerate(means):
        axes[0].text(value + 0.02, i, f"{value:.4f}", va="center", fontsize=8)

    effect_values = {}
    for j, contrast in enumerate(main_contrasts):
        values = []
        # Reconstruct the nine cell points from the corrected effect definition
        # and formal CELL_METRICS, keeping dependence visible in the figure.
        for fold in cfg["cv_folds"]:
            for seed in cfg["seeds"]:
                metrics = {(r["outer"], r["seed"], r["variant"]): float(r["dataset_macro_mape_percent"]) for r in cell_rows}
                if contrast == "LOCAL_ON_GATE_ON":
                    value = metrics[(str(fold), str(seed), "B")] - metrics[(str(fold), str(seed), "A")]
                elif contrast == "LOCAL_ON_GATE_OFF":
                    value = metrics[(str(fold), str(seed), "D")] - metrics[(str(fold), str(seed), "C")]
                else:
                    value = 0.5 * ((metrics[(str(fold), str(seed), "B")] - metrics[(str(fold), str(seed), "A")]) +
                                   (metrics[(str(fold), str(seed), "D")] - metrics[(str(fold), str(seed), "C")]))
                values.append(value)
        effect_values[contrast] = values
        axes[1].scatter(values, np.arange(len(values)) * 0.035 + j - 0.14, s=16, color="#9099a1", alpha=.85)
        axes[1].scatter([statistics.mean(values)], [j], s=48, marker="D", color="#325b7e", zorder=3)
    axes[1].axvline(0, color="black", lw=.8)
    axes[1].axvline(cfg["gates"]["minimum_mean_gain_pp"], color="#b49258", ls="--", lw=.8)
    axes[1].set_yticks(range(3), [labels[x] for x in main_contrasts])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("MAPE reduction (percentage points)")
    axes[1].set_title("b   Local-mixing effects (9 cells)", loc="left", weight="bold")

    battery_rows = read_csv(OUT / "M7_VERIFIED_BATTERY_EFFECTS.csv")
    coverage = []
    for contrast in main_contrasts:
        values = [r["improved"] == "True" for r in battery_rows if r["contrast"] == contrast]
        coverage.append(100 * statistics.mean(values))
    axes[2].barh(range(3), coverage, color="#9fb1bf")
    axes[2].axvline(50, color="black", ls="--", lw=.8)
    axes[2].set_yticks(range(3), [labels[x] for x in main_contrasts])
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 100)
    axes[2].set_xlabel("Physical batteries improved (%)")
    axes[2].set_title("c   Coverage (480 batteries)", loc="left", weight="bold")
    for j, value in enumerate(coverage):
        axes[2].text(value + 2, j, f"{value:.1f}", va="center", fontsize=8)

    for ext in ("svg", "pdf", "png"):
        fig.savefig(figdir / f"M7_LOCAL_MIXING_OOF.{ext}", dpi=300)
    plt.close(fig)
    doc = pymupdf.open(figdir / "M7_LOCAL_MIXING_OOF.pdf")
    doc[0].get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6)).save(figdir / "M7_LOCAL_MIXING_OOF_PDF_QA.png")
    assert len(doc) == 1
    assert all(text in doc[0].get_text() for text in ("OOF prediction error", "Local-mixing effects", "Coverage"))
    (ROOT / "audit/M7_FIGURE_QA.json").write_text(json.dumps({
        "status": "PASS",
        "pages": len(doc),
        "backend": "Python matplotlib",
        "svg_editable_text": True,
        "pdf_embedded_truetype": True,
        "source_files": ["CELL_METRICS.csv", "M7_VERIFIED_EFFECTS.csv", "M7_VERIFIED_BATTERY_EFFECTS.csv"],
        "figure_contract": "Positive values mean k4/local lowers MAPE; dots are dependent CV-seed cells, not independent confidence intervals.",
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    effects_by_name = {r["contrast"]: r for r in effects}
    model_lines = [
        "# M7.0 — Local Selective Mixing Mechanism Audit",
        "",
        "**结论：k4 跨循环局部混合在动态 z 门控和无 z 门控两种匹配条件下都未达到预注册的独立收益门槛，M7 判定 NO_GO。**",
        "",
        "## 第一性原理问题",
        "",
        "M7 只问局部相邻循环混合是否在其他结构固定时提供可复现增益。若 k4 真是 Mamba2 电池收益的独立来源，保持输入、SOH Anchor、位置处理、Direct Head、B/C、Δ、损失、预算和初始化协议一致时，k4 相对 k1+参数补偿应在折、种子和电池层面同时稳定改善。",
        "",
        "## 设计与范围",
        "",
        "在 HUST source-train 的 480 个物理电池上复用 M6 冻结的 3 折 OOF 划分；每折 assessment 163、161、156 个电池，内层训练/选择集用于挑 epoch，assessment 只在选择后评价一次。四个变体从头训练，3 个种子（2024、42、3407），共 36 个正式 fit。四组定义为：A=k4+动态 SiLU z 门控；B=k1+动态 SiLU z 门控+hidden-4 token 补偿；C=k4+普通 RMSNorm+hidden-128 token MLP；D=k1+普通 RMSNorm+hidden-128 token MLP+hidden-4 局部补偿。k1/k4 的可训练参数差异为 512 个，即 0.0811%，低于冻结的 0.1% 匹配界限。",
        "",
        "这是 source-train 内部 OOF 机制审计，不是四个 source-validation 外部配置的扩展结论；outer test 保持封存。",
        "",
        "## OOF 模型结果",
        "",
        "| 变体 | 9 个 CV×seed cell 平均 domain-macro MAPE (%) | cell 间标准差 (pp) |",
        "| --- | ---: | ---: |",
    ]
    model_lines += [f"| {r['variant']} | {float(r['dataset_macro_mape_percent']):.6f} | {float(r['cell_sd_pp']):.6f} |" for r in cell_summary]
    model_lines += [
        "",
        "A 的 cell 平均 MAPE 最低，但这是描述性排序，不能替代预设的配对门槛。另有 `M7_POOLED_OOF_MODEL_SUMMARY.csv`，它先对同一电池的三个种子平均，再按 source-domain 等权，和上表的 cell 等权不是同一个估计量。",
        "",
        "## 预注册比较与结果",
        "",
        "门槛为：平均收益至少 0.03 pp；3/3 折均值为正；至少 2/3 种子均值为正；至少 7/9 配对为正；至少 50% 电池改善；无负向折均值；最大 source-domain 回退不超过 0.15 pp。正值定义为列出的机制降低 MAPE。",
        "",
        "| 比较 | 平均收益 (pp) | 正向配对 | 正向折 | 正向种子 | 改善电池 | 状态 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name in ("LOCAL_ON_GATE_ON", "LOCAL_ON_GATE_OFF", "LOCAL_ON_MAIN", "GATE_ON_MAIN"):
        r = effects_by_name[name]
        model_lines.append(
            f"| {r['label']} | {float(r['mean_gain_pp']):+.6f} | {r['positive_pairs']}/9 | {r['positive_outer_fold_means']}/3 | {r['positive_seed_means']}/3 | {float(r['unique_battery_improved_fraction'])*100:.1f}% | {r['status']} |"
        )
    model_lines += [
        "",
        "局部混合的主效应为 +0.023643 pp，方向偏正但低于 0.03 pp，且只有 5/9 配对为正、2/3 种子为正，因此不能升级为独立机制。动态门控主效应为 +0.009369 pp，同样未通过。",
        "",
        "## 时距与电池覆盖",
        "",
        "在动态门控条件下，k4 相对 k1 的 h50 平均收益为负（−0.011771 pp），h100 为 +0.018302 pp；这表明均值方向随时距变化，不能把局部混合解释为统一的短期或长期增益。在无门控条件下，k4 的总体均值达到 +0.030004 pp，但 5/9 配对为正而不是 7/9，且仍有 source-domain 回退。逐电池覆盖也只达到 56.0%（有门控）、53.8%（无门控），不能支持普遍性机制。",
        "",
        "![M7 OOF evidence](figures/m7_local_mixing_oof/M7_LOCAL_MIXING_OOF.png)",
        "",
        "## 聚合器审计与风险",
        "",
        "独立 delivery verifier 对 36 个 cell、1281 个训练 epoch 记录和 5760 条 assessment 逐电池记录完成哈希与指标复算；selected checkpoint 的 FP32 回放为 36/36 PASS，逐电池浮点差容差 1e-8。",
        "",
        "审计中发现：形式聚合器的 `LOCAL_GATE_ON`/`LOCAL_GATE_OFF` 代码系数与 lock 中“first-listed error minus second-listed error”的文字方向相反，`LOCAL_MAIN` 也取了反向系数，`GATE_MAIN` 重复了局部主效应。原始 `MECHANISM_GATES.json` 保留作为执行记录；本报告只使用 `M7_VERIFIED_*` 的独立校正结果，训练源码、权重和正式 fit 均未改动。首次聚合还因 `ids_hash` 未从 `m7_common` 导出而失败，随后由 `finish_m7_audit.py` 注入冻结的 M0 helper 完成聚合；该 wrapper 不在训练源码哈希中。",
        "",
        "优势：assessment 未参与 epoch 选择；物理电池在 OOF 中去重；统计量按折内训练集拟合；有门控与无门控两种条件都进行从头训练。风险：k1 补偿器与 k4 卷积不是同一函数空间；k1 参数只是在总量上匹配；所有折来自同一 HUST source-train pool，不能代表跨 source-validation 的外部稳定性；审计聚合器的符号问题降低原始汇总文件的可读性，但已由独立重算修复。",
        "",
        "## 研究决策",
        "",
        "M7 不支持把 k4 跨循环局部混合列为当前 Mamba2 电池模型的必要增益来源。下一轮不应继续叠加 k4、z 门控或新的 Horizon Correction；更合理的是保留参数匹配的 k1/无局部基线，回到 M0/M1 对状态递推必要性和 B/C、Δ 信息路径做受控验证，或先检查 k1 基线在各 source-domain 的风险是否值得外部复核。",
        "",
        "## 交付文件",
        "",
        "- `audit/M7_DELIVERY_VERIFICATION.json`：独立哈希与校正效应复算。",
        "- `audit/M7_SELECTED_WEIGHT_REPLAY.json`：36 个 selected checkpoint 的 FP32 回放。",
        "- `results/m7_local_mixing_oof/M7_VERIFIED_EFFECTS.csv`：按锁定方向重算的机制效应。",
        "- `report/figures/m7_local_mixing_oof/M7_LOCAL_MIXING_OOF.{svg,pdf,png}`：三联图及 PDF QA 预览。",
    ]
    (ROOT / "report/M7_LOCAL_MIXING_OOF_REPORT.md").write_text("\n".join(model_lines) + "\n", encoding="utf-8")
    print("M7_REPORT_AND_FIGURE_DONE", flush=True)


if __name__ == "__main__":
    main()
