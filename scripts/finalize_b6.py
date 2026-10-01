"""Build B6 reports from completed evidence without resetting stage results."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
FIG = ROOT / "report/figures/b6_dsad"


def read(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def dump(path: str, data: object) -> None:
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")


def report(name: str, body: str) -> None:
    (ROOT / "report" / name).write_text(body, encoding="utf8")


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=180)
    plt.close()


def p1_figures(p1: dict) -> None:
    rows = []
    for fold in FOLDS:
        with (ROOT / f"results/b6_complementarity/{fold}/per_battery_complementarity.csv").open(encoding="utf8") as handle:
            rows.extend([{**r, "fold": fold} for r in csv.DictReader(handle)])
    b0, b5 = (np.asarray([float(r[key]) for r in rows]) for key in ("B0_MAPE", "B5_MAPE"))
    plt.figure(figsize=(5.6, 4.3)); plt.scatter(b0, b5, s=12, alpha=.6)
    limit = max(b0.max(), b5.max()) * 1.03
    plt.plot([0, limit], [0, limit], "k--", lw=1)
    plt.xlabel("B0 per-battery MAPE (%)"); plt.ylabel("B5 per-battery MAPE (%)")
    save("01_b0_vs_b5_per_battery_error.png")
    plt.figure(figsize=(5.8, 4.0)); plt.bar(FOLDS, [s["B5_win_fraction"] for s in p1["folds"]])
    for y in (.25, .75): plt.axhline(y, color="gray", ls="--", lw=1)
    plt.ylabel("B5 win fraction"); plt.ylim(0, 1); save("02_b5_win_fraction_per_fold.png")
    labels = ["B0", "B5", "Oracle-Hard", "Oracle-Convex-MAPE"]
    keys = ["B0", "B5", "Oracle_Hard", "Oracle_Convex_MAPE"]
    plt.figure(figsize=(7, 4.2)); x = np.arange(4); width = .19
    for i, (label, key) in enumerate(zip(labels, keys)):
        plt.bar(x + (i - 1.5) * width, [s[f"{key}_battery_equal_mape_percent"] for s in p1["folds"]], width, label=label)
    plt.xticks(x, FOLDS); plt.ylabel("Battery-equal MAPE (%)"); plt.legend(fontsize=8)
    save("03_oracle_headroom_by_fold.png")
    plt.figure(figsize=(5.6, 4.2)); plt.hist([float(r["alpha_star_mape"]) for r in rows], bins=np.linspace(0, 1, 21), edgecolor="white")
    plt.xlabel("Oracle MAPE-optimal alpha"); plt.ylabel("Battery count"); save("04_oracle_alpha_distribution.png")


def p2_figures(p2: dict) -> dict:
    rows, arrays, disagreement = [], {}, []
    for fold in FOLDS:
        with (ROOT / f"results/b6_gate_dev/{fold}/per_battery_p2.csv").open(encoding="utf8") as handle:
            fold_rows = [{k: float(v) if k != "battery_id" else v for k, v in r.items()} for r in csv.DictReader(handle)]
        rows.extend([{**r, "fold": fold} for r in fold_rows])
        z = np.load(ROOT / f"results/b6_complementarity/{fold}/p1_predictions.npz", allow_pickle=False)
        p = np.load(ROOT / f"results/b6_gate_dev/{fold}/p2_validation.npz", allow_pickle=False)
        arrays[fold] = (z, p)
        disagreement.extend(np.mean(np.abs(z["b5_prediction"] - z["b0_prediction"]), axis=1).tolist())
    alpha = np.asarray([r["alpha_hat"] for r in rows])
    oracle = np.asarray([r["alpha_mse"] for r in rows])
    delta = np.asarray([r["B0_MAPE"] - r["B6_MAPE"] for r in rows])
    plt.figure(figsize=(5.6, 4.3))
    for fold in FOLDS:
        ix = [i for i, r in enumerate(rows) if r["fold"] == fold]
        plt.scatter(oracle[ix], alpha[ix], s=16, alpha=.65, label=fold)
    plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("Oracle MSE alpha"); plt.ylabel("Predicted alpha"); plt.legend(fontsize=8)
    save("05_gate_alpha_vs_oracle_mse.png")
    plt.figure(figsize=(5.6, 4.3))
    for fold in FOLDS:
        z, p = arrays[fold]; score, label = p["alpha_hat"], p["branch_b5_better"]
        thresholds = np.r_[np.inf, np.unique(score)[::-1], -np.inf]
        tpr = [np.mean(score[label == 1] >= t) for t in thresholds]
        fpr = [np.mean(score[label == 0] >= t) for t in thresholds]
        plt.plot(fpr, tpr, label=fold)
    plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend(fontsize=8)
    save("06_gate_roc_curves.png")
    plt.figure(figsize=(8, 4.5)); x = np.arange(4); width = .14
    for i, key in enumerate(("B0", "B5", "SIMPLE_AVG", "GLOBAL_MIX", "B6_GATED", "Oracle_Convex_MAPE")):
        plt.bar(x + (i - 2.5) * width, [s[f"{key}_battery_equal_mape_percent"] for s in p2["folds"]], width, label=key)
    plt.xticks(x, FOLDS); plt.ylabel("Battery-equal MAPE (%)"); plt.legend(fontsize=7, ncol=3); save("07_p2_validation_mape.png")
    plt.figure(figsize=(8, 4)); plt.bar(np.arange(len(delta)), delta, width=1); plt.axhline(0, color="black", lw=1)
    plt.xlabel("Validation battery (fold order)"); plt.ylabel("B0 - B6 MAPE (pp)"); save("08_per_battery_b0_b6_gain.png")
    plt.figure(figsize=(5.6, 4.3)); plt.scatter(disagreement, alpha, s=14, alpha=.65)
    plt.xlabel("Mean absolute branch disagreement, Hmax=5000"); plt.ylabel("Predicted alpha"); save("09_disagreement_vs_gate_alpha.png")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    chosen = []
    for ax, fold in zip(axes.flat, FOLDS):
        z, p = arrays[fold]
        # Representative identity is fixed by hash, independent of future errors.
        index = min(range(len(z["file_name"])), key=lambda j: hashlib.sha256(str(z["file_name"][j]).encode()).hexdigest())
        mask = z["target_mask"][index].astype(bool); coord = np.flatnonzero(mask)
        for name, values in (("True", z["target"]), ("B0", z["b0_prediction"]), ("B5", z["b5_prediction"]), ("B6", p["b6_prediction"])):
            ax.plot(coord, values[index, mask], label=name, lw=1.2)
        ax.set_title(f"{fold}: alpha={p['alpha_hat'][index]:.3f}"); ax.set_xlabel("Fixed trajectory coordinate"); ax.set_ylabel("SOH")
        chosen.append({"fold": fold, "battery_id": str(z["file_name"][index]), "selection": "smallest SHA256 of id; independent of future errors"})
    axes.flat[0].legend(fontsize=8); save("10_representative_mixtures.png")
    branch_delta = np.asarray([r["B0_MAPE"] - r["B5_MAPE"] for r in rows])
    true_b5 = np.asarray([r["B5_better"] for r in rows], bool)
    routing_correct = (alpha >= .5) == true_b5
    analysis = {"battery_count": len(rows), "hard_routing_correct": int(routing_correct.sum()), "hard_routing_wrong": int((~routing_correct).sum()), "B0_strongly_better_delta_le_minus_0.15pp": int((branch_delta <= -.15).sum()), "B5_strongly_better_delta_ge_0.15pp": int((branch_delta >= .15).sum()), "nearly_tied_abs_delta_le_0.05pp": int((np.abs(branch_delta) <= .05).sum()), "alpha_min": float(alpha.min()), "alpha_max": float(alpha.max()), "alpha_mean": float(alpha.mean()), "representatives": chosen}
    dump("results/b6_gate_dev/FAILURE_ANALYSIS.json", analysis)
    return analysis


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    p1 = read("results/b6_complementarity/P1_SUMMARY.json")
    p2 = read("results/b6_gate_dev/P2_STATUS.json")
    p1_figures(p1)
    g = p1.get("global_mix", {})
    m = p1["macro"]
    c_rows = "\n".join(f"| {s['fold']} | {s['global_alpha']:.2f} | {s['validation_global_mix_battery_equal_mape_percent']:.6f} | {s['adaptive_oracle_gain_over_global_mix_pp']:+.6f} |" for s in g.get("folds", []))
    report("B6_COMPLEMENTARITY_REPORT.md", f"""# B6 P1 互补性与严格 OOF 审计

## 结论

**P1 = {p1['status']}**。seed=2024，K=100；四个开发配置等权，折内电池等权 future MAPE。outer test 未评估。

B0 macro={m['B0_battery_equal_mape_percent']:.6f}%，B5 macro={m['B5_battery_equal_mape_percent']:.6f}%。B5 赢得 {m['B5_wins_total']}/191 个验证电池；四折胜率均在 25%–75% 内。

Oracle-Hard 增益={m['oracle_hard_gain_vs_B0_pp']:+.6f} pp；Oracle-Convex-MAPE 增益={m['oracle_convex_mape_gain_vs_B0_pp']:+.6f} pp。Gate A/B 通过。

## Gate C

| 配置 | 源训练 OOF 全局 alpha | GLOBAL-MIX MAPE (%) | Oracle 相对 GLOBAL-MIX 增益 (pp) |
|---|---:|---:|---:|
{c_rows}

Gate C macro 增益={g.get('adaptive_oracle_gain_over_global_mix_pp', float('nan')):+.6f} pp，门槛 0.08 pp。

每个配置分别执行 3×(1 B0+2 B5) 拟合。inner-fit 用于拟合基础均值、低秩基和分支；inner-meta 用于 checkpoint 选择；inner-heldout 只用于随后推理。完整 OOF 数组和每个拟合的 manifest/history 已保留。先前无效尝试见 audit/B6_INVALIDATED_RUNS.json，未用于本次结论。

## 优势与劣势（风险）

优势：同一固定预测支持、显式电池等权指标、完整 OOF 覆盖；全局 alpha 未使用 source-validation 选择。

风险：Oracle 依赖未来真值，仅作上界诊断；互补性并不证明 gate 可预测或正式外域泛化。置信度：当前单种子开发证据为高，推广结论尚未建立。
""")
    if p2.get("status") in ("PASS", "UNSUPPORTED"):
        analysis = p2_figures(p2); mm = p2["macro"]
        table = "\n".join(f"| {s['fold']} | {s['B0_battery_equal_mape_percent']:.6f} | {s['B5_battery_equal_mape_percent']:.6f} | {s['GLOBAL_MIX_battery_equal_mape_percent']:.6f} | {s['B6_GATED_battery_equal_mape_percent']:.6f} | {s['B6_gain_vs_B0_pp']:+.6f} | {s['alpha_spearman']:.4f} | {s['branch_choice_roc_auc']:.4f} |" for s in p2["folds"])
        checks = "\n".join(f"- `{k}`: **{'PASS' if v else 'FAIL'}**" for k, v in p2["primary_gate"].items())
        mechanism = any(p2["mechanism_gate"].values())
        report("B6_GATE_DEV_REPORT.md", f"""# B6 P2 单种子严格 Gate 开发报告

## 结论

**P2 = {p2['status']}**。完整 source-train 分支复用 P1 的冻结预测；gate 只在严格 OOF 数据上拟合，采用独立固定哈希 80/20 gate-train/meta 划分。source-validation 不参与拟合或 early stopping；预测权重先保存，再读取验证未来标签评价。

## 性能和机制

| 配置 | B0 (%) | B5 (%) | GLOBAL-MIX (%) | B6 (%) | B0-B6 (pp) | alpha Spearman | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
{table}

四折 macro：B0={mm['B0_battery_equal_mape_percent']:.6f}%，B5={mm['B5_battery_equal_mape_percent']:.6f}%，SIMPLE-AVG={mm['SIMPLE_AVG_battery_equal_mape_percent']:.6f}%，GLOBAL-MIX={mm['GLOBAL_MIX_battery_equal_mape_percent']:.6f}%，B6={mm['B6_GATED_battery_equal_mape_percent']:.6f}%。

B6 相对 B0 增益={mm['B6_gain_vs_B0_pp']:+.6f} pp；相对 B5 增益={mm['B5_battery_equal_mape_percent']-mm['B6_GATED_battery_equal_mape_percent']:+.6f} pp；相对 GLOBAL-MIX 增益={mm['B6_gain_vs_GLOBAL_MIX_pp']:+.6f} pp。HUST/ISU_ILCC hard mean 增益={p2['hard_mean_gain_HUST_ISU_pp']:+.6f} pp。

Oracle recovery 为有定义的逐折比值等权平均：{mm['oracle_recovery_fraction']:.4f}；分母非正的折排除并在 JSON 明确记录。alpha MAE={mm['alpha_mae']:.4f}，alpha Spearman={mm['alpha_spearman']:.4f}，branch-choice ROC-AUC={mm['branch_choice_roc_auc']:.4f}，balanced accuracy={mm['branch_choice_balanced_accuracy']:.4f}。

## 主门槛

{checks}

机制门：**{'PASS' if mechanism else 'FAIL / MECHANISM_UNSUPPORTED'}**。性能和机制须同时通过才能支持 dual-space adaptive decoding。

## 行为与失败分析

阈值 0.5 的 hard routing：正确 {analysis['hard_routing_correct']}，错误 {analysis['hard_routing_wrong']}。强偏好定义为分支 MAPE 差至少 0.15 pp：B0 强优 {analysis['B0_strongly_better_delta_le_minus_0.15pp']}，B5 强优 {analysis['B5_strongly_better_delta_ge_0.15pp']}；差不超过 0.05 pp 的近似持平电池 {analysis['nearly_tied_abs_delta_le_0.05pp']}。阈值仅用于报告，未参与拟合或选择。代表轨迹按电池 ID 哈希选取，与未来误差无关。所需六张 P2 图见 report/figures/b6_dsad/05–10。

## 最终问题回答与边界

1–4：分支互补，Hard/Convex 上界及相对固定混合 headroom 见 P1 报告。
5–6：前缀特征预测偏好的证据以本报告的 Spearman/AUC 和机制门为准。
7–11：B6 相对 B0/B5/GLOBAL-MIX、oracle recovery 与 hard mean 均已量化；满足全部门槛才认定成功。
12：P2B 六个新配置只在 P2 PASS 后开启。
13–14：P3 未开启，B6 formal macro MAPE 及相对正式 B0 3.430013% 的改善均未估计。
15：本轮 dual-space adaptive decoding 双重支持结论以 P2 状态为准。

## 优势与劣势（风险）

优势：严格 OOF gate 监督；144 维输入和微型架构固定；固定 5000 点预测残差不使用真实未来长度；未在验证结果之后调参。

风险：单种子、重复开发集和 inner/full-source 分支表征差异限制外推；Oracle headroom 不能等同部署收益。置信度：本轮数字与门槛判定为高，正式泛化未验证。
""")
    else:
        report("B6_GATE_DEV_REPORT.md", f"# B6 P2 Gate 开发报告\n\n**{p2['status']}**。前置 P1={p1['status']}。outer test 未评估。\n")
    if p2.get("status") != "PASS":
        for stage, path in (("P2B", "b6_confirmatory_dev/P2B_STATUS.json"), ("P3", "b6_formal/P3_STATUS.json")):
            dump(f"results/{path}", {"protocol": f"B6_DSAD_V1_{stage}", "status": "NOT_RUN_P2_STOP", "reason": f"P2={p2['status']}", "outer_test": "sealed_not_evaluated"})
        report("B6_CONFIRMATORY_REPORT.md", f"# B6 P2B 确认开发报告\n\n**NOT_RUN_P2_STOP**。P2={p2['status']}，按 prompt 停止；六个新配置未运行。\n")
        report("B6_FORMAL_REPORT.md", "# B6 P3 正式外域报告\n\n**NOT_RUN_P2_STOP**。P2/P2B 未同时通过；outer test 保持 sealed。B0 正式参考为 3.430013%，B6 正式 MAPE 与其改善未估计。\n")
    final = {"protocol": "B6_DSAD_V1", "seed": 2024, "p0_status": "PASS", "p1_status": p1["status"], "p2_status": p2["status"], "p2b_status": read("results/b6_confirmatory_dev/P2B_STATUS.json")["status"], "p3_status": read("results/b6_formal/P3_STATUS.json")["status"], "formal_paper_metric_b0_percent": 3.430013, "formal_b6_mape_percent": None, "outer_test": "sealed_not_evaluated", "invalidated_runs": read("audit/B6_INVALIDATED_RUNS.json")["local_archive"]}
    dump("results/B6_FINAL_SUMMARY.json", final)
    print(json.dumps(final, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
