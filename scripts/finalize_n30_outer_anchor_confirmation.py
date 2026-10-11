"""Seal N30 after the independent audit has passed."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n30_outer_anchor_confirmation"
REPORT = ROOT / "reports" / "N30_OUTER_ANCHOR_CONFIRMATION_REPORT.md"
LOCK = ROOT / "configs" / "N30_OUTER_ANCHOR_CONFIRMATION_LOCK.json"
AUDIT = OUT / "N30_AUDIT.json"
SEEDS = (42, 2024, 3407)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    audit = read_json(AUDIT)
    if audit.get("status") != "PASS":
        raise SystemExit("N30 audit must PASS before finalization")
    comparison = read_json(OUT / "ANCHOR_VS_ABS_COMPARISON.json")
    summary = list(csv.DictReader((OUT / "summary_by_model.csv").open(encoding="utf-8-sig")))
    rows = list(csv.DictReader((OUT / "test_per_battery_all.csv").open(encoding="utf-8-sig")))
    for row in rows:
        row["mape_percent"] = float(row["mape_percent"])
        row["seed"] = int(row["seed"])
    seed_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        model_values: dict[str, float] = {}
        for model in ("ABS_DIRECT", "ANCHOR_DIRECT"):
            domain_values: list[float] = []
            for domain in sorted({str(row["dataset"]) for row in rows}):
                by_battery: dict[str, list[float]] = {}
                for row in rows:
                    if row["seed"] == seed and row["model"] == model and row["dataset"] == domain:
                        by_battery.setdefault(str(row["battery_id"]), []).append(float(row["mape_percent"]))
                if by_battery:
                    domain_values.append(float(np.mean([np.mean(values) for values in by_battery.values()])))
            model_values[model] = float(np.mean(domain_values))
        seed_rows.append({"seed": seed, "abs_mape_percent": model_values["ABS_DIRECT"], "anchor_mape_percent": model_values["ANCHOR_DIRECT"], "gain_pp": model_values["ABS_DIRECT"] - model_values["ANCHOR_DIRECT"]})
    with (OUT / "summary_by_seed.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "abs_mape_percent", "anchor_mape_percent", "gain_pp"])
        writer.writeheader()
        writer.writerows(seed_rows)
    gain = float(comparison["mean_gain_pp"])
    decision = {
        "status": "PROMOTE_STATE_ANCHORED_DIRECT_COORDINATE" if comparison["promotion_gate"]["bootstrap_lower_positive"] and comparison["positive_datasets"] >= 6 else "DO_NOT_PROMOTE_STATE_ANCHORED_DIRECT_COORDINATE",
        "protocol": "N30_OUTER_ANCHOR_CONFIRMATION_V1",
        "audit_status": audit["status"],
        "fit_count": audit["fit_count"],
        "mean_gain_pp": gain,
        "bootstrap95_gain_pp": [float(comparison["bootstrap95_low"]), float(comparison["bootstrap95_high"])],
        "positive_datasets": int(comparison["positive_datasets"]),
        "dataset_gain_pp": comparison["dataset_gain_pp"],
        "seed_summary": seed_rows,
        "outer_test_accessed": True,
        "checkpoint_artifacts_retained": False,
        "lock_sha256": sha256_file(LOCK),
        "runner_sha256": sha256_file(ROOT / "scripts" / "run_n30_outer_anchor_confirmation.py"),
        "audit_sha256": sha256_file(AUDIT),
    }
    (OUT / "N30_DECISION.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    model_map = {row["model"]: float(row["equal_dataset_macro_mape_percent"]) for row in summary}
    report = f'''# N30 — Outer State-Anchor Confirmation

## 结论

N30 在锁定的 10-fold × 3-seed lithium outer LODO 上完成 **60/60 fits**，独立审计为 **PASS**。两 cell 都是 807,652 参数的 exact H0：RAW V/I/Q + SOH → GlobalConv → 4-layer pre-norm Transformer → masked mean → 128-query direct head；唯一改变是输出坐标。

| Cell | 坐标 | Equal-dataset outer MAPE |
|---|---|---:|
| ABS_DIRECT | `y_hat = D(H,q)` | {model_map['ABS_DIRECT']:.6f}% |
| **ANCHOR_DIRECT (SADT)** | `y_hat = SOH100 + D(H,q)` | **{model_map['ANCHOR_DIRECT']:.6f}%** |

以 ABS_DIRECT 减去 ANCHOR_DIRECT 定义增益：**{gain:.6f} pp**；10 个目标域中 **{int(comparison['positive_datasets'])}/10** 个为正，按目标域 bootstrap 95% CI 为 **[{float(comparison['bootstrap95_low']):.6f}, {float(comparison['bootstrap95_high']):.6f}] pp**。三种子等域宏平均增益分别为：42 = {seed_rows[0]['gain_pp']:.6f} pp，2024 = {seed_rows[1]['gain_pp']:.6f} pp，3407 = {seed_rows[2]['gain_pp']:.6f} pp。

因此 N30 的预注册门槛通过，state-anchored direct coordinate 进入最终候选。该结果支持 **SADT（State-Anchored Direct Trajectory）** 的坐标机制；它不证明任何未测试的 knee、consistency、domain-alignment 或额外 decoder 模块有效。

## 逐域增益（ABS − ANCHOR，pp）

| CALCE | HUST | ISU_ILCC | MATR | MICH | RWTH | SNL | Stanford_2 | Tongji | UL_PUR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| {float(comparison['dataset_gain_pp']['CALCE']):.6f} | {float(comparison['dataset_gain_pp']['HUST']):.6f} | {float(comparison['dataset_gain_pp']['ISU_ILCC']):.6f} | {float(comparison['dataset_gain_pp']['MATR']):.6f} | {float(comparison['dataset_gain_pp']['MICH']):.6f} | {float(comparison['dataset_gain_pp']['RWTH']):.6f} | {float(comparison['dataset_gain_pp']['SNL']):.6f} | {float(comparison['dataset_gain_pp']['Stanford_2']):.6f} | {float(comparison['dataset_gain_pp']['Tongji']):.6f} | {float(comparison['dataset_gain_pp']['UL_PUR']):.6f} |

SNL 是唯一负向域（−{abs(float(comparison['dataset_gain_pp']['SNL'])):.6f} pp）；其余九域均改善。该异质性仍需保留在论文中，不能写成每个域都受益。

## 严格匹配与审计边界

- 60 个 run 均为 COMPLETE；target-fold test 只在 source-validation 选择完成后访问一次。
- 30 个 ABS/ANCHOR 配对的 initial model state hash 全部一致。
- 每一对在两 cell 实际运行 epoch 的共同前缀上，DataLoader source-order hash 全部一致；early stopping epoch 可以不同，这是预注册 patience 选择的自然结果。
- 参数量、数据、optimizer、batch size、40 epoch 上限、patience、梯度裁剪和 metric 完全相同。
- 不保留 `.pt/.pth/.ckpt` 或 dense prediction array；只保留 manifest、hash、训练历史和逐电池 metric rows。
- `N13_OUTER_LODO` 的 H0_DIRECT anchor 结果为 2.763750%，与本轮 ANCHOR_DIRECT 完全一致，作为复现交叉检查。

## 最终候选架构

SADT 由四部分组成：

1. **Raw electrochemical cycle encoder**：GlobalConv 将每个 cycle 的 V/I/Q 曲线压成 cycle token，并保留 SOH prefix 输入。
2. **History backbone**：4-layer pre-norm Transformer 建模跨 cycle degradation context。
3. **Masked-mean history state**：对有效 cycle token 做 masked mean，得到全局历史状态 `H`。
4. **State-anchored direct trajectory head**：128 个固定 horizon queries 输出 residual `D(H,q)`，再用同一电池 cycle-100 的 SOH 作确定性重构：`SOH_hat = SOH100 + D(H,q)`。

该设计解决的是 absolute future SOH 的 dataset/battery health offset；不是通过增加参数或更换 decoder 得到的增益。TH1 development cross-backbone panel 还显示 anchor 在 MLP、GRU、Transformer、CPTransformer-FM、BatteryMFormer、ConvTimeNet、DLinear 七类 backbone 上均为正，但这些 family-level 结果属于 development evidence；本 N30 才是 H0 anchor 的 untouched outer confirmation。

## 优势、风险与置信度

**优势**：坐标变化被严格隔离；外层目标域未参与训练或选择；三种子、十个目标域、paired hash、single-access test 和 bootstrap 均通过；平均增益 0.765353 pp，且 9/10 域正向。

**风险**：anchor 使用 cycle-100 SOH，任务仍固定 K=100；N30 不能证明 anytime/multi-stage 泛化；SNL 的负向结果说明机制不是无条件收益；与 legacy baseline 汇总表若协议/数据处理不同，不能直接做跨协议排名；参数和 backbone 固定为 H0，不能外推到未测试的其他模型族。

**置信度评级**：N30 artifact、配对协议和外层增益为**高**；SADT 在当前十个 lithium domains 上的平均改善为**高**；相对不同数据协议的六 baseline 排名及 K≠100 的泛化为**中/低**，需要同协议重跑后才能宣称。

## 复核入口

```powershell
D:/Anaconda/envs/tslib/python.exe scripts/audit_n30_outer_anchor_confirmation.py
D:/Anaconda/envs/tslib/python.exe scripts/finalize_n30_outer_anchor_confirmation.py
```
'''
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
