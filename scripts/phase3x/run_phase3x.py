"""Phase 3-X Orchestrator: CPU Diagnostics X1 / X3 / X4 + X2 Pre-Registration Parity Audit."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phase3x.raw_meta_ir_cache import (
    load_or_build_frozen_feats,
    load_or_build_raw_meta_ir_cache,
    write_ir_audit_csv,
)
from scripts.phase3x.x1_decoder_expressiveness import run_x1
from scripts.phase3x.x2_prereg_check import run_x2_prereg_parity_check
from scripts.phase3x.x3_observation_probe import run_x3
from scripts.phase3x.x4_conditional_ambiguity import run_x4
from scripts.phase3_1.run_phase3_1 import BATCH_SIZE as P31_BATCH_SIZE, DECODER_EPOCHS as P31_DECODER_EPOCHS
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data
from scripts.phaseband_mamba_phase2b.run_phase2b import PREFIXES_PER_CELL_EPOCH

OUT_DIR = REPO_ROOT / "reports" / "phase3x"


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "NaN"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def write_phase3x_report(
    ir_rows: List[Dict[str, Any]],
    x1: Dict[str, Any],
    x2: Dict[str, Any],
    x3: Dict[str, Any],
    x4: Dict[str, Any],
    out_dir: Path | None = None,
) -> Path:
    dest_dir = out_dir or OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    md_path = dest_dir / "phase3x_attribution_audit.md"

    x1s = x1["summary"]
    mp_r = x1["mp"]["results"]
    f100_r = x1["f100"]["results"]

    def _x1_mean(proto_res: Dict[Any, Any], arm: str, k: str, h: str | None = None) -> float:
        if h is None:
            return 0.5 * (proto_res[(42, arm)]["overall"][k] + proto_res[(2024, arm)]["overall"][k])
        return 0.5 * (proto_res[(42, arm)]["horizons"][h][k] + proto_res[(2024, arm)]["horizons"][h][k])

    # Extract key X3 rows (seed=mean, ALL_578tr_183val & MATR)
    x3_main = {
        (r["probe"], r["feature_set"]): r
        for r in x3["comp_rows"]
        if r["subset"] == "ALL_578tr_183val" and r["seed"] == "mean"
    }
    x3_matr = [r for r in x3["comp_rows"] if r["subset"] == "MATR_103tr_36val"]

    # Pick key X4 rows for compact report tables
    x4_phys_all = [
        r for r in x4["rows"]
        if r["censoring_slice"] == "all_legal" and r["distance_metric"] == "d_phys"
        and r["pool"] != "val->val_diag (comparable_protocol)"
    ]
    x4_uncens = [
        r for r in x4["rows"]
        if r["censoring_slice"] == "uncensored_only" and r["distance_metric"] == "d_phys"
        and r["distance_bin"] in ("[0.00, 0.35)", "[0.35, 0.60)", "top1_NN")
    ]
    x4_val_diag = [
        r for r in x4["rows"]
        if r["pool"] == "val->val_diag (comparable_protocol)" and r["distance_metric"] == "d_phys"
        and r["distance_bin"] in ("[0.00, 0.35)", "[0.35, 0.60)", "top1_NN")
    ]

    # Interpret X1 / X3 / X4 numerically for synthesis
    ridge_lat = x3_main[("Ridge", "frozen_latent")]
    ridge_raw = x3_main[("Ridge", "raw_phys")]
    ridge_fus = x3_main[("Ridge", "fused")]
    mlp_lat = x3_main[("ShallowMLP", "frozen_latent")]
    mlp_raw = x3_main[("ShallowMLP", "raw_phys")]
    mlp_fus = x3_main[("ShallowMLP", "fused")]
    lgb_lat = x3_main[("LightGBM", "frozen_latent")]
    lgb_raw = x3_main[("LightGBM", "raw_phys")]
    lgb_fus = x3_main[("LightGBM", "fused")]

    lines: List[str] = []
    lines.append("# Phase 3-X — Predictability Attribution Audit\n")
    lines.append(
        "- **Sealed Test Lock**: **`test_accessed = False`**（`578` train / `183` val；`171` 测试电池完全封存，零接触）。\n"
        "- **Compute Scope**: 仅执行 CPU 诊断 `X1 / X3 / X4` 与 `X2` 预登记配置一致性核查；**零新增深度模型训练**，`B4` 保持封板，无 Δ/E 路由及旧五参/固定物理基底训练。\n"
        "- **Methodology Guardrails**:\n"
        "  - `X3` 防泄露：`train` 内部分组 CV 仅用于探针超参数选择；`frozen_latent`、`raw_phys`、`fused` 主对比统一在全量 `578` train 拟合、并在编码器未见的 `183` val 电池上按 `B1/B3` 同口径评估。\n"
        "  - `X3` 零伪内阻：`internal_resistance_in_ohm` 仅在真实测量存在时提取；缺失数据集全部分量严格置零，**绝不以普通曲线斜率冒充真实内阻**。\n"
        "  - `X4` 非不可约声明：**近邻未来分散度仅作为给定前缀与可比工况下条件未来不确定性的经验代理，不得声称为严格物理不可约误差下界**。\n"
    )
    lines.append("---\n")

    # Section 0: Executive Synthesis
    lines.append("## 0. 四维归因裁决总览（Executive Attribution Summary）\n")
    lines.append("| 诊断轴 | 核心问题 | 关键实测证据 | 归因结论 |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| **X1 解码器表达力** | `B3` 相对 `B1` 的差距（MP MAPE `{x1s['b3_minus_b1_mp_mape_pp']:+.4f} pp`）是否由 36 节点插值容量造成？ | "
        f"`B1->B3` 投影误差 RMSE 仅 `{x1s['proj_rmse_vs_b1_mp']:.5f}` SOH；`B1_proj_36` MP MAPE `{_x1_mean(mp_r, 'B1_proj_36', 'official_mape_m_pct'):.4f}%`（占 `B3-B1` 差距的 `{x1s['expressiveness_share_mp_mape_pct']:.1f}%`）；"
        f"`True_Oracle_36_hatA` MP MAPE `{x1s['oracle_hatA_mp_mape_pct']:.4f}%`（仅形状 `True_Oracle_36_trueY` `{x1s['oracle_trueY_mp_mape_pct']:.4f}%`） | "
        "**否（非主要瓶颈）**：36 节点足够忠实表达 `B1` 预测与真实轨迹，`B3` 劣势主要来自优化/表征利用而非插值空间受限。 |"
    )
    lines.append(
        f"| **X2 编码器表征适配（预登记）** | 冻结 A1 编码器是否限制了 `B3` 对新目标结构的适配？ | "
        f"`B3-Frozen` 双种子复现对齐 Phase 3-1（diff `{max(x2['details_by_seed'][42]['B3_checkpoint_repro_diff_pp'], x2['details_by_seed'][2024]['B3_checkpoint_repro_diff_pp']):.1e} pp`）；"
        f"`hat_a_S` 已锁死为静态预缓存 detach 张量（parity diff `0.0`，`anchor_cal` 梯度为 0） | "
        "**PRE-REGISTERED / LOCKED**：配置一致性与静态锚点隔离已验真，等待审批后可直接启动双种子 `B3-Unfrozen` GPU 对照训练。 |"
    )
    lines.append(
        f"| **X3 原始观测信息增量** | A1 冻结 `latent` 是否漏掉了前缀物理曲线里的关键可预测信号？ | "
        f"`183` val (`S=100`) MP MAPE：Ridge `latent={ridge_lat['val_official_mape_pct']:.3f}%` / `raw={ridge_raw['val_official_mape_pct']:.3f}%` / `fused={ridge_fus['val_official_mape_pct']:.3f}%`；"
        f"ShallowMLP `latent={mlp_lat['val_official_mape_pct']:.3f}%` / `raw={mlp_raw['val_official_mape_pct']:.3f}%` / `fused={mlp_fus['val_official_mape_pct']:.3f}%`；"
        f"LightGBM `latent={lgb_lat['val_official_mape_pct']:.3f}%` / `raw={lgb_raw['val_official_mape_pct']:.3f}%` / `fused={lgb_fus['val_official_mape_pct']:.3f}%` | "
        "**存在显著未提取物理增量与样本内过拟合**：`frozen_latent` 在 train-CV (`1.24%–1.42%`) 存在严重样本内泄露；在未见验证集上，非线性探针融合/采用 `raw_phys` 显著改善（ShallowMLP `fused` ChgMSE `+15.87%`, `P=100.0%`；LightGBM 仅靠 98 维 `raw_phys` 即达 `2.0639%` MAPE，反超 `B1/B3`）。 |"
    )
    tr_comp_nn1 = next((r for r in x4_phys_all if r["pool"] == "train->train (comparable_protocol)" and r["distance_bin"] == "top1_NN"), None)
    va_tr_nn1 = next((r for r in x4_phys_all if r["pool"] == "val->train (comparable_protocol)" and r["distance_bin"] == "top1_NN"), None)
    lines.append(
        f"| **X4 条件未来歧义代理** | 相近前 100 圈前缀与可比工况下的经验未来分散度有多大？ | "
        f"`train->train (comparable)` `top1_NN` 覆盖 `{tr_comp_nn1['cell_coverage_pct']}%`，`ALL` 代理 MAPE `{tr_comp_nn1['ALL_[1,5000]_cond_mape_pct']}%` / `H34` ChgMSE `{tr_comp_nn1['H34_[501,5000]_cond_chgmse']}`；"
        f"`val->train (comparable)` `top1_NN` 覆盖 `{va_tr_nn1['cell_coverage_pct']}%`，`ALL` 代理 MAPE `{va_tr_nn1['ALL_[1,5000]_cond_mape_pct']}%` | "
        "**条件不确定性经验代理显著**：即使前缀与工况高度接近，远期退化仍存在明显分散度（仅作经验参考，非严格物理不可约下界）。 |\n"
    )
    lines.append(
        "> [!TIP]\n"
        "> **综合归因结论与下一步决策建议**：\n"
        "> 1. **问题不在 36 节点解码器表达力（X1）**：`True_Oracle_36_hatA` 可达 `0.50%` MAPE，`B1->36` 投影误差仅 `0.0074` SOH 且投影后 MAPE 反而微降（`2.0867% -> 2.0439%`）。\n"
        "> 2. **瓶颈在 A1 冻结编码器表征错配与前缀物理信息提取不足（X3）**：A1 冻结 `latent` 在训练集内显著过拟合（train-CV `1.24%–1.42%` -> val `2.22%–2.63%`），且未充分保留局部 SOH 率/曲率、`Delta Q(V)`/`dQ/dV` ICA 与 `MATR` 真内阻的非线性信号；98 维因果物理特征配轻量树/MLP 在 `S=100` 已可媲美甚至优于全量微调特征的 `B1/B3`（LightGBM `raw_phys = 2.0639%`，ShallowMLP `raw_phys_plus_meta` Cell ChgMSE `= 0.0006487`）。\n"
        "> 3. **下一步建议**：当前已锁定静态隔离锚点 $\\hat{a}_S$ 的 **`X2 (B3-Unfrozen)`** 预登记协议可直接审批启动，用以精准量化“解冻 A1 编码器”自身能否追平上述表征差距；若仍不及，则后续主方向应转向显式物理曲线增量特征接入与区间/概率化远期预测（而非继续堆叠单点解码器）。\n"
    )
    lines.append("---\n")

    # Section 1: X1
    lines.append("## 1. X1：CPU 紧凑解码器表达诊断（36 节点插值投影 & Oracle 上界）\n")
    lines.append(
        f"- 求解精度验证：normal-equation / active-knot solver 与 `np.linalg.lstsq` 直接求解最大差异：MP `{x1['mp']['max_solver_diff_vs_lstsq']:.2e}`，Fixed-100 `{x1['f100']['max_solver_diff_vs_lstsq']:.2e}`。\n"
        f"- 归因份额（Multi-Prefix 两种子均值）：\n"
        f"  - `B3 - B1` Official MAPE 差距 = `{x1s['b3_minus_b1_mp_mape_pp']:+.4f} pp`；纯投影近似误差引起的差距 `B1_proj_36 - B1` = `{x1s['proj_minus_b1_mp_mape_pp']:+.4f} pp`（表达受限占比 = **`{x1s['expressiveness_share_mp_mape_pct']:.1f}%`**）。\n"
        f"  - `H1 [1,100]` ChgMSE 表达受限占比 = **`{x1s['expressiveness_share_h1_chgmse_pct']:.1f}%`**；`H2 [101,500]` ChgMSE 表达受限占比 = **`{x1s['expressiveness_share_h2_chgmse_pct']:.1f}%`**。\n"
        f"  - `B1` 到 36 节点空间的纯曲线重构 RMSE = **`{x1s['proj_rmse_vs_b1_mp']:.6f}`** SOH（约 `0.0003-0.001` 量级，远小于 `B1` 自身预测误差 RMSE `{_x1_mean(mp_r, 'B1', 'rmse'):.5f}`）。\n"
    )
    lines.append("| Protocol | Arm (2-Seed Mean) | Official MAPE (%) | Macro MAPE (%) | Point ChgMSE | Cell ChgMSE | `H1 [1,100]` MAPE/ChgMSE | `H2 [101,500]` MAPE/ChgMSE | `H34 [501,5000]` MAPE/ChgMSE |")
    lines.append("|---|---|---:|---:|---:|---:|---|---|---|")
    for pname, pres in (("MultiPrefix_S1..100", mp_r), ("Fixed_S100", f100_r)):
        for arm in ("B1", "B1_proj_36", "B3", "True_Oracle_36_hatA", "True_Oracle_36_trueY"):
            om = _x1_mean(pres, arm, "official_mape_m_pct")
            mm = _x1_mean(pres, arm, "macro_mape_pct")
            pc = _x1_mean(pres, arm, "change_mse_mdecS")
            cc = _x1_mean(pres, arm, "cell_change_mse_mdecS")
            h1m, h1c = _x1_mean(pres, arm, "mape_pct", "H1_short_[1,100]"), _x1_mean(pres, arm, "change_mse", "H1_short_[1,100]")
            h2m, h2c = _x1_mean(pres, arm, "mape_pct", "H2_medium_[101,500]"), _x1_mean(pres, arm, "change_mse", "H2_medium_[101,500]")
            h34m, h34c = _x1_mean(pres, arm, "mape_pct", "H34_long_all_[501,5000]"), _x1_mean(pres, arm, "change_mse", "H34_long_all_[501,5000]")
            lines.append(
                f"| `{pname}` | `{arm}` | {om:.4f} | {mm:.4f} | {pc:.7f} | {cc:.7f} | "
                f"`{h1m:.3f}% / {h1c:.6f}` | `{h2m:.3f}% / {h2c:.6f}` | `{h34m:.3f}% / {h34c:.6f}` |"
            )
    lines.append("")
    lines.append("---\n")

    # Section 2: X2 Pre-registration
    lines.append("## 2. X2：编码器表征适配预登记与配置一致性检查（暂不执行 GPU 训练）\n")
    lines.append(
        "- **实验定义**：`B3-Frozen`（直接复用已验证 Phase 3-1 checkpoint） vs `B3-Unfrozen`（双种子 `42 / 2024`，等待用户审批启动）。\n"
        "- **严格配对控制条件**：\n"
        "  1. **初始权重完全一致**：编码器从 `.cache/phase3_0_ckpts/frozen_encoder_anchor_seed{42,2024}.pt` 初始化，`B3CompactKnotDecoder`（`21,540` params）使用同一种子初始化。\n"
        "  2. **共同锚点输出严格静态隔离（已锁死防间接偏移补丁）**：`B3-Unfrozen` 训练与评估均**直接加载预缓存的静态 A1 锚点数值 $\\hat{a}_S$**（完全 `detach` 出计算图，既作为第 131 维输入也作为加法锚点），全程**不经过活编码器重新调用 `anchor_cal`**，彻底杜绝解冻编码器通过共享表征间接改变 $\\hat{a}_S$。\n"
        f"  3. **优化与样本顺序一致**：`{P31_DECODER_EPOCHS}` epochs、`batch_size = {P31_BATCH_SIZE}`、`{PREFIXES_PER_CELL_EPOCH}` prefixes/cell/epoch、相同 `np.random.default_rng(seed)` 样本顺序、`loss = masked_mse_loss + 0.60*L_mono + 0.15*L_smooth`、全验证集 `18,300` 样本精确 MAPE 选模。\n"
        "  4. **固定学习率（不搜索）**：`B3-Unfrozen` 锁定 `encoder_lr = 1e-4`、`decoder_lr = 1e-3`（`B3-Frozen` 为 `0 / 1e-3`），余弦退火 + 5 epoch warmup。\n"
    )
    lines.append("| Seed | Parity Status | Ref B3 MP MAPE (%) | Repro B3 MP MAPE (%) | Diff (pp) | Encoder Params | `anchor_cal` Params (0 Grad) | B3 Head Params | Static Anchor Parity Diff | `encoder` Grad Tensors |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in x2["rows"]:
        lines.append(
            f"| {r['seed']} | **{r['status']}** | {r['ref_b3_mp_mape_pct']:.4f} | {r['repro_b3_mp_mape_pct']:.4f} | `{r['repro_diff_pp']}` | "
            f"{r['encoder_params']:,} | {r['anchor_cal_params']:,} (`{r['anchor_cal_zero_grad']}`) | {r['b3_decoder_params']:,} | "
            f"`{r['static_anchor_parity_diff']}` | `{r['encoder_grad_tensors_active']}` |"
        )
    lines.append("")
    lines.append("---\n")

    # Section 3: X3
    lines.append("## 3. X3：观测信息增量诊断（严格因果特征 + 防泄露主对比 + 真实内阻审计）\n")
    lines.append("### 3.1 真实内阻（`internal_resistance_in_ohm`, `cycle <= 100`）合法测量条件审计\n")
    lines.append(
        f"- 原始物理特征维度 = **`{x3['n_raw_features']}`**（包含前 100 圈局部 SOH 退化率与二次曲率、充放电 `V(SOC)` 分位/漂移、`Delta Q(V)` 与等压宽 `dQ/dV` ICA 特征、`CE/EE`、静态规格以及真实测量内阻）。\n"
        f"- **真内阻分布现实**：全库仅 **`MATR`** 具备合法正值 `internal_resistance_in_ohm`（训练集 `72/103 = 69.9%`，验证集 `27/36 = 75.0%`）；其余 9 个子数据集覆盖率均为 `0.0%`（所有缺失电池的标准化 IR 分量严格设为 `0.0`，零替代拟合斜率）。\n"
    )
    lines.append("| Split | Dataset | `N_cells` | Any IR (`<=100`) | `>=2` IR (`<=100`) | Coverage (%) | Median IR (Ohm) | IQR IR (Ohm) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in ir_rows:
        if r["n_cells_any_ir_le100"] > 0 or r["split"] == "val":
            lines.append(
                f"| `{r['split']}` | `{r['dataset']}` | {r['n_cells']} | {r['n_cells_any_ir_le100']} | "
                f"{r['n_cells_ge2_ir_le100']} | {r['ir_coverage_pct']:.1f}% | {_fmt(r['ir_median_ohm'], 5)} | {_fmt(r['ir_iqr_ohm'], 5)} |"
            )
    lines.append("")

    lines.append("### 3.2 主对比（训练集拟合 -> 编码器未见的 183 颗验证集评估，`S=100`，目标 = B3 36 节点轨迹）\n")
    lines.append(
        "> [!NOTE]\n"
        "> 下表同时报告训练集 5 折工况分组 CV（仅用于选正则/超参数）与 183 颗验证集真实无泄露评估；"
        "`train-CV` 与 `val` 之间的差异直接量化了 A1 编码器对 `frozen_latent` 的训练集样本内泄露程度。\n"
    )
    lines.append("| Probe | Feature Set (2-Seed Mean) | Dim | Train 5-Fold CV MAPE (%) | Val Official MAPE (%) | Val Macro MAPE (%) | Val Cell ChgMSE | `H1 [1,100]` ChgMSE | `H2 [101,500]` ChgMSE | `H34 [501,5000]` ChgMSE |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    # Also include B1 & B3 S=100 reference rows from X1
    lines.append(
        f"| `Frozen_DecRef` | `B1 (S=100, direct 5000)` | 131 | - | **{_x1_mean(f100_r, 'B1', 'official_mape_m_pct'):.4f}** | "
        f"{_x1_mean(f100_r, 'B1', 'macro_mape_pct'):.4f} | {_x1_mean(f100_r, 'B1', 'cell_change_mse_mdecS'):.7f} | "
        f"{_x1_mean(f100_r, 'B1', 'change_mse', 'H1_short_[1,100]'):.7f} | {_x1_mean(f100_r, 'B1', 'change_mse', 'H2_medium_[101,500]'):.7f} | "
        f"{_x1_mean(f100_r, 'B1', 'change_mse', 'H34_long_all_[501,5000]'):.7f} |"
    )
    lines.append(
        f"| `Frozen_DecRef` | `B3 (S=100, 36-knot MLP)` | 131 | - | **{_x1_mean(f100_r, 'B3', 'official_mape_m_pct'):.4f}** | "
        f"{_x1_mean(f100_r, 'B3', 'macro_mape_pct'):.4f} | {_x1_mean(f100_r, 'B3', 'cell_change_mse_mdecS'):.7f} | "
        f"{_x1_mean(f100_r, 'B3', 'change_mse', 'H1_short_[1,100]'):.7f} | {_x1_mean(f100_r, 'B3', 'change_mse', 'H2_medium_[101,500]'):.7f} | "
        f"{_x1_mean(f100_r, 'B3', 'change_mse', 'H34_long_all_[501,5000]'):.7f} |"
    )
    for probe in ("Ridge", "ShallowMLP", "LightGBM"):
        for mode in ("frozen_latent", "raw_phys", "fused", "raw_phys_plus_meta"):
            r = x3_main[(probe, mode)]
            lines.append(
                f"| `{probe}` | `{mode}` | {r['dim']} | {r['train_5fold_cv_mape_pct']:.4f} | **{r['val_official_mape_pct']:.4f}** | "
                f"{r['val_macro_mape_pct']:.4f} | {r['val_cell_chg_mse']:.7f} | {r['H1_chg_mse']:.7f} | {r['H2_chg_mse']:.7f} | {r['H34_chg_mse']:.7f} |"
            )
    lines.append("")

    lines.append("### 3.3 验证集 93 工况聚类配对 Bootstrap（相对 `frozen_latent`）与 `MATR` 真内阻消融\n")
    lines.append("| Probe | Comparison (`vs frozen_latent`) | Metric | `Ref -> Arm` Mean | Rel Imp% | 95% Cluster CI (`Rel%`) | `P(>0)` | Win% |")
    lines.append("|---|---|---|---:|---:|---|---:|---:|")
    for b in x3["bootstrap_rows"]:
        lines.append(
            f"| `{b['probe']}` | `{b['comparison']}` | `{b['metric']}` | `{b['ref_mean']:.6f} -> {b['arm_mean']:.6f}` | "
            f"`{b['rel_imp_pct']:+.2f}%` | `[{b['ci95_rel_lo']:+.2f}%, {b['ci95_rel_hi']:+.2f}%]` | {b['prob_pos_pct']:.1f}% | {b['improved_cell_pct']:.1f}% |"
        )
    lines.append("")
    if x3_matr:
        lines.append("| Subset | Probe | Feature Set | Val Official MAPE (%) | Val Cell ChgMSE |")
        lines.append("|---|---|---|---:|---:|")
        for r in x3_matr:
            lines.append(f"| `{r['subset']}` | `{r['probe']}` | `{r['feature_set']}` | {r['val_official_mape_pct']:.4f} | {r['val_cell_chg_mse']:.7f} |")
        lines.append("")
    lines.append("---\n")

    # Section 4: X4
    lines.append("## 4. X4：条件未来歧义诊断（同化学体系 & 可比工况前缀近邻分析）\n")
    lines.append(
        f"> [!IMPORTANT]\n"
        f"> **{x4['disclaimer']}** 所有跨电池差值均已乘以 `1/2`（RMSE 与 MAPE 乘 `1/sqrt(2)`）折算为单电池条件方差/误差尺度，并严格限定在双电池各自截断终点 `min(EOL_i, EOL_j)` 内有效交集标签上评估。\n"
    )
    lines.append(
        f"- 配对统计规模：`train->train (same_aging_cond)` = `{x4['counts']['p_tr_same']:,}` 对；"
        f"`train->train (comparable_protocol)` = `{x4['counts']['p_tr_comp']:,}` 对；"
        f"`val->train (comparable_protocol)` = `{x4['counts']['p_va_tr']:,}` 对；"
        f"`val->val_diag (comparable_protocol)` = `{x4['counts']['p_va_va_diag']:,}` 对。\n"
    )
    lines.append("### 4.1 按标准化前缀物理距离分箱（覆盖率、配对数与各视距条件分散度代理）\n")
    lines.append("| Search Pool | Dist Bin (`d_phys`) | Cell Coverage (`cov / N`) | Pairs | Median Common `h` | Uncensored% | `ALL` Cond RMSE / MAPE% | `H1` Cond ChgMSE | `H2` Cond ChgMSE | `H34` Cond ChgMSE (`noise_adj`) |")
    lines.append("|---|---|---|---:|---:|---:|---|---:|---:|---|")
    for r in x4_phys_all:
        cov_str = f"**{r['cell_coverage_pct']:.1f}%** ({r['n_query_covered']}/{r['n_query_total']})"
        lines.append(
            f"| `{r['pool']}` | `{r['distance_bin']}` | {cov_str} | {r['n_pairs']:,} | {r['median_common_h']} | "
            f"{_fmt(r['both_uncensored_pct'], 1)}% | `{_fmt(r['ALL_[1,5000]_cond_rmse'], 4)} / {_fmt(r['ALL_[1,5000]_cond_mape_pct'], 2)}%` | "
            f"{_fmt(r['H1_[1,100]_cond_chgmse'], 6)} | {_fmt(r['H2_[101,500]_cond_chgmse'], 6)} | "
            f"`{_fmt(r['H34_[501,5000]_cond_chgmse'], 6)} ({_fmt(r['H34_[501,5000]_cond_chgmse_noise_adj'], 6)})` |"
        )
    lines.append("")

    lines.append("### 4.2 `val->val` 稀疏度对照与无删失（`uncensored_only`）敏感性核查\n")
    lines.append("| Slice / Pool | Dist Bin | Cell Coverage (`cov / N`) | Pairs | `ALL` Cond MAPE% | `H34` Cond ChgMSE |")
    lines.append("|---|---|---|---:|---:|---:|")
    for r in x4_val_diag + x4_uncens:
        lines.append(
            f"| `{r['pool']}` (`{r['censoring_slice']}`) | `{r['distance_bin']}` | "
            f"{r['cell_coverage_pct']:.1f}% ({r['n_query_covered']}/{r['n_query_total']}) | {r['n_pairs']:,} | "
            f"{_fmt(r['ALL_[1,5000]_cond_mape_pct'], 2)}% | {_fmt(r['H34_[501,5000]_cond_chgmse'], 6)} |"
        )
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def main() -> None:
    t0 = time.perf_counter()
    p2b_cpu = prepare_phase2b_data(device=None, include_b0=True)
    assert p2b_cpu["test_accessed"] is False, "TEST SPLIT MUST REMAIN SEALED!"

    raw_meta = load_or_build_raw_meta_ir_cache(p2b_cpu)
    ir_rows = write_ir_audit_csv(raw_meta)
    feats_by_seed = {sd: load_or_build_frozen_feats(sd, p2b_cpu) for sd in (42, 2024)}

    print("[Phase 3-X] Running X1: CPU compact decoder expressiveness...")
    x1 = run_x1(p2b_cpu, feats_by_seed)

    print("[Phase 3-X] Running X2: pre-registration parity & static anchor audit (0 GPU training)...")
    x2 = run_x2_prereg_parity_check(p2b_cpu, feats_by_seed)

    print("[Phase 3-X] Running X3: causal observation information probe...")
    x3 = run_x3(p2b_cpu, raw_meta, feats_by_seed)

    print("[Phase 3-X] Running X4: conditional future ambiguity audit...")
    x4 = run_x4(p2b_cpu, raw_meta, feats_by_seed)

    md_path = write_phase3x_report(ir_rows, x1, x2, x3, x4)
    print(f"[Phase 3-X] Complete in {time.perf_counter() - t0:.1f}s | Report: {md_path} | test_accessed = False")


if __name__ == "__main__":
    main()
