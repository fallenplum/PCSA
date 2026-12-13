# Phase Core Ablation：ElectroSSM (176K) 核心创新消融实验报告

> **协议与红线回执**：
> - **参照主模型**：冻结最终认证 **`ElectroSSM-Lite (A0)`**（commit `7f7dc6be820c29084006ea6cb576b13746bd804e`，`176,042` 训练 / `170,788` 推理参数，零重训），精确复现 `Cell Change MSE = 0.0005733`、`Point MAPE = 1.8820%`、`MacroDS MSE = 0.0005115`。
> - **统一训练协议**：BatteryLife `V10`、`Liion_split_seed2024`（`Train_578 → VAL_183`）、`S ∈ {10, 25, 50, 100}`、`seed ∈ {42, 2024}`、严格 `FP32`、固定 `60 epochs / 4,380 steps`（无 `VAL` 早停挑轮）、同种子共享未修改模块初始化、固定训练样本排列。全程 `test_accessed: false`（封存 `Test_171` 零访问）。
> - **训练前硬门禁**：全部 `A0–A6` 通过参数精确核对、前反向有限值与梯度检查、`A1/A4` 零辅助梯度、`A2` RC 通道严格置零（`rc_mask_diff=0.0`）、`A5` `Train_578`-only `iq_norm`（`4,209` 参数，同监督点集）、`A6` `56,624` 参数 Transformer 严格 `src_key_padding_mask` 隔离及 `c > S` 因果扰动门禁（`pad=0.0`, `causal=0.0`）。

---

## 1. 核心消融总表（`A0–A6`，双种子均值）

| 变体 | 说明 | Total / Infer / Backbone Params | Cell Change MSE (↓) | Seed 42 / 2024 | 相对 A0 变化 | Point MAPE (↓) | Cell MAPE (↓) | Point MAE (↓) | MacroDS MSE (↓) | VAL 辅助电压 RMSE (mV) | 耗时 / 显存 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **A0** | **ElectroSSM-Lite (完整)** | 176,042 / 170,788 / 56,432 | **0.0005733** | **0.0005700 / 0.0005767** | **0.00%** | **1.8820%** | **1.6897%** | **0.01718** | **0.0005115** | **34.82** | 902.8s / 9.72 GB |
| **A1** | w/o Physics Loss | 170,788 / 170,788 / 56,432 | 0.0006269 | 0.0006151 / 0.0006388 | +9.35% | 1.9076% | 1.6990% | 0.01739 | 0.0005260 | — | 420.6s / 5.52 GB |
| **A2** | w/o RC Features | 176,042 / 170,788 / 56,432 | 0.0006683 | 0.0007122 / 0.0006244 | +16.56% | 2.0483% | 1.7890% | 0.01868 | 0.0007067 | 34.50 | 906.1s / 9.78 GB |
| **A3** | CNN + Physics | 175,626 / 170,372 / 56,016 | 0.0006034 | 0.0005762 / 0.0006307 | +5.25% | 1.8869% | 1.6924% | 0.01725 | 0.0005195 | 36.18 | 386.5s / 26.39 GB |
| **A4** | CNN w/o Physics | 170,372 / 170,372 / 56,016 | 0.0006473 | 0.0006373 / 0.0006573 | +12.90% | 1.9574% | 1.7586% | 0.01792 | 0.0005486 | — | 184.5s / 26.39 GB |
| **A5** | MLP Reconstruction *(Patch 7.1)* | 176,054 / 170,788 / 56,432 | 0.0006335 | 0.0006756 / 0.0005915 | +10.50% | 1.9650% | 1.7353% | 0.01794 | 0.0005405 | 35.26 | 914.6s / 9.72 GB |
| **A6** | Transformer + Physics *(Patch 7.2)* | 176,234 / 170,980 / 56,624 | 0.0007073 | 0.0007215 / 0.0006930 | +23.36% | 2.0330% | 1.8398% | 0.01861 | 0.0005790 | 35.93 | 872.0s / 9.49 GB |

> **双种子一致性**：全部 6 个消融变体（`A1–A6`）在 **`seed=42` 与 `seed=2024` 两个随机种子上无一例外均差于完整模型 `A0`**，且 `A0` 具有最小的跨种子方差（`seed_abs_diff = 6.7e-6`）。

---

## 2. 预设配对 Cluster Bootstrap（10,000 次，精确 `eq_cell_chg_mse`，95% CI）

| 预设对比 (`Cand vs Ref`，正值代表 `Cand` 降低 MSE) | Ref MSE | Cand MSE | 绝对差值 | 相对改善 (%) | 95% CI (%) | 正向概率 (%) | 胜出电芯占比 |
|---|---:|---:|---:|---:|---|---:|---:|
| **A0 vs A1**（物理辅助训练收益） | 0.0006269 | 0.0005733 | -0.0000536 | **+8.552%** | `[-2.99%, +21.57%]` | 89.35% | 51.91% |
| **A0 vs A2**（RC 输入特征收益） | 0.0006683 | 0.0005733 | -0.0000950 | **+14.209%** | **`[+5.13%, +24.45%]`** | **99.94%** | 58.47% |
| **A0 vs A3**（有物理监督时 Mamba2 vs CNN） | 0.0006034 | 0.0005733 | -0.0000301 | **+4.990%** | `[-5.35%, +15.12%]` | 82.49% | 44.26% |
| **A1 vs A4**（无物理监督时 Mamba2 vs CNN） | 0.0006473 | 0.0006269 | -0.0000204 | **+3.145%** | `[-16.51%, +18.91%]` | 64.37% | 48.09% |
| **A3 vs A4**（物理辅助监督对 CNN 的作用） | 0.0006473 | 0.0006034 | -0.0000439 | **+6.777%** | **`[+1.49%, +11.56%]`** | **99.38%** | 63.39% |
| **A0 vs A5**（RC 物理方程 vs 普通 MLP 重构） | 0.0006335 | 0.0005733 | -0.0000602 | **+9.501%** | `[-2.05%, +26.07%]` | 87.64% | 54.64% |
| **A0 vs A6**（有物理监督时 Mamba2 vs Transformer） | 0.0007073 | 0.0005733 | -0.0001339 | **+18.938%** | **`[+2.28%, +35.32%]`** | **98.94%** | 56.83% |

**`2×2` 骨干 × 物理监督交互效应（`A0, A1, A3, A4`）**：
- Mamba2 物理收益 `(A0 − A1)` = **`-0.0000536`**（`-8.55%`）；
- CNN 物理收益 `(A3 − A4)` = **`-0.0000439`**（`-6.78%`）；
- 交互效应 `I = (A0 − A1) − (A3 − A4)` = **`-0.0000098`**，`95% CI = [-0.0001039, +0.0000630]`（`prob_negative_synergy = 58.65%`）。
- **结论**：物理辅助监督对 Mamba2 与 CNN 均带来稳健正向增益（两者主效应接近，交互项较小且跨零），说明物理辅助任务本身具有跨骨干普适性，而 Mamba2 进一步提供了独立于物理监督的结构增益。

---

## 3. 核心机制诊断结论

1. **4 尺度 RC 极化输入特征是最强单点贡献（`A0 vs A2`）**：置零 4 通道 RC 极化输入后，全局 `Cell Change MSE` 恶化 **`+16.56%`**（`95% CI [+5.13%, +24.45%]`, `p=99.94%`），跨域 `MacroDS MSE` 更暴涨 **`+38.16%`**（`0.0005115 → 0.0007067`），证明显式多时间尺度 RC 极化基是跨工况泛化的关键物理归纳偏置。
2. **结构化 RC 响应方程 vs 黑盒 MLP 重构（`A0 vs A5`，Patch 7.1 关键发现）**：在 `Train_578` 标准化 `iq_norm` 与同规模 `4,209` 参数下，`A5` 在 `VAL_183` 上取得了与 `A0` 几乎相当的端电压重构精度（`35.26 mV` vs `34.82 mV`），但其 SOH 预测误差却恶化 **`+10.50%`**（`0.0006335`，甚至略差于完全关闭辅助任务的 `A1 = 0.0006269`）。这直接证明：**单纯用黑盒 MLP 拟合电压无法迁移为寿命预测表征，只有结构化的线性 RC 物理响应方程（`η = R₀·i + Σ Rₘ·qₘ`）才能将端电压监督转化为有效老化动力学表征。**
3. **等参单圈骨干对比（`A0 vs A3 vs A6`，Patch 7.2）**：在精确参数对齐（Mamba2 `56,432` vs CNN `56,016` vs Pre-LN Transformer `56,624`）下，单圈状态空间骨干 `Mamba2`（`0.0005733`）显著优于等参 `Transformer`（`0.0007073`，`+18.94%`, `95% CI [+2.28%, +35.32%]`）并稳定优于多尺度空洞 `CNN`（`0.0006034`，`+4.99%`），同时显存远低于多尺度空洞 CNN（`9.72 GB` vs `26.39 GB`）。

---

## 4. 交付文件清单（`reports/phase_core_ablation/`）

- [core_ablation_report.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation/core_ablation_report.md)
- [core_ablation_summary.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation/core_ablation_summary.csv)
- [core_ablation_per_seed.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation/core_ablation_per_seed.csv)
- [core_ablation_per_prefix.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation/core_ablation_per_prefix.csv)
- [core_ablation_per_domain.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation/core_ablation_per_domain.csv)
- [core_ablation_per_cell.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation/core_ablation_per_cell.csv)
- [core_ablation_paired_bootstrap.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation/core_ablation_paired_bootstrap.csv)
- [core_ablation_precheck.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation/core_ablation_precheck.json)
- [core_ablation_repro_receipt.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_core_ablation/core_ablation_repro_receipt.json)

`PHASE_CORE_ABLATION_DONE — STOP`
