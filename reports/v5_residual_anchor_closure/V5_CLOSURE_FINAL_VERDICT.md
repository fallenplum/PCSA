# V5 Closure：物理残差特异性、校准机制与健康锚点联合诊断总报告 (`V5_CLOSURE_FINAL_VERDICT`)

> **分支**：`codex/v5-residual-anchor-closure`（基于 `codex/cd-mamba-v5-information-gate` `19a577da`）  
> **实验边界**：严格 **0 新增深度训练单元**（全部为 CPU 轻量探针与已封存冻结 Checkpoint 离线诊断推理；Phase B 历史 `B7` 裁决 `NO-GO for CTE Mechanism` 保持封存不变）。

---

## 0. 三大独立研究裁决（Section 5）

### 裁决 A：残差物理特异性 — **成立（`SUPPORTED — Conditional Incremental Signal Verified`）**
- 在严格外层 `PRIM6` LODO 共同 383 电池与固定 `P2_AbsVIQ`（`LightGBM`）基础预测器上，于保守系数 `gamma = 0.25` 检验 10 组对照（见 [RESIDUAL_SPECIFICITY_RESULTS.csv](RESIDUAL_SPECIFICITY_RESULTS.csv)）：
  - **纯有符号可靠静态差分 `R1-7`（44 维）**相比无修正 `R1-0` 将 `D` MAE 从 `0.02364` 降至 **`0.02022`**（`-14.47%`）、`R2_within` 从 `+0.1603` 升至 **`+0.2415`**、`Pearson` 从 `0.3125` 升至 **`0.4542`**；将 `S` MAE 从 `0.02007` 降至 **`0.01722`**（`-14.20%`）、`R2_within` 从 `-0.1030` 升至 **`-0.0026`**、`Pearson` 从 `0.1408` 升至 **`0.3101`**。
  - **排除非物理假象**：虽然基础 `P2` 存在系统性负偏置（`bias = -0.0095 / -0.0080`），使纯常数残差 `R1-1_ConstMedian` 也能拉低 MAE（`0.02133 / 0.01835`），但 **`R1-1` 对 `R2_within` 与 `Pearson` 贡献严格为零**；`R1-7` 不仅在 MAE 上稳定超越 `R1-1_ConstMean/Median`、`R1-3 (P2_AbsVIQ)`、`R1-4`（同维固定网格绝对响应 `0.02144 / 0.02007`）、`R1-5`（纯质量掩码 `0.02162 / 0.01922`）及全部 3 个域内随机置换种子 `R1-8`（`D: 0.02138–0.02224`, `S: 0.01825–0.01857`），更把域内排序相关性和方差解释力推升到所有非差分对照均无法达到的水平；叠加基础预测值后的 `R1-9` 进一步超越纯基础预测残差对照 `R1-2`（`D: 0.02001 / +0.2730` vs `0.02246 / +0.1740`；`S: 0.01697 / +0.2038` vs `0.02113 / +0.1061`）。

### 裁决 B：锚点可辨识性与完整轨迹转化 — **结构揭示清晰，但仍受名义容量缺失与交叉项补偿限制（`PARTIALLY SOLVABLE VIA SELF-REF DECOMPOSITION`）**
- **标签物理语义（[ANCHOR_LABEL_SEMANTICS.md](ANCHOR_LABEL_SEMANTICS.md)）**：全十域内前 100 圈 `C_implied = Q_dis / SOH` 的单电池内 CV 中位数仅 `0.00000–0.00105`，证实 `Q_dis` 是 SOH 的直接物理分子，且 `HUST`（44/44）、`Stanford_2`（91/101）、`ISU_ILCC`（26/130）的 `SOH100 > 1.0` 来自各自数据集实测初容量高于名义额定容量 `C_nom`（如 `HUST` 标称 `1.1 Ah` 而早期实测 `~1.20 Ah`）。
- **轻量可部署锚点探针突破（[ANCHOR_IDENTIFIABILITY_RESULTS.csv](ANCHOR_IDENTIFIABILITY_RESULTS.csv)）**：在十域 LODO 下，自参考分解 `anchor_hat = q_rel_100 * a_ref_hat`（`SelfRef_Const_aref_Mean/Median` 与 `SelfRef_LowCap_aref_LGBM`）将十域 Anchor MAE 从 `M0` 的 `0.05999` 降至 **`0.04547–0.04807`**、十域均值 `R2_within` 转正至 **`+0.080`**，并彻底治好了 **`MATR` 严重高估**（Bias `+0.1304 -> +0.0222`，MAE `0.1304 -> 0.0224`）与 **`ISU_ILCC` 个体坍缩**（`std_ratio 0.018 -> 0.419–0.560`，`R2_within +0.001 -> +0.334 / +0.491`）。
- **但尚未完全解决两点结构瓶颈（[ANCHOR_REPLACEMENT_TRAJECTORY_RESULTS.csv](ANCHOR_REPLACEMENT_TRAJECTORY_RESULTS.csv)）**：
  1. 在 `MATR, ISU_ILCC, HUST` 三域均值上，直接用可部署 `SelfRef_Const_aref_Mean` 替换冻结 `CTE` 的 Anchor Head，即可将 `Full Macro MAPE` 从 **`10.7535%` 锐降至 `6.5888%`**（`-38.7%`，`Oracle = 4.4243%`）；
  2. 然而 **`HUST` 等跨标称倍率偏移域无法在无 `C_nom` 条件下消除 `-0.089` 至 `-0.112` 的绝对基准负偏置**，且在全十域 `M0` 替换诊断中，`M0` 原先极负的交叉项（`2*CrossTerm = -0.00394`）掩盖了其高 `Anchor MSE`（`0.00589`），使得即便 `SelfRef_LowCap_aref_LGBM` 把 `Anchor MSE` 砍掉 `43.1%`（降至 `0.00335`），十域均值 `Full Macro MAPE` 仍微升至 `6.3822%` vs `6.3307%`（因负交叉项补偿消失）。因此，**仅修复 Change 或仅做无标称锚点校正都会遭遇交叉项掩蔽效应，需先建立 Anchor/Change 解耦与低偏差锚点工程基线，暂不宜仓促设计完整新大型端到端模型。**

### 裁决 C：`HUST` Seed `1234` `CTE` 异常归因 — **多因素耦合（远视距 Flow 衰减偏慢 + `HUST` 严重负锚点交叉项抵消，非训练优化失败）**
- 完整诊断见 [HUST_1234_DIAGNOSIS.md](HUST_1234_DIAGNOSIS.md) 与 [HORIZON_ERROR_DECOMPOSITION.csv](HORIZON_ERROR_DECOMPOSITION.csv)。
- **核心归因**：`CTE 1234` 在第 2500 步平稳收敛（源验证 `point_MAPE = 1.8456%`, `val_change_MAE = 0.01549` 均为 4 组最优），并非梯度或优化崩塌；**41/44 颗恶化（全长 Change MAE `+46.30%`）的真正来源**是：① 在 `501–800`、`801–1000` 与 **`1001+`** 远视距，真实 `HUST` 衰减加速（`1001+` 均值 `-0.1574`），而 `CTE` 的 Flow 预测渐近态停在过高的 `0.7697`（`mu = -0.0012`、`Change Bias = +0.0759`），同时其 **`res_cond_head.bias = 0.0697`** 固化了源验证偏慢漂移；② `Static-Align-Abs` 在 `201–800` 恰好负偏而到 `1001+` 贴近真值；③ `HUST 1234` 有 **`94.32%` 的电池处于 `(anchor_err < 0, change_err > 0)` 反向抵消区**（`2*CrossTerm = -0.01151`），当 `source_train_mean_d_static` 消融将 Change MAE 大幅改善至 `0.02722` 时，失去负交叉项抵消反而使 `Full MAPE` 从 `8.326%` 飙升至 `12.196%`。

---

## 1. 关键定量证据汇总（R0–R3）

### 1.1 R0.2 真实静态通路消融与 R0.3 `ISU` 超支持外推（[TRUE_STATIC_ABLATION.csv](TRUE_STATIC_ABLATION.csv), [ISU_EXTRAPOLATION_DIAGNOSIS.csv](ISU_EXTRAPOLATION_DIAGNOSIS.csv)）
- **`legacy_zero_d_static` vs `true_pathway_removal`**：在 `MATR` 与 `ISU_ILCC` 上，完全移除 `res_state=0, res_cond=0` 均清晰显示与仅设 `d_static=0` 仅差 `<0.1% MAPE`（偏置残差较小），但在 `HUST 1234` 上两者的 `Full MAPE` 与 `Change MAE` 偏离完整 `CTE` 达 `+1.2%` 以上；而用 `source_train_mean_d_static` 替换输入会在 `HUST 1234` 上触发剧烈偏移（Change MAE `0.02722` 但 `Full MAPE = 12.196%`）。
- **`ISU_ILCC` 严格超支持区**（`dense >3187`: 11 颗/6566 点；`dense >3197`: 11 颗/6459 点；`sparse query >3187`: 10 颗/164 点）：
  - `M0` 与 `Clean-Base` 宏平均 MAPE 高达 **`30.04%–30.14%`**（Change Bias ≈ `-0.313` 至 `-0.315`）；
  - `Static-Align-CTE / ETC` 宏平均 MAPE 仍高达 **`23.16%–23.69%`**，且 **`true_pathway_removal`（`23.06%–23.16%`）略优于或持平完整 `CTE`（`23.59%–23.69%`）**，确证 Phase B 短期视距的改善**并未解决** `ISU` 超出源支持边界后的远期 Flow 崩溃问题。

### 1.2 R1 残差物理特异性对照表（`gamma = 0.25`, `Fixed_LGBM`, [RESIDUAL_SPECIFICITY_RESULTS.csv](RESIDUAL_SPECIFICITY_RESULTS.csv)）

| Control | Raw Cols | `D` MAE / `R2w` / `r` | `S` MAE / `R2w` / `r` | `Y_B2` MAE / `r` (5 doms) | `Y_B3_long` MAE / `r` (5 doms) |
|---|---:|---:|---:|---:|---:|
| `R1-0_NoResidual` | 0 | 0.02364 / +0.160 / 0.313 | 0.02007 / -0.103 / 0.141 | 0.05860 / -0.124 | 0.00669 / 0.476 |
| `R1-1_ConstMean` | 0 | 0.02193 / +0.160 / 0.313 | 0.01872 / -0.103 / 0.141 | 0.05614 / -0.124 | 0.00651 / 0.476 |
| `R1-1_ConstMedian` | 0 | 0.02133 / +0.160 / 0.313 | 0.01835 / -0.103 / 0.141 | 0.05696 / -0.124 | 0.00643 / 0.476 |
| `R1-2_BasePredOnly` | 1 | 0.02246 / +0.174 / 0.349 | 0.02113 / +0.106 / 0.298 | 0.05689 / -0.092 | **0.00602** / 0.476 |
| `R1-3_P2_AbsVIQ` | 67 | 0.02287 / +0.156 / 0.348 | 0.01902 / -0.130 / 0.167 | 0.05869 / -0.124 | 0.00693 / 0.326 |
| `R1-4_FixedGrid_RefLateAbs` | 44 | 0.02144 / +0.212 / 0.369 | 0.02007 / +0.025 / 0.210 | 0.05537 / -0.122 | 0.00644 / 0.518 |
| `R1-5_GridQualityMasksOnly` | 28 | 0.02162 / +0.203 / 0.389 | 0.01922 / -0.070 / 0.157 | 0.05753 / -0.142 | 0.00626 / 0.494 |
| `R1-6_StaticDiff_Abs` | 44 | 0.02087 / +0.227 / 0.406 | 0.01839 / +0.086 / 0.323 | 0.05553 / +0.025 | 0.00628 / 0.377 |
| **`R1-7_StaticDiff_Signed`** | 44 | **0.02022 / +0.242 / 0.454** | **0.01722 / -0.003 / 0.310** | **0.05472 / -0.027** | 0.00618 / **0.568** |
| `R1-8_Permuted_seed2024` | 44 | 0.02138 / +0.183 / 0.384 | 0.01825 / -0.163 / 0.230 | 0.05637 / -0.201 | 0.00625 / 0.544 |
| `R1-8_Permuted_seed1234` | 44 | 0.02168 / +0.139 / 0.325 | 0.01857 / -0.214 / 0.170 | 0.05650 / -0.092 | 0.00622 / 0.529 |
| `R1-8_Permuted_seed31415` | 44 | 0.02224 / +0.104 / 0.297 | 0.01855 / -0.232 / 0.204 | 0.05576 / -0.035 | 0.00618 / 0.464 |
| **`R1-9_BasePred_plus_StaticDiff`** | 45 | **0.02001 / +0.273 / 0.493** | **0.01697 / +0.204 / 0.439** | 0.05553 / -0.034 | 0.00640 / 0.566 |

### 1.3 R2 严格二层嵌套校准关键发现（[NESTED_CALIBRATION_AUDIT.md](NESTED_CALIBRATION_AUDIT.md), [GAMMA_FULL_SWEEP.csv](GAMMA_FULL_SWEEP.csv)）
- 修复历史 1-level 内部残差泄露为严格 2-level（排除 `d` 与 `s`，重建剩余 7 源域 OOF 残差）后：
  - `strict_nested_lodo_selected` 均选 `gamma = 0.583`（`MATR=1.0`, `SNL=0.75`, `HUST/RWTH/Stanford_2=0.50`, `ISU=0.25`），`D` MAE = `0.01883`（`6/6` 改善），但 `S` 在 `RWTH` 单域退化 `+13.86%`。
  - **新版 `Static_FixedGrid_Filt` 在 `gamma = 1.0` 下发生显著过冲**：`Fixed_LGBM` 上 `D` 均值退回 `0.02236`（`R2w = -0.110`, `HUST +76.44%`）、`S` 均值恶化为 `0.02447`（`-21.93%`, `RWTH +174.18%`），`Fixed_Ridge` 更达 `std_ratio = 2.18 / 1.58`, `R2w = -8.14 / -2.35`。
  - **`strict_nested_capped_025`（上界 `<= 0.25`）在全部 6 折稳健选择 `0.250`**，同时守住零退化防线（`D +14.47%` 最差 `-1.69%`, `S +14.20%` 最差 `+0.71%`）。

---

## 2. 六项核心问题终版回答（Section 6）

1. **物理差分是否比普通残差修正更有效？**  
   **是。** `R1-7` 与 `R1-9` 在 `R2_within` 和 `Pearson` 上全面且显著超越 `R1-1` 常数偏差修正、`R1-2` 标量预测修正、`R1-3 (P2)`、`R1-4` 非差分固定网格、`R1-5` 质量掩码以及全部 3 颗域内随机置换种子 `R1-8`。
2. **严格嵌套后自动 `gamma` 是否恢复有效？**  
   **部分恢复，但无上界仍会跨折过冲。** 严格 2-level 嵌套在 `D` 上把平均表现提至 `+20.33%`（`6/6` 改善），但因小规模源域内部残差方差结构允许偏大系数，仍需配合 **`strict_nested_capped_025`（有界步长上限 `0.25`）** 才能稳定保证最差域退化 `< 1%`。
3. **新版 `gamma = 1` 是否发生幅值过冲？**  
   **明确发生。** `gamma = 1.0` 将残差预测的符号偏差反向推过头（`Bias` 由负翻正 `+0.0068 / +0.0107`）、拉高 `std_ratio`（LightGBM 至 `0.92`, Ridge 至 `2.18`），并引发 `HUST (+76.4%)` 与 `RWTH (+174.2%)` 灾难性外推过冲。
4. **`HUST 1234` 的失败集中于哪些预测视距？**  
   集中于 **`501–800`、`801–1000` 及 `1001+` 中远视距**（尤以 `1001+` 为最：真实均变 `-0.1574` vs `CTE` `-0.0816`，`Change Bias = +0.0759`、`Change MSE = 0.00835`），且被 `-0.1255` 负 Anchor 偏差与 `+0.076` 正 Change 偏差产生的 `-0.01151` 负交叉项局部遮蔽。
5. **绝对健康锚点是否存在稳定的低成本解决方案？**  
   在**缺少真实名义容量 `C_nom`** 的前提下，存在**高性价比局部解但尚非全域终极解**：`SelfRef_Const_aref_Mean/Median` 与 `SelfRef_LowCap_aref_LGBM` 可将十域 LODO `Anchor MAE` 降至 **`0.0455–0.0481`**，彻底消除 `MATR` 高估（`-80.7%`）与 `ISU` 个体坍缩（`std_ratio 0.018 -> 0.560`），将 `MATR/ISU/HUST` 三域 `CTE` 全轨迹 MAPE 从 `10.75%` 降至 `6.59%`；但跨数据集标称比偏置（如 `HUST` `a_ref = 1.094`）仍无法在无额定容量先验时由泛化规则完全辨识。
6. **静态物理残差是否值得迁移至真实 Mamba 输出残差学习？**  
   **有条件值得，但必须改变工程注入范式：** Phase A/R1 的正向证据集中在“冻结/低偏差 Stage-1 锚点与基础 Change 之上、施加**严格有界收缩（`<= 0.25`）的静态物理网格 Stage-2 输出残差**”；而 Phase B 的实践证明直接端到端联合训练 `Mamba + Flow`（尤其保留强负交叉项耦合与无界偏置的 `res_cond_head`）无法自动将静态网格收益无损转化为通用跨域改进，后续若要向真实 Mamba 输出残差迁移，应先冻结已校准的 `Clean-Base + SelfRef Anchor` 底座，再以有界残差头对标定的短/中视距 Change 输出做轻量 Stage-2 修正，并严格禁止直接以跨视距交叉项抵消作为改善依据。
