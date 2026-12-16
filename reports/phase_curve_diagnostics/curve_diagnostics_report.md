# Phase Curve-Diagnostics：零重训训练/验证误差核查、早期退化分层与真实退化曲线分桶诊断报告

> **三大核心问题直接裁决（零重训、100% 冻结权重取证）**：
> 1. **`A0` 在非 `Stanford_2` 六域落后 `G7` 是否源于真实过拟合？** —— **铁证确认：是！** 在非 `Stanford_2` 6 域上，`A0` 的训练误差比 `G7` 低 **19.8%**（`203.58` vs `253.79 ×10⁻⁶`），但验证误差反超 `G7`（`562.86` vs `527.62 ×10⁻⁶`），泛化倍率 `Val/Train` 达 **`2.765×` vs `2.079×`**，且 **6/6 个常规域逐一全部如此**；相反，在 `Stanford_2` 上，`G7` 连**训练集都严重欠拟合**（`G7 Train = 645.21` vs `A0 Train = 393.74 ×10⁻⁶`，高出 `+63.9%`！），导致验证集崩溃至 `1040.25`。
> 2. **Mamba2 的优势是普适的“早期弱退化”规律，还是 `Stanford_2` 特有工况现象？** —— **明确裁决：是 `Stanford_2` 特有规律，而非跨所有域普适的“弱早期退化”规律！** 剔除 `Stanford_2` 后，在非 `Stanford_2` 6 域早期退化最弱的 `T1` 三分位（47 芯，中位 `|ΔSOH| = 0.328%`）上，**`G7` 依然以 `427.51` 显著优于 `A0` 的 `490.21`（`-12.79%`，`A0` 仅胜 `1/5` 种子，Fixed 95% CI `[-19.98%, -1.10%]`）**；在 `ISU_ILCC / MATR / Tongji` 的单域最弱 `T1` 分层内，`G7` 也全部 `5/5` 完胜 `A0`；唯独在 `Stanford_2` 内部，`A0` 在弱/中/强全部三个三分位（T1/T2/T3）均大幅领先 `G7`（`+35.4% / +42.1% / +58.8%`）。
> 3. **论文 Case Study 与 Failure Analysis 的最优素材组合**：见第 5 节，已由 5 张 300-DPI 分桶实曲线图与全量 183 芯病理清单给出直接可用的电芯编号与曲线现象证据。

---

## 1. 审计纪律与冻结权重一致性验证

- **严格零重训、零改模型、绝对封存 `Test_171`**：`zero_retraining: true`、`test_accessed: false`（详见 [`curve_diagnostics_receipt.json`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/curve_diagnostics_receipt.json)）。
- **25/25 份历史冻结权重精确复现验证**：`A0, G7, G2, G3, A8` 各 5 种子（`{7, 42, 123, 2024, 3407}`）加载 `.pt` 权重并以 `model.eval() + torch.no_grad()` 对 `VAL_183` 重算预测，与历史已落盘 `.npz` 预测逐元素比对，**全部 25 份 checkpoint 均满足 `frozen_val_parity_max_diff = 0.0`**。
- **训练预算与选模机制核查**：核对全部 25 份训练日志，5 组模型全部采用严格固定 `60 epochs / 4,380 steps` Cosine 退火调度（`fixed_eval_epoch = 60`、`early_stopping_used = False`），无任何基于验证集的早停选模操作。

---

## 2. 模块 1：训练/验证误差缺口与过拟合/欠拟合归因（[`m1_train_val_gap.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/m1_train_val_gap.csv)）

所有 5 组模型均以完全相同的冻结 `eval()` 模式、相同的 4 前缀（`S ∈ {10, 25, 50, 100}`）及相同的认证评估器（`eq_cell_chg_mse ×10⁻⁶`）在 `Train_578`（以及与验证集同源的 7 个公共域 `498` 颗训练电芯）与 `VAL_183` 上进行严格同口径对比：

### 2.1 宏观汇总对比（5 种子均值 ± SD，`×10⁻⁶`）

| 评估范围（训练芯 / 验证芯） | 模型 | Train MSE | Val MSE | Gap (`Val - Train`) | Ratio (`Val / Train`) | 机制诊断 |
|---|---|---:|---:|---:|---:|---|
| **ALL_7_COMMON_DOMAINS**<br>（498 / 183） | **A0** (Mamba+RC) | 242.15 ± 20.70 | **599.44 ± 48.15** | +357.29 | 2.476× | 强拟合能力 + 常规域偏过拟合 |
| | **G7** (MLP+RC) | 333.17 ± 13.23 | 642.47 ± 17.38 | +309.30 | 1.928× | 受 `Stanford_2` 严重欠拟合拖累 |
| | **G2** (w/o 4-Reg) | 317.45 ± 18.64 | 658.83 ± 23.91 | +341.38 | 2.075× | 同 `G7`，在 `Stanford_2` 欠拟合 |
| | **G3** (w/o 4-Stat) | 269.14 ± 23.78 | 684.30 ± 107.14 | +415.16 | 2.543× | 高方差 + 跨周期信息损失 |
| | **A8** (Mamba-noRC) | 232.22 ± 16.28 | 622.72 ± 40.39 | +390.50 | 2.682× | 缺 RC 辅助正则，过拟合比 `A0` 更重 |
| **NON_STANFORD_6**<br>（397 / 142） | **A0** (Mamba+RC) | **203.58 ± 17.76** | 562.86 ± 22.10 | **+359.28** | **2.765×** | **典型过拟合**（训练低 20%，验证反高） |
| | **G7** (MLP+RC) | 253.79 ± 17.35 | **527.62 ± 22.33** | **+273.83** | **2.079×** | 较低表达自由度在常规 6 域泛化更稳 |
| | **G2** (w/o 4-Reg) | 256.64 ± 17.74 | 553.60 ± 17.64 | +296.96 | 2.157× | 与 `G7` 类似，泛化倍率较低 |
| | **G3** (w/o 4-Stat) | 223.40 ± 19.01 | 601.88 ± 41.61 | +378.47 | 2.694× | 训练拟合不如 `A0`，验证也更差 |
| | **A8** (Mamba-noRC) | 200.34 ± 16.17 | 593.40 ± 26.35 | +393.06 | **2.962×** | 缺 RC 辅助导致常规域过拟合加剧 |
| **STANFORD_2**<br>（101 / 41） | **A0** (Mamba+RC) | **393.74 ± 47.51** | 726.13 ± 255.08 | +332.40 | 1.844× | 有效拟合圈内序列动态 |
| | **G7** (MLP+RC) | **645.21 ± 3.62** | **1040.25 ± 13.73** | +395.04 | 1.612× | **严重表达不足（欠拟合）**！ |
| | **G2** (w/o 4-Reg) | **556.51 ± 56.03** | **1023.31 ± 56.45** | +466.79 | 1.839× | **严重表达不足（欠拟合）**！ |
| | **G3** (w/o 4-Stat) | 448.91 ± 50.56 | 969.76 ± 356.03 | +520.85 | 2.160× | 缺跨周期差分，验证方差极大 |
| | **A8** (Mamba-noRC) | **357.50 ± 34.07** | **724.26 ± 129.53** | +366.75 | 2.026× | 无 RC 时仍强拟合且验证方差更低 |

### 2.2 逐域 Train → Val 铁证（`A0` vs `G7` 对比，`×10⁻⁶`）

| 数据域（训 / 验） | A0 Train | A0 Val | A0 `Val/Train` | G7 Train | G7 Val | G7 `Val/Train` | 诊断结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| **CALCE**（5 / 4） | **109.89** | 514.72 | **4.684×** | 248.86 | **406.81** | 1.635× | `A0` 极度过拟合（仅 5 颗训练芯） |
| **HUST**（44 / 18） | **345.45** | 701.90 | **2.032×** | 449.00 | **679.48** | 1.513× | `A0` 训练低 23%，验证反输 |
| **ISU_ILCC**（142 / 44） | **281.00** | 969.67 | **3.451×** | 327.26 | **933.09** | 2.851× | `A0` 训练低 14%，验证反输 |
| **MATR**（103 / 36） | **155.91** | 362.04 | **2.322×** | 226.70 | **326.34** | 1.440× | `A0` 训练低 31%，验证反输 |
| **SNL**（34 / 10） | **102.85** | 273.11 | **2.655×** | 125.12 | **254.52** | 2.034× | `A0` 训练低 18%，验证反输 |
| **Tongji**（69 / 30） | **81.40** | 226.76 | **2.786×** | 82.30 | **190.49** | 2.315× | `A0` 泛化缺口更大（`+145 vs +108`） |
| **Stanford_2**（101 / 41） | **393.74** | **726.13** | 1.844× | **645.21** | 1040.25 | 1.612× | **`G7` 连训练集都高达 645.21（欠拟合）** |

> **深度机制洞察**：
> 1. **教科书级的偏差–方差两难（Bias–Variance Tradeoff）**：在 `CALCE / HUST / ISU_ILCC / MATR / SNL / Tongji` 这 **6 个常规域中的每一个**，Mamba2 (`A0`) 的训练误差均低于 `G7`、但验证误差和 `Val/Train` 均高于 `G7`；并且将 `A0` 与去除了物理辅助损失的 `A8` 对比可见，`A8` 在非 `Stanford_2` 6 域上的训练误差更低（`200.34`）、验证误差却更高（`593.40`，`Val/Train = 2.962×`），说明 **RC 物理辅助监督已经显著缓解了 Mamba2 的过拟合，但在 60 epoch 固定无早停训练下，高容量 Mamba2 在常规 6 域仍存在残余过拟合**。
> 2. **为何 `G7` 与 `G2` 在 `Stanford_2` 上彻底崩溃**：`G7` 在 `Stanford_2` 训练集上 5 种子稳定卡死在 `645.21 ± 3.62`（几乎零种子波动！），远差于 `A0` 的 `393.74`；结合第 4 节图 1 可知，没有单圈序列建模（`G7`）或没有 4 区域读出（`G2`）时，模型无法区分 `Stanford_2` 内部多工况/多电芯的圈内波形演化差异，退化为预测一条僵硬的“类均值折线模板”，属于**结构性欠拟合**而非泛化噪声。

---

## 3. 模块 2：严格因果早期退化分层分析（[`m2_early_deg_stratification.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/m2_early_deg_stratification.csv)）

严格按因果口径定义每颗电芯在前缀 $S$ 下的早期观测退化幅度 $\Delta\text{SOH}_{\text{early}}(S) = |\text{SOH}(c_{\text{last}} \le S) - \text{SOH}(c_{\text{first}} \le S)|$（零未来信息、零真实 EOL），按三分位划分为 `Weak (T1)`、`Medium (T2)`、`Strong (T3)`：

### 3.1 全 183 芯 vs 剔除 `Stanford_2`（142 芯）对比（4 前缀池化口径，`×10⁻⁶`）

| 范围 | 三分位（电芯 / 簇） | 早期退化中位数 | A0 MSE | G7 MSE（相对 A0 / A0 胜率 / Fixed CI） | G2 MSE（相对 A0 / A0 胜率 / Fixed CI） | G3 MSE（相对 A0 / A0 胜率 / Fixed CI） |
|---|---|---:|---:|---|---|---|
| **ALL_183** | Weak (T1)（61 / 27） | 0.328% | **589.92** | 663.70（`+12.51%`, 4/5, `[-8.29%, +38.23%]`） | 737.37（`+25.00%`, 4/5, `[-2.74%, +58.46%]`） | 753.94（`+27.80%`, 5/5, **`[+5.06%, +60.74%]`**） |
| | Medium (T2)（61 / 51） | 0.962% | **583.54** | 670.33（`+14.87%`, 5/5, `[-0.74%, +33.11%]`） | 670.40（`+14.88%`, 5/5, `[-1.61%, +34.15%]`） | 673.04（`+15.34%`, 4/5, **`[+6.90%, +24.99%]`**） |
| | Strong (T3)（61 / 24） | 3.258% | 624.86 | 593.38（`-5.04%`, 1/5, `[-11.99%, +2.40%]`） | **568.73**（`-8.98%`, 1/5, **`[-14.23%, -3.78%]`**） | 625.92（`+0.17%`, 2/5, `[-5.32%, +8.13%]`） |
| **NON_STANFORD_6** | **Weak (T1)**（47 / 26） | **0.328%** | 490.21 | **427.51（`-12.79%`, 1/5, `[-19.98%, -1.10%]`）** | 538.45（`+9.84%`, 5/5, `[-13.34%, +48.52%]`） | 538.25（`+9.80%`, 5/5, `[-2.83%, +31.66%]`） |
| | Medium (T2)（47 / 37） | 1.798% | 453.11 | 451.63（`-0.32%`, 2/5, `[-12.05%, +11.61%]`） | **440.89**（`-2.70%`, 2/5, `[-11.36%, +6.13%]`） | 524.93（`+15.85%`, 4/5, **`[+3.24%, +32.46%]`**） |
| | Strong (T3)（48 / 20） | 3.560% | 741.46 | 700.05（`-5.59%`, 1/5, `[-12.43%, +1.37%]`） | **678.79**（`-8.45%`, 1/5, **`[-13.48%, -2.99%]`**） | 739.52（`-0.26%`, 1/5, `[-5.07%, +6.94%]`） |

### 3.2 关键单域内三分位与分前缀复核（`G7 vs A0`，正值 = `A0` 领先）

| 切片 | Weak (T1) `G7 vs A0`（A0 胜率） | Medium (T2) `G7 vs A0`（A0 胜率） | Strong (T3) `G7 vs A0`（A0 胜率） | 核心判读 |
|---|---|---|---|---|
| **`Stanford_2` 域内**（41 芯） | **`+35.40%`（4/5）** | **`+42.06%`（5/5）** | **`+58.75%`（5/5）**（Fixed & Joint CI 均 >0） | **`A0` 在 `Stanford_2` 全域三层通杀**（反而在 T3 相对优势最大！） |
| **`ISU_ILCC` 域内**（44 芯） | **`-10.59%`（0/5）** | `+1.80%`（3/5） | `-4.08%`（1/5） | 弱退化 T1 上 `G7`（`5/5`）与 `G2`（`-19.63%`, `5/5`）完胜 `A0` |
| **`MATR` 域内**（36 芯） | **`-26.82%`（0/5）** | `-5.38%`（2/5） | `+22.35%`（4/5） | 弱退化 T1（中位 0.195%）上 `G7` 完胜 `A0`；反而在 T3 `A0` 胜 |
| **`Tongji` 域内**（30 芯） | **`-23.82%`（0/5）** | `-13.33%`（0/5） | `-14.57%`（0/5） | 三层全部 `G7` 5/5 完胜 |
| **`HUST` 域内**（18 芯） | `-2.88%`（3/5） | `-18.21%`（2/5） | `+11.24%`（3/5） | 弱退化 T1 上无明显 `A0` 优势 |
| **`NON_STANFORD_6` 分前缀 T1** | `S=10: -17.74% (1/5)`；`S=25: -10.62% (1/5)`；`S=50: -8.40% (2/5)`；`S=100: -5.87% (2/5)` | — | — | **全部 4 个前缀的弱早期退化层均由 `G7` 领先！** |

> **对“弱早期退化假说”的彻底澄清**：
> - 在全 183 芯池化表上呈现的“`A0` 在 T1/T2 占优、T3 落后”，**纯粹是 `Stanford_2` 样本（早期 `|ΔSOH|` 集中于 `0.15%–0.89%`）整体落入全集 T1/T2 造成的辛普森混杂效应（Simpson's Confounding）**！
> - 剔除 `Stanford_2` 后，Mamba2 (`A0`) 并不在常规域的弱早期退化子集占优；相反，**真正跨非 `Stanford_2` 弱/中退化层展现稳定价值的组件是 `4-Region Readout`（`G2` 在非 `Stanford_2` T1 落后 `+9.84%`、`S=100` T1 落后 `+20.11%`，且在 `MATR` T3 暴跌 `+172.0%`）与 `Cross-Cycle 4-Stats`（`G3` 在非 `Stanford_2` T1/T2 均落后 `+9.8% / +15.9%`）**！

---

## 4. 模块 3：真实退化曲线分桶可视化与单电芯诊断工具

所有 183 颗验证电芯的病理指标已写入 [`m3_cell_pathology_manifest.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/m3_cell_pathology_manifest.csv)，并输出 5 张 300-DPI 实测曲线图（`S=100` 主视图 + 2 颗极端电芯 4 前缀全景图）及可按需复用的单电芯绘图脚本 [`plot_single_cell.py`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_curve_diagnostics/plot_single_cell.py)。

### 4.1 桶 1：`A0` (Mamba2) 领先 `G7` (MLP) 最显著的 8 颗代表电芯（4 颗 `Stanford_2` + 4 颗非 `Stanford_2`）

![Bucket 1: Mamba2 Largest Wins](figures/bucket1_mamba_wins.png)

- **图源**：[`bucket1_mamba_wins.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/figures/bucket1_mamba_wins.png)
- **直观物理现象**：
  - 上排 4 颗 `Stanford_2` 长寿命缓衰电芯（`Stanford_284 / 280 / 281 / 277`，`EOL = 941–1177`，`G7 - A0 = +1071 ~ +1778 ×10⁻⁶`）给出了**最震撼的视觉证据**：`G7`（红线）与 `G2`（绿虚线）几乎完全重合地坍缩到同一条在第 `600` 圈出现僵硬拐点的“均值模板曲线”（在第 `400–800` 圈严重低估真实 SOH 达 `5–8%`）；而 `A0`（蓝线）则紧贴真实平缓退化曲线延伸至 `EOL`！
  - 下排展示 Mamba2 在非 `Stanford_2` 域的代表性胜例：`HUST_4-7`（`EOL=2216 [RC]`，`+723`）、`ISU_G49C2`（`EOL=2037`，周期性 RPT 锯齿回升，`+518`）、`SNL_18650_NCA_b`（`EOL=320`，`+361`）与 `MATR_b1c41`（`EOL=1049 [RC]`，后期膝点加速，`+351`）。

### 4.2 桶 2：`G7` (MLP) 领先 `A0` (Mamba2) 最显著的 8 颗代表电芯（覆盖 `Tongji / CALCE / MATR`）

![Bucket 2: MLP Largest Wins](figures/bucket2_mlp_wins.png)

- **图源**：[`bucket2_mlp_wins.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/figures/bucket2_mlp_wins.png)
- **直观物理现象**：
  - `Stanford_270` 虽在均值上排在“MLP 胜出”首位（`A0=3859 vs G7=2157`），但图上巨大的蓝色 `±SD` 阴影带立刻暴露了真相——**这完全是单一种子（`s7`）失控造成的均值扭曲**（详见 4.3 与 4.5）；
  - 真正反映常规域过拟合的典型样本为 `MATR_b3c34`（`A0=1157 vs G7=533`，`A0` 在长寿命后期过于乐观）、`HUST_6-8`（`A0=857 vs G7=345`）、`Tongji3_CY25-05_4--1`（`A0=165 vs G7=58`，曲线平滑线性、`G7` 方差更窄）与 `CALCE_CX2_38`（`A0=564 vs G7=351`，`A0` 在第 `350–500` 圈向下偏移且种子方差明显更宽）。

### 4.3 桶 3：`A0` (Mamba2) 5 种子不稳定性最高的前 6 颗电芯（展示全部 5 条单种子曲线）

![Bucket 3: Mamba2 Seed Instability](figures/bucket3_seed_instability.png)

- **图源**：[`bucket3_seed_instability.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/figures/bucket3_seed_instability.png)
- **直观物理现象**：
  - **`Stanford_270`（`EOL=1252`，`A0 SD = 6937.3 ×10⁻⁶`）**：第 1 子图一锤定音——`A0` 的 4 个正常种子 `s42 (628), s123 (478), s2024 (1122), s3407 (1587)` 全部紧贴真实曲线并**全面击败 `G7` 均值（`2157`）**；唯独红色粗线 `A0 s7` 出现灾难性斜率失控（`16,516 ×10⁻⁶`，第 850 圈即跌破 `SOH=0.75`），独自一人将 `Stanford_2` 全域的 `A0` 均值和 SD 拉爆！
  - `Stanford_282`（`SD=1069.9`）、`HUST_5-4`（`SD=897.4`）、`HUST_3-6`（`SD=616.0`）与 `ISU_G44C1`（`SD=601.6`）则反映了 Mamba2 在长寿命高外推跨度（`EOL > 1400`）下对初始化敏感、易出现末端斜率发散的共性方差特征。

### 4.4 桶 4：`A0` 与 `G7` 双双严重失效的前 6 颗极端电芯

![Bucket 4: Both Models Fail](figures/bucket4_both_fail.png)

- **图源**：[`bucket4_both_fail.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/figures/bucket4_both_fail.png)
- **直观物理现象**：
  - 6 颗极端失效电芯中有 **4 颗来自 `ISU_ILCC`**（`G49C1`, `G22C2`, `G49C2`, `G51C1`），揭示了早期轨迹预测的**物理信息上限（Aleatoric / Unobserved Failure Ceiling）**：
    * **`ISU_G49C1`（`A0=11,079`, `G7=10,590`, `EOL=322`）**：前 100 圈温和衰减后在第 `105` 圈出现 RPT 恢复，随后在第 `215` 圈发生**突发性断崖跳水（`0.89 → 0.80`）**；而其同组孪生电芯 **`ISU_G49C2`（`EOL=2037`）** 在前 100 圈几乎完全一致却存活超过 2000 圈！所有模型（`A0/G7/G2/G3`）在观测窗口内根本无法预知第 215 圈的突发失效，全部预测其维持在 `0.94–0.96` 平台。
    * **`ISU_G22C2`（`A0=3994`, `G7=3849`, `EOL=308`）**：前 100 圈极平缓，第 `200` 圈后突然发生剧烈加速膝点；
    * **`ISU_G51C1`（`A0=2613`, `G7=2818`, `EOL=549`）**：曲线呈现多次离散阶梯式断层跌落（`c ≈ 90, 170, 350`），超出平滑样条解码器先验。

### 4.5 重点深潜：`Stanford_270` 与 `ISU_G49C1` 的 4 前缀（`S = 10, 25, 50, 100`）全景演化

![Special 2 Cells Across All 4 Prefixes](figures/special_2cells_all_prefixes.png)

- **图源**：[`special_2cells_all_prefixes.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/figures/special_2cells_all_prefixes.png)
- **直观物理现象**：
  - **上排 `Stanford_270`**：从 `S=10` 到 `S=100` 全部 4 个前缀，`A0 s7`（粗红线）**一贯失控**（`15,735 → 16,516`），而其余 4 个种子（尤其是 `s42: 331–628` 与 `s123: 288–478`）在**最早 `S=10` 就已经精确捕捉到该电芯的真实长寿命轨迹**，远胜 `G7` 均值（`2148–2190`）！说明问题在于 **Mamba2 单一种子的优化轨迹落入坏极小值**，而非前缀信息不足。
  - **下排 `ISU_G49C1`**：即使将观测窗口从 `S=10` 一直放宽到 `S=100`（已观测到 `5.58%` SOH 衰减），4 种模型在 `S=100` 之后依旧一致预测容量会像常规 `ISU_ILCC` 周期 RPT 那样回升至 `0.95`，证明第 215 圈的突发断崖失效属于**前 100 圈不可观测的后验异常事件**。

### 4.6 可复用单电芯按需绘图工具验证

独立脚本 [`plot_single_cell.py`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_curve_diagnostics/plot_single_cell.py) 已完成 CLI 实测验证（对 `Stanford_Nova_Regular_270.pkl` 成功渲染 4 前缀 2×2 面板图），支持按文件名子串或 `cell_idx` 按需查看任意验证电芯的 4 前缀预测曲线：
```bash
python scripts/phase_curve_diagnostics/plot_single_cell.py --cell_id Stanford_Nova_Regular_270 --pack <path/to/val_curves_pack.npz> --out out.png
```

---

## 5. 模块 4：总结与论文 Case Study / Failure Analysis 写作建议

1. **核心机制定位（把两期实验串成严密闭环）**：
   - 结合 [`Phase RC-Mamba-Substitution`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_rc_mamba_sub/rc_mamba_sub_report.md) 与本报告模块 1–2，我们对 `ElectroSSM (A0)` 形成了 **100% 实证闭环、无臆测**的科学解释：
     * **为何常规 6 域上 `A0` 略逊于 `G7`**：不是因为 RC 替代了 Mamba2，而是因为高容量 Mamba2 在常规 6 域上出现了**可量化的真实过拟合**（`Train 203.6 vs 253.8`，`Val 562.9 vs 527.6`，6/6 常规域全部成立）；
     * **为何 `A0` 仍能取得全局最优（`599.44` vs `642.47`）且 `Point MAPE` / `MacroDS` 均居首**：因为在复杂圈内波形域 `Stanford_2` 上，逐点 MLP (`G7`) 与无区域读出 (`G2`) 发生**严重结构性欠拟合**（连训练集误差都高达 `645.21` / `556.51`），曲线坍缩成僵硬模板；唯有单圈 Mamba2 + 4 区域读出 + 跨周期 4 统计量组合能够精准追踪其真实轨迹；
     * **为何需要物理先验（RC+Aux）**：它与 Mamba2 并非替代关系，而是**正交增益**——既在 `MATR` 等快充强极化域独立提供 `~132–140 ×10⁻⁶` 精度红利，又在常规域将 Mamba2 的过拟合倍率从 `2.962× (A8)` 压低至 `2.765× (A0)`。
2. **推荐直接写入论文的 Case Study & Failure Analysis 组合**：
   - **正例 Case Study（展示结构性表达优势）**：选用 **`Stanford_284` + `Stanford_280`**（`bucket1_mamba_wins.png` 上排），一图对比 `A0` 紧贴真实缓衰轨迹 vs `G7/G2` 坍缩至第 600 圈僵硬拐点模板，直击“为何必须引入单圈序列状态空间建模 + 4 区域电化学读出”。
   - **种子鲁棒性与局限性剖析（展示诚实科学边界）**：选用 **`Stanford_270`**（`special_2cells_all_prefixes.png` 上排），展示 `A0` 在 `4/5` 种子中大幅领先 `G7`、仅单一种子 `s7` 出现长跨度斜率发散的真实优化方差，为后续引入轻量集成或早停/正则改进指明清晰方向。
   - **物理可预测性上限 / Failure Analysis**：并排展示同组孪生电芯 **`ISU_G49C1`（`EOL=322`）vs `ISU_G49C2`（`EOL=2037`）** 及 **`ISU_G22C2`**（`bucket4_both_fail.png`），清晰界定早期轨迹预测面临的“周期 RPT 锯齿 + 前 100 圈不可观测突发断崖膝点”共性瓶颈。

---

## 6. 交付产物索引

- GPU 冻结诊断脚本：[`run_curve_diagnostics_gpu.py`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_curve_diagnostics/run_curve_diagnostics_gpu.py)
- 5 图批量渲染脚本：[`plot_curve_buckets.py`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_curve_diagnostics/plot_curve_buckets.py)
- 单电芯按需绘图脚本：[`plot_single_cell.py`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_curve_diagnostics/plot_single_cell.py)
- 模块 1 训练/验证误差表：[`m1_train_val_gap.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/m1_train_val_gap.csv)
- 模块 2 早期退化分层表：[`m2_early_deg_stratification.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/m2_early_deg_stratification.csv)
- 模块 3 全量 183 芯病理清单：[`m3_cell_pathology_manifest.csv`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/m3_cell_pathology_manifest.csv)
- 5 张 300-DPI 分桶实测曲线图：[`bucket1_mamba_wins.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/figures/bucket1_mamba_wins.png) | [`bucket2_mlp_wins.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/figures/bucket2_mlp_wins.png) | [`bucket3_seed_instability.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/figures/bucket3_seed_instability.png) | [`bucket4_both_fail.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/figures/bucket4_both_fail.png) | [`special_2cells_all_prefixes.png`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/figures/special_2cells_all_prefixes.png)
- 完整 SHA256 与冻结一致性审计回执：[`curve_diagnostics_receipt.json`](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_curve_diagnostics/curve_diagnostics_receipt.json)
