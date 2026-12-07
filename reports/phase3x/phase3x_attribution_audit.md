# Phase 3-X — Predictability Attribution Audit

- **Sealed Test Lock**: **`test_accessed = False`**（`578` train / `183` val；`171` 测试电池完全封存，零接触）。
- **Compute Scope**: 仅执行 CPU 诊断 `X1 / X3 / X4` 与 `X2` 预登记配置一致性核查；**零新增深度模型训练**，`B4` 保持封板，无 Δ/E 路由及旧五参/固定物理基底训练。
- **Methodology Guardrails**:
  - `X3` 防泄露：`train` 内部分组 CV 仅用于探针超参数选择；`frozen_latent`、`raw_phys`、`fused` 主对比统一在全量 `578` train 拟合、并在编码器未见的 `183` val 电池上按 `B1/B3` 同口径评估。
  - `X3` 零伪内阻：`internal_resistance_in_ohm` 仅在真实测量存在时提取；缺失数据集全部分量严格置零，**绝不以普通曲线斜率冒充真实内阻**。
  - `X4` 非不可约声明：**近邻未来分散度仅作为给定前缀与可比工况下条件未来不确定性的经验代理，不得声称为严格物理不可约误差下界**。

---

## 0. 四维归因裁决总览（Executive Attribution Summary）

| 诊断轴 | 核心问题 | 关键实测证据 | 归因结论 |
|---|---|---|---|
| **X1 解码器表达力** | `B3` 相对 `B1` 的差距（MP MAPE `+0.1245 pp`）是否由 36 节点插值容量造成？ | `B1->B3` 投影误差 RMSE 仅 `0.00739` SOH；`B1_proj_36` MP MAPE `2.0439%`（占 `B3-B1` 差距的 `-34.4%`）；`True_Oracle_36_hatA` MP MAPE `0.4999%`（仅形状 `True_Oracle_36_trueY` `0.5003%`） | **否（非主要瓶颈）**：36 节点足够忠实表达 `B1` 预测与真实轨迹，`B3` 劣势主要来自优化/表征利用而非插值空间受限。 |
| **X2 编码器表征适配（预登记）** | 冻结 A1 编码器是否限制了 `B3` 对新目标结构的适配？ | `B3-Frozen` 双种子复现对齐 Phase 3-1（diff `3.4e-06 pp`）；`hat_a_S` 已锁死为静态预缓存 detach 张量（parity diff `0.0`，`anchor_cal` 梯度为 0） | **PRE-REGISTERED / LOCKED**：配置一致性与静态锚点隔离已验真，等待审批后可直接启动双种子 `B3-Unfrozen` GPU 对照训练。 |
| **X3 原始观测信息增量** | A1 冻结 `latent` 是否漏掉了前缀物理曲线里的关键可预测信号？ | `183` val (`S=100`) MP MAPE：Ridge `latent=2.224%` / `raw=2.761%` / `fused=2.565%`；ShallowMLP `latent=2.334%` / `raw=2.569%` / `fused=2.236%`；LightGBM `latent=2.635%` / `raw=2.064%` / `fused=2.527%` | **存在显著未提取物理增量与样本内过拟合**：`frozen_latent` 在 train-CV (`1.24%–1.42%`) 存在严重样本内泄露；在未见验证集上，非线性探针融合/采用 `raw_phys` 显著改善（ShallowMLP `fused` ChgMSE `+15.87%`, `P=100.0%`；LightGBM 仅靠 98 维 `raw_phys` 即达 `2.0639%` MAPE，反超 `B1/B3`）。 |
| **X4 条件未来歧义代理** | 相近前 100 圈前缀与可比工况下的经验未来分散度有多大？ | `train->train (comparable)` `top1_NN` 覆盖 `99.48%`，`ALL` 代理 MAPE `1.0202%` / `H34` ChgMSE `0.0007885`；`val->train (comparable)` `top1_NN` 覆盖 `90.16%`，`ALL` 代理 MAPE `1.2905%` | **条件不确定性经验代理显著**：即使前缀与工况高度接近，远期退化仍存在明显分散度（仅作经验参考，非严格物理不可约下界）。 |

> [!TIP]
> **综合归因结论与下一步决策建议**：
> 1. **问题不在 36 节点解码器表达力（X1）**：`True_Oracle_36_hatA` 可达 `0.50%` MAPE，`B1->36` 投影误差仅 `0.0074` SOH 且投影后 MAPE 反而微降（`2.0867% -> 2.0439%`）。
> 2. **瓶颈在 A1 冻结编码器表征错配与前缀物理信息提取不足（X3）**：A1 冻结 `latent` 在训练集内显著过拟合（train-CV `1.24%–1.42%` -> val `2.22%–2.63%`），且未充分保留局部 SOH 率/曲率、`Delta Q(V)`/`dQ/dV` ICA 与 `MATR` 真内阻的非线性信号；98 维因果物理特征配轻量树/MLP 在 `S=100` 已可媲美甚至优于全量微调特征的 `B1/B3`（LightGBM `raw_phys = 2.0639%`，ShallowMLP `raw_phys_plus_meta` Cell ChgMSE `= 0.0006487`）。
> 3. **下一步建议**：当前已锁定静态隔离锚点 $\hat{a}_S$ 的 **`X2 (B3-Unfrozen)`** 预登记协议可直接审批启动，用以精准量化“解冻 A1 编码器”自身能否追平上述表征差距；若仍不及，则后续主方向应转向显式物理曲线增量特征接入与区间/概率化远期预测（而非继续堆叠单点解码器）。

---

## 1. X1：CPU 紧凑解码器表达诊断（36 节点插值投影 & Oracle 上界）

- 求解精度验证：normal-equation / active-knot solver 与 `np.linalg.lstsq` 直接求解最大差异：MP `1.80e-15`，Fixed-100 `2.80e-15`。
- 归因份额（Multi-Prefix 两种子均值）：
  - `B3 - B1` Official MAPE 差距 = `+0.1245 pp`；纯投影近似误差引起的差距 `B1_proj_36 - B1` = `-0.0428 pp`（表达受限占比 = **`-34.4%`**）。
  - `H1 [1,100]` ChgMSE 表达受限占比 = **`-0.5%`**；`H2 [101,500]` ChgMSE 表达受限占比 = **`44.0%`**。
  - `B1` 到 36 节点空间的纯曲线重构 RMSE = **`0.007391`** SOH（约 `0.0003-0.001` 量级，远小于 `B1` 自身预测误差 RMSE `0.02982`）。

| Protocol | Arm (2-Seed Mean) | Official MAPE (%) | Macro MAPE (%) | Point ChgMSE | Cell ChgMSE | `H1 [1,100]` MAPE/ChgMSE | `H2 [101,500]` MAPE/ChgMSE | `H34 [501,5000]` MAPE/ChgMSE |
|---|---|---:|---:|---:|---:|---|---|---|
| `MultiPrefix_S1..100` | `B1` | 2.0867 | 1.9231 | 0.0008797 | 0.0007878 | `0.577% / 0.000085` | `1.291% / 0.000419` | `3.036% / 0.001411` |
| `MultiPrefix_S1..100` | `B1_proj_36` | 2.0439 | 1.9030 | 0.0008257 | 0.0007597 | `0.576% / 0.000085` | `1.307% / 0.000431` | `2.939% / 0.001293` |
| `MultiPrefix_S1..100` | `B3` | 2.2112 | 1.9948 | 0.0009012 | 0.0007870 | `0.650% / 0.000097` | `1.414% / 0.000448` | `3.173% / 0.001428` |
| `MultiPrefix_S1..100` | `True_Oracle_36_hatA` | 0.4999 | 0.3431 | 0.0000606 | 0.0000387 | `0.056% / 0.000003` | `0.206% / 0.000016` | `0.825% / 0.000108` |
| `MultiPrefix_S1..100` | `True_Oracle_36_trueY` | 0.5003 | 0.3430 | 0.0000606 | 0.0000387 | `0.055% / 0.000003` | `0.206% / 0.000016` | `0.825% / 0.000108` |
| `Fixed_S100` | `B1` | 2.0853 | 1.8829 | 0.0008867 | 0.0007526 | `0.526% / 0.000078` | `1.269% / 0.000385` | `3.087% / 0.001467` |
| `Fixed_S100` | `B1_proj_36` | 2.0338 | 1.8610 | 0.0008220 | 0.0007213 | `0.524% / 0.000078` | `1.290% / 0.000404` | `2.967% / 0.001322` |
| `Fixed_S100` | `B3` | 2.1512 | 1.9239 | 0.0008396 | 0.0007129 | `0.634% / 0.000094` | `1.437% / 0.000423` | `3.063% / 0.001339` |
| `Fixed_S100` | `True_Oracle_36_hatA` | 0.4894 | 0.3202 | 0.0000586 | 0.0000353 | `0.059% / 0.000003` | `0.196% / 0.000014` | `0.818% / 0.000106` |
| `Fixed_S100` | `True_Oracle_36_trueY` | 0.4894 | 0.3202 | 0.0000586 | 0.0000353 | `0.059% / 0.000003` | `0.196% / 0.000014` | `0.818% / 0.000106` |

---

## 2. X2：编码器表征适配预登记与配置一致性检查（暂不执行 GPU 训练）

- **实验定义**：`B3-Frozen`（直接复用已验证 Phase 3-1 checkpoint） vs `B3-Unfrozen`（双种子 `42 / 2024`，等待用户审批启动）。
- **严格配对控制条件**：
  1. **初始权重完全一致**：编码器从 `.cache/phase3_0_ckpts/frozen_encoder_anchor_seed{42,2024}.pt` 初始化，`B3CompactKnotDecoder`（`21,540` params）使用同一种子初始化。
  2. **共同锚点输出严格静态隔离（已锁死防间接偏移补丁）**：`B3-Unfrozen` 训练与评估均**直接加载预缓存的静态 A1 锚点数值 $\hat{a}_S$**（完全 `detach` 出计算图，既作为第 131 维输入也作为加法锚点），全程**不经过活编码器重新调用 `anchor_cal`**，彻底杜绝解冻编码器通过共享表征间接改变 $\hat{a}_S$。
  3. **优化与样本顺序一致**：`120` epochs、`batch_size = 64`、`8` prefixes/cell/epoch、相同 `np.random.default_rng(seed)` 样本顺序、`loss = masked_mse_loss + 0.60*L_mono + 0.15*L_smooth`、全验证集 `18,300` 样本精确 MAPE 选模。
  4. **固定学习率（不搜索）**：`B3-Unfrozen` 锁定 `encoder_lr = 1e-4`、`decoder_lr = 1e-3`（`B3-Frozen` 为 `0 / 1e-3`），余弦退火 + 5 epoch warmup。

| Seed | Parity Status | Ref B3 MP MAPE (%) | Repro B3 MP MAPE (%) | Diff (pp) | Encoder Params | `anchor_cal` Params (0 Grad) | B3 Head Params | Static Anchor Parity Diff | `encoder` Grad Tensors |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | **PASS** | 2.2353 | 2.2353 | `3.37e-06` | 172,260 | 8,642 (`True`) | 21,540 | `0.00e+00` | `52/52` |
| 2024 | **PASS** | 2.1872 | 2.1872 | `5.28e-08` | 172,260 | 8,642 (`True`) | 21,540 | `0.00e+00` | `52/52` |

---

## 3. X3：观测信息增量诊断（严格因果特征 + 防泄露主对比 + 真实内阻审计）

### 3.1 真实内阻（`internal_resistance_in_ohm`, `cycle <= 100`）合法测量条件审计

- 原始物理特征维度 = **`98`**（包含前 100 圈局部 SOH 退化率与二次曲率、充放电 `V(SOC)` 分位/漂移、`Delta Q(V)` 与等压宽 `dQ/dV` ICA 特征、`CE/EE`、静态规格以及真实测量内阻）。
- **真内阻分布现实**：全库仅 **`MATR`** 具备合法正值 `internal_resistance_in_ohm`（训练集 `72/103 = 69.9%`，验证集 `27/36 = 75.0%`）；其余 9 个子数据集覆盖率均为 `0.0%`（所有缺失电池的标准化 IR 分量严格设为 `0.0`，零替代拟合斜率）。

| Split | Dataset | `N_cells` | Any IR (`<=100`) | `>=2` IR (`<=100`) | Coverage (%) | Median IR (Ohm) | IQR IR (Ohm) |
|---|---|---:|---:|---:|---:|---:|---:|
| `train` | `MATR` | 103 | 72 | 72 | 69.9% | 0.01664 | 0.00136 |
| `val` | `CALCE` | 4 | 0 | 0 | 0.0% | NaN | NaN |
| `val` | `HUST` | 18 | 0 | 0 | 0.0% | NaN | NaN |
| `val` | `ISU_ILCC` | 44 | 0 | 0 | 0.0% | NaN | NaN |
| `val` | `MATR` | 36 | 27 | 27 | 75.0% | 0.01565 | 0.00159 |
| `val` | `SNL` | 10 | 0 | 0 | 0.0% | NaN | NaN |
| `val` | `Stanford_2` | 41 | 0 | 0 | 0.0% | NaN | NaN |
| `val` | `Tongji` | 30 | 0 | 0 | 0.0% | NaN | NaN |

### 3.2 主对比（训练集拟合 -> 编码器未见的 183 颗验证集评估，`S=100`，目标 = B3 36 节点轨迹）

> [!NOTE]
> 下表同时报告训练集 5 折工况分组 CV（仅用于选正则/超参数）与 183 颗验证集真实无泄露评估；`train-CV` 与 `val` 之间的差异直接量化了 A1 编码器对 `frozen_latent` 的训练集样本内泄露程度。

| Probe | Feature Set (2-Seed Mean) | Dim | Train 5-Fold CV MAPE (%) | Val Official MAPE (%) | Val Macro MAPE (%) | Val Cell ChgMSE | `H1 [1,100]` ChgMSE | `H2 [101,500]` ChgMSE | `H34 [501,5000]` ChgMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Frozen_DecRef` | `B1 (S=100, direct 5000)` | 131 | - | **2.0853** | 1.8829 | 0.0007526 | 0.0000776 | 0.0003848 | 0.0014667 |
| `Frozen_DecRef` | `B3 (S=100, 36-knot MLP)` | 131 | - | **2.1512** | 1.9239 | 0.0007129 | 0.0000943 | 0.0004225 | 0.0013390 |
| `Ridge` | `frozen_latent` | 131 | 1.2964 | **2.2235** | 1.9488 | 0.0007488 | 0.0000800 | 0.0004465 | 0.0014710 |
| `Ridge` | `raw_phys` | 98 | 2.6275 | **2.7609** | 2.4934 | 0.0010122 | 0.0001511 | 0.0008926 | 0.0016545 |
| `Ridge` | `fused` | 229 | 2.1530 | **2.5648** | 2.5140 | 0.0009649 | 0.0001741 | 0.0009201 | 0.0012172 |
| `Ridge` | `raw_phys_plus_meta` | 162 | 2.9469 | **3.1566** | 2.8715 | 0.0012876 | 0.0001772 | 0.0011381 | 0.0020890 |
| `ShallowMLP` | `frozen_latent` | 131 | 1.2423 | **2.3337** | 1.9951 | 0.0009436 | 0.0000648 | 0.0004091 | 0.0022292 |
| `ShallowMLP` | `raw_phys` | 98 | 3.5484 | **2.5690** | 1.9406 | 0.0008565 | 0.0001000 | 0.0004841 | 0.0027123 |
| `ShallowMLP` | `fused` | 229 | 1.3428 | **2.2355** | 1.9047 | 0.0007939 | 0.0000719 | 0.0003805 | 0.0018250 |
| `ShallowMLP` | `raw_phys_plus_meta` | 162 | 2.5359 | **2.1129** | 1.8376 | 0.0006487 | 0.0000882 | 0.0004602 | 0.0012537 |
| `LightGBM` | `frozen_latent` | 131 | 1.4219 | **2.6345** | 2.2472 | 0.0016230 | 0.0000608 | 0.0003975 | 0.0038222 |
| `LightGBM` | `raw_phys` | 98 | 2.3621 | **2.0639** | 1.8933 | 0.0009071 | 0.0000594 | 0.0003571 | 0.0017830 |
| `LightGBM` | `fused` | 229 | 1.4455 | **2.5274** | 2.1595 | 0.0014414 | 0.0000573 | 0.0003696 | 0.0033723 |
| `LightGBM` | `raw_phys_plus_meta` | 162 | 2.3312 | **2.1186** | 1.9333 | 0.0009194 | 0.0000647 | 0.0003806 | 0.0018022 |

### 3.3 验证集 93 工况聚类配对 Bootstrap（相对 `frozen_latent`）与 `MATR` 真内阻消融

| Probe | Comparison (`vs frozen_latent`) | Metric | `Ref -> Arm` Mean | Rel Imp% | 95% Cluster CI (`Rel%`) | `P(>0)` | Win% |
|---|---|---|---:|---:|---|---:|---:|
| `Ridge` | `raw_phys_vs_frozen_latent` | `cell_mape_pct` | `1.948775 -> 2.493410` | `-27.95%` | `[-43.71%, -15.02%]` | 0.0% | 25.1% |
| `Ridge` | `raw_phys_vs_frozen_latent` | `cell_change_mse` | `0.000749 -> 0.001012` | `-35.17%` | `[-72.53%, -6.98%]` | 0.5% | 24.6% |
| `Ridge` | `fused_vs_frozen_latent` | `cell_mape_pct` | `1.948775 -> 2.514041` | `-29.01%` | `[-42.97%, -16.83%]` | 0.0% | 23.5% |
| `Ridge` | `fused_vs_frozen_latent` | `cell_change_mse` | `0.000749 -> 0.000965` | `-28.86%` | `[-62.46%, -3.23%]` | 1.2% | 24.0% |
| `Ridge` | `raw_phys_plus_meta_vs_frozen_latent` | `cell_mape_pct` | `1.948775 -> 2.871458` | `-47.35%` | `[-66.43%, -31.50%]` | 0.0% | 15.8% |
| `Ridge` | `raw_phys_plus_meta_vs_frozen_latent` | `cell_change_mse` | `0.000749 -> 0.001288` | `-71.95%` | `[-123.79%, -34.72%]` | 0.0% | 18.0% |
| `ShallowMLP` | `raw_phys_vs_frozen_latent` | `cell_mape_pct` | `1.995147 -> 1.940636` | `+2.73%` | `[-15.43%, +17.05%]` | 64.5% | 56.3% |
| `ShallowMLP` | `raw_phys_vs_frozen_latent` | `cell_change_mse` | `0.000944 -> 0.000856` | `+9.23%` | `[-48.94%, +42.50%]` | 68.5% | 56.8% |
| `ShallowMLP` | `fused_vs_frozen_latent` | `cell_mape_pct` | `1.995147 -> 1.904708` | `+4.53%` | `[-0.14%, +9.36%]` | 97.1% | 53.0% |
| `ShallowMLP` | `fused_vs_frozen_latent` | `cell_change_mse` | `0.000944 -> 0.000794` | `+15.87%` | `[+7.49%, +23.61%]` | 100.0% | 56.8% |
| `ShallowMLP` | `raw_phys_plus_meta_vs_frozen_latent` | `cell_mape_pct` | `1.995147 -> 1.837571` | `+7.90%` | `[-2.99%, +17.90%]` | 92.9% | 49.2% |
| `ShallowMLP` | `raw_phys_plus_meta_vs_frozen_latent` | `cell_change_mse` | `0.000944 -> 0.000649` | `+31.25%` | `[+11.30%, +46.86%]` | 99.8% | 48.1% |
| `LightGBM` | `raw_phys_vs_frozen_latent` | `cell_mape_pct` | `2.247204 -> 1.893276` | `+15.75%` | `[+5.70%, +25.11%]` | 99.8% | 56.8% |
| `LightGBM` | `raw_phys_vs_frozen_latent` | `cell_change_mse` | `0.001623 -> 0.000907` | `+44.11%` | `[+15.00%, +61.73%]` | 99.9% | 57.9% |
| `LightGBM` | `fused_vs_frozen_latent` | `cell_mape_pct` | `2.247204 -> 2.159481` | `+3.90%` | `[+1.94%, +5.83%]` | 100.0% | 59.0% |
| `LightGBM` | `fused_vs_frozen_latent` | `cell_change_mse` | `0.001623 -> 0.001441` | `+11.19%` | `[+3.52%, +16.95%]` | 100.0% | 57.4% |
| `LightGBM` | `raw_phys_plus_meta_vs_frozen_latent` | `cell_mape_pct` | `2.247204 -> 1.933325` | `+13.97%` | `[+3.62%, +23.13%]` | 99.6% | 56.3% |
| `LightGBM` | `raw_phys_plus_meta_vs_frozen_latent` | `cell_change_mse` | `0.001623 -> 0.000919` | `+43.35%` | `[+13.92%, +59.66%]` | 99.9% | 56.8% |

| Subset | Probe | Feature Set | Val Official MAPE (%) | Val Cell ChgMSE |
|---|---|---|---:|---:|
| `MATR_103tr_36val` | `Ridge` | `raw_phys_no_IR` | 1.4320 | 0.0004384 |
| `MATR_103tr_36val` | `Ridge` | `raw_phys_with_real_IR` | 1.3650 | 0.0003647 |
| `MATR_103tr_36val` | `Ridge` | `fused_no_IR` | 1.5324 | 0.0004949 |
| `MATR_103tr_36val` | `Ridge` | `fused_with_real_IR` | 1.5369 | 0.0004973 |

---

## 4. X4：条件未来歧义诊断（同化学体系 & 可比工况前缀近邻分析）

> [!IMPORTANT]
> **IMPORTANT: Nearest-neighbor future dispersion reported in X4 is strictly an empirical proxy for conditional future uncertainty given prefix covariates and comparable operating conditions; it MUST NOT be interpreted as a strict physical irreducible error bound.** 所有跨电池差值均已乘以 `1/2`（RMSE 与 MAPE 乘 `1/sqrt(2)`）折算为单电池条件方差/误差尺度，并严格限定在双电池各自截断终点 `min(EOL_i, EOL_j)` 内有效交集标签上评估。

- 配对统计规模：`train->train (same_aging_cond)` = `4,484` 对；`train->train (comparable_protocol)` = `27,586` 对；`val->train (comparable_protocol)` = `9,146` 对；`val->val_diag (comparable_protocol)` = `3,666` 对。

### 4.1 按标准化前缀物理距离分箱（覆盖率、配对数与各视距条件分散度代理）

| Search Pool | Dist Bin (`d_phys`) | Cell Coverage (`cov / N`) | Pairs | Median Common `h` | Uncensored% | `ALL` Cond RMSE / MAPE% | `H1` Cond ChgMSE | `H2` Cond ChgMSE | `H34` Cond ChgMSE (`noise_adj`) |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| `train->train (same_aging_cond)` | `[0.00, 0.35)` | **57.6%** (333/578) | 1,376 | 438 | 91.4% | `0.0118 / 0.65%` | 0.000007 | 0.000141 | `0.000512 (0.000511)` |
| `train->train (same_aging_cond)` | `[0.35, 0.60)` | **30.8%** (178/578) | 1,000 | 309 | 86.2% | `0.0110 / 0.56%` | 0.000026 | 0.000150 | `0.000255 (0.000255)` |
| `train->train (same_aging_cond)` | `[0.60, 0.90)` | **24.2%** (140/578) | 674 | 432 | 90.8% | `0.0085 / 0.57%` | 0.000018 | 0.000107 | `0.000030 (0.000029)` |
| `train->train (same_aging_cond)` | `[0.90, 1.30)` | **16.3%** (94/578) | 790 | 485 | 90.6% | `0.0084 / 0.63%` | 0.000017 | 0.000085 | `0.000249 (0.000247)` |
| `train->train (same_aging_cond)` | `[1.30, inf)` | **11.9%** (69/578) | 644 | 505 | 99.1% | `0.0059 / 0.51%` | 0.000011 | 0.000041 | `0.000034 (0.000033)` |
| `train->train (same_aging_cond)` | `top1_NN` | **68.3%** (395/578) | 395 | 469 | 85.1% | `0.0144 / 0.80%` | 0.000016 | 0.000220 | `0.000629 (0.000629)` |
| `train->train (same_aging_cond)` | `top3_NN` | **68.3%** (395/578) | 985 | 434 | 88.0% | `0.0151 / 0.84%` | 0.000018 | 0.000257 | `0.000651 (0.000651)` |
| `train->train (comparable_protocol)` | `[0.00, 0.35)` | **77.8%** (450/578) | 14,864 | 529 | 77.9% | `0.0238 / 1.42%` | 0.000002 | 0.000519 | `0.001658 (0.001658)` |
| `train->train (comparable_protocol)` | `[0.35, 0.60)` | **84.8%** (490/578) | 6,534 | 429 | 50.2% | `0.0275 / 1.69%` | 0.000018 | 0.000817 | `0.001944 (0.001943)` |
| `train->train (comparable_protocol)` | `[0.60, 0.90)` | **68.3%** (395/578) | 3,252 | 377 | 64.3% | `0.0258 / 1.67%` | 0.000064 | 0.000696 | `0.001794 (0.001792)` |
| `train->train (comparable_protocol)` | `[0.90, 1.30)` | **58.0%** (335/578) | 1,892 | 475 | 78.4% | `0.0233 / 1.49%` | 0.000072 | 0.000688 | `0.001174 (0.001172)` |
| `train->train (comparable_protocol)` | `[1.30, inf)` | **36.0%** (208/578) | 1,044 | 480 | 88.7% | `0.0197 / 1.19%` | 0.000091 | 0.000619 | `0.000304 (0.000301)` |
| `train->train (comparable_protocol)` | `top1_NN` | **99.5%** (575/578) | 575 | 510 | 79.3% | `0.0175 / 1.02%` | 0.000039 | 0.000234 | `0.000789 (0.000786)` |
| `train->train (comparable_protocol)` | `top3_NN` | **99.5%** (575/578) | 1,660 | 513 | 79.2% | `0.0180 / 1.07%` | 0.000043 | 0.000251 | `0.000845 (0.000843)` |
| `val->train (comparable_protocol)` | `[0.00, 0.35)` | **61.8%** (113/183) | 5,511 | 543 | 76.7% | `0.0257 / 1.55%` | 0.000001 | 0.000549 | `0.002135 (0.002135)` |
| `val->train (comparable_protocol)` | `[0.35, 0.60)` | **76.0%** (139/183) | 1,953 | 418 | 42.7% | `0.0305 / 1.95%` | 0.000014 | 0.001027 | `0.002171 (0.002171)` |
| `val->train (comparable_protocol)` | `[0.60, 0.90)` | **59.0%** (108/183) | 968 | 382 | 49.9% | `0.0300 / 2.05%` | 0.000065 | 0.001094 | `0.001748 (0.001747)` |
| `val->train (comparable_protocol)` | `[0.90, 1.30)` | **59.6%** (109/183) | 505 | 328 | 62.6% | `0.0267 / 1.71%` | 0.000093 | 0.001086 | `0.001436 (0.001435)` |
| `val->train (comparable_protocol)` | `[1.30, inf)` | **39.9%** (73/183) | 209 | 355 | 70.3% | `0.0239 / 1.62%` | 0.000131 | 0.000925 | `0.001195 (0.001192)` |
| `val->train (comparable_protocol)` | `top1_NN` | **90.2%** (165/183) | 165 | 542 | 77.0% | `0.0210 / 1.29%` | 0.000050 | 0.000319 | `0.001130 (0.001127)` |
| `val->train (comparable_protocol)` | `top3_NN` | **90.2%** (165/183) | 478 | 542 | 73.0% | `0.0221 / 1.35%` | 0.000061 | 0.000366 | `0.001345 (0.001342)` |

### 4.2 `val->val` 稀疏度对照与无删失（`uncensored_only`）敏感性核查

| Slice / Pool | Dist Bin | Cell Coverage (`cov / N`) | Pairs | `ALL` Cond MAPE% | `H34` Cond ChgMSE |
|---|---|---|---:|---:|---:|
| `val->val_diag (comparable_protocol)` (`all_legal`) | `[0.00, 0.35)` | 65.6% (120/183) | 2,212 | 1.46% | 0.002161 |
| `val->val_diag (comparable_protocol)` (`all_legal`) | `[0.35, 0.60)` | 81.4% (149/183) | 722 | 1.76% | 0.001675 |
| `val->val_diag (comparable_protocol)` (`all_legal`) | `top1_NN` | 96.2% (176/183) | 176 | 1.14% | 0.001061 |
| `train->train (same_aging_cond)` (`uncensored_only`) | `[0.00, 0.35)` | 48.8% (282/578) | 1,258 | 0.62% | 0.000376 |
| `train->train (same_aging_cond)` (`uncensored_only`) | `[0.35, 0.60)` | 26.1% (151/578) | 862 | 0.50% | 0.000145 |
| `train->train (same_aging_cond)` (`uncensored_only`) | `top1_NN` | 59.2% (342/578) | 342 | 0.79% | 0.000499 |
| `train->train (comparable_protocol)` (`uncensored_only`) | `[0.00, 0.35)` | 60.7% (351/578) | 11,582 | 1.39% | 0.001691 |
| `train->train (comparable_protocol)` (`uncensored_only`) | `[0.35, 0.60)` | 67.8% (392/578) | 3,280 | 1.44% | 0.000662 |
| `train->train (comparable_protocol)` (`uncensored_only`) | `top1_NN` | 81.8% (473/578) | 473 | 0.97% | 0.000686 |
| `val->train (comparable_protocol)` (`uncensored_only`) | `[0.00, 0.35)` | 42.1% (77/183) | 4,228 | 1.55% | 0.002439 |
| `val->train (comparable_protocol)` (`uncensored_only`) | `[0.35, 0.60)` | 55.7% (102/183) | 834 | 1.90% | 0.002848 |
| `val->train (comparable_protocol)` (`uncensored_only`) | `top1_NN` | 70.0% (128/183) | 128 | 1.27% | 0.001123 |
