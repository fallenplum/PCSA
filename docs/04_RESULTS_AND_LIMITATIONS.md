# 04｜正式结果、机制证据与限制

## 1. Li-ion 主结果（K=100）

10 个数据集、576 节电池、3 seeds；先在物理电池内跨 seed 平均，再做等数据集分层 bootstrap。

| 模型 | MAPE % | 95% CI |
|---|---:|---:|
| A0-PM | 4.9931 | [4.6788, 5.3021] |
| Full PCSA | 3.6728 | [3.5500, 3.7906] |
| 历史 Final（Full + GRU） | 3.6141 | [3.4957, 3.7279] |

Full 相对 A0-PM 的点估计收益为 1.3203 pp。历史 Final 相对 Full 的收益为 0.0587 pp，但它已因复杂度、跨体系证据和机制审计结果被退役。

### 数据集级结果

| Dataset | Batteries | A0-PM | Full | A0−Full gain |
|---|---:|---:|---:|---:|
| CALCE | 5 | 3.3822 | 2.5450 | +0.8372 |
| HUST | 44 | 14.1571 | 10.6620 | +3.4951 |
| ISU_ILCC | 142 | 5.8655 | 4.0160 | +1.8495 |
| MATR | 103 | 6.2509 | 2.7665 | +3.4845 |
| MICH | 30 | 3.4279 | 4.0998 | -0.6719 |
| RWTH | 48 | 1.8689 | 1.8806 | -0.0117 |
| SNL | 32 | 4.2745 | 2.6195 | +1.6550 |
| Stanford_2 | 101 | 3.9935 | 5.7037 | -1.7102 |
| Tongji | 69 | 2.5366 | 1.0824 | +1.4542 |
| UL_PUR | 2 | 4.1745 | 1.3528 | +2.8217 |

UL_PUR 仅 2 节电池，不能因点估计大就推断高稳定性。完整小数和支持度描述见 `results/PCSA_FAILURE_ANALYSIS.json`。

## 2. Na-ion / Zn-ion zero-shot（K=100）

| Chemistry | A0-PM mean±std | Full mean±std | gain | paired 95% CI |
|---|---:|---:|---:|---:|
| Na-ion | 6.0906±1.3936 | 0.9060±0.0834 | +5.1846 | [3.6929, 6.4974] |
| Zn-ion | 14.5917±1.3634 | 13.7930±1.0423 | +0.7987 | [-1.1568, 2.7125] |

Na-ion 的正收益证据强。Zn-ion 的点估计为正，但区间跨零，只能写成“不确定/未确认”，不能写“显著提升”。

## 3. 特征工程还是算法创新

机制实验固定 seed=2024；不估计 seed uncertainty。

| Chemistry | feature effect：A0-PM−A0-FM | structured algorithm：A0-FM−Full | NoPattern−Full |
|---|---:|---:|---:|
| Li-ion | +0.3065 [0.1368, 0.4736] | +1.0740 [0.7216, 1.4206] | +0.0085 [-0.0520, 0.0689] |
| Na-ion | +1.9311 [1.8098, 2.0535] | +4.3013 [3.6763, 4.9415] | -0.1855 [-0.3036, -0.0837] |
| Zn-ion | +0.0154 [-0.5463, 0.5975] | +1.4196 [0.0957, 2.7222] | +0.4680 [0.1326, 0.7953] |

在 Li 和 Na 上，结构化算法效应大于描述符特征效应；这反对“收益主要只是强特征工程”的说法。但 NoPattern 结果高度域依赖：Li 不确定、Na 方向相反、Zn 为正，因此不能把全部结构收益归于 pattern branch。

## 4. 为什么有的域失败

当前 failure analysis 只支持描述性关联，不支持单变量因果解释：

- PCSA gain 与简单 support distance 不形成可用于路由的稳定关系；历史 source-only gate 在 Stanford 上明确选错。
- Na-ion 的退化轨迹在现有描述符/坐标结构下高度可校正，Full 把三种子均值从 6.09% 降到 0.91%。
- Zn-ion 与 Li source 的描述性支持距离更大，且基础误差仍高；但这只是共现，不是已经验证的因果机制。
- Stanford_2 的负迁移在 leakage-safe、多种子实验中持续出现；它必须作为方法边界保留。

## 5. 可声明与不可声明

可声明：

- Full PCSA 在当前锁定 Li LODO 的总体 K=100 指标上优于 A0-PM。
- Li 的增益更多来自结构化 adapter，而不是仅增加同源描述符。
- Na-ion zero-shot 有明确正收益。
- 效果具有明显域依赖性。

不可声明：

- 每个 Li 数据集或每种化学体系都提升。
- pattern、stage、relative coordinate 中任一组件是普适的单一原因。
- support distance 已能预测何时启用 PCSA。
- GRU residual 或 multiplicative correction 是必要创新。

## 6. 证据置信度

| 结论 | 评级 | 原因 |
|---|---|---|
| Li 总体 K=100 提升 | 高 | 10 datasets、3 seeds、分层 bootstrap |
| Na-ion 提升 | 高 | 3 seeds、31 batteries、区间不跨零 |
| Zn-ion 提升 | 低 | 95% CI 跨零 |
| 算法贡献大于特征贡献 | 中 | 单 seed 消融，battery/dataset bootstrap 不含 seed uncertainty |
| 单一机制解释 | 低/不支持 | 多种子与干预结果跨域不稳定 |
