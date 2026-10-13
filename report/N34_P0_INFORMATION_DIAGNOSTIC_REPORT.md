# N34 P0 信息可辨识性诊断报告

## 状态

**P0 COMPLETE；数据合同 PASS；frozen H0 latent probe BLOCKED_NO_CHECKPOINT_ARTIFACT。** P0 只使用四个 nested source-internal task 的 source-train 电池。inner holdout 和 outer domain 没有用于诊断拟合、标准化或选择。

## 主要结果

### 1. 未来退化不是单一 SOH100 坐标

source-train 的平均真实 SOH 变化随绝对 horizon 增大：

| horizon | mean ΔSOH |
|---:|---:|
| 50 | -0.014184 |
| 100 | -0.026676 |
| 200 | -0.048473 |
| 400 | -0.067274 |

### 2. 相似前缀仍有未来分歧

近邻 pair 的未来 SOH disagreement 低于随机 pair，但并未接近零：

| feature | nearest | random matched/cross mean |
|---|---:|---:|
| EARLY_STATS | 0.019207 | 0.089215 |
| RAW_VIQ | 0.023483 | 0.088994 |
| SOH100 | 0.025100 | 0.089024 |

这是“可观测历史携带相似性但不能唯一确定未来”的诊断，不能单独证明新架构会提升预测。

### 3. 低维代理的可预测性

Nested source-internal probes 共 1728 行，包含 Ridge、HistGradientBoosting 和 target-standardized small MLP；shuffle negative control 已记录。SOH prefix 的短期 ΔSOH Ridge R² 约 0.28（tau=50/100），但跨更长 horizon 和 acceleration 的稳定性明显下降。raw V/I/Q 的简单固定摘要没有显示出稳定、跨所有 horizon 的增益。该结果支持“短期退化信息存在”，不支持“当前应直接引入复杂动力学模块”。

### 4. Oracle 与 deployable gap

Oracle 17-knot curve 直接使用该 battery 的可见未来标签；deployable 版本只用早期 observable statistics 预测 knot coefficients。两者已分别记录在 `P0_ORACLE_VS_DEPLOYABLE.csv`，不得混为同一证据。

## P0 决策

P0 没有发现硬性 leakage 或索引错误，因此**不触发停止门**，允许执行预注册 P1。P0 也没有证明 frozen H0 representation 能否保留 raw-history information；该问题只能在补齐同协议 state_dict 后再审计。

## 文件

- `results/n34_batch/P0/P0_OBSERVABILITY.csv`
- `results/n34_batch/P0/P0_NEIGHBOR_DIVERGENCE.csv`
- `results/n34_batch/P0/P0_PROBE_PREDICTABILITY.csv`
- `results/n34_batch/P0/P0_ORACLE_VS_DEPLOYABLE.csv`
- `results/n34_batch/P0/P0_INPUT_VALIDITY_AUDIT.json`
- `report/figures/n34_batch/` 四张图
