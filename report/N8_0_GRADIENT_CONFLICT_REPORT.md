# N8.0 Source-domain Gradient Conflict Audit

## 目的与锁定协议

N8.0 不改变网络、不训练新参数，也不引入 target-domain 信息。它在已经锁定的 `N1-C0_DIRECT_H0` / `N1A-V4_SOH_RAW` checkpoint 上，按每个 source dataset 单独计算 masked query MSE 梯度，并比较任意两个 source dataset 的余弦相似度。

四个开发 LODO fold 为 `HUST`、`ISU_ILCC`、`RWTH`、`MATR`，seed 为 2024。每个 fold 复用 N8A D0 的 validation-selected checkpoint；N8.0 只访问 source-train rows，未访问 outer-test rows，也未进行 checkpoint 选择。

参数块固定为：encoder（`position`、`cycle_encoder`，94,688 参数）、history（`history_blocks`、`history_norm`，530,176 参数）和 direct decoder（`direct_head`，65,920 参数）。梯度是每个 source domain 的精确平均 masked query MSE 梯度。query 按 cycle 划分为 short `[100,500)`、mid `[500,2000)`、long `[2000,5000)`。

## 结果

四折共产生 1,296 个 domain-pair/horizon/block 组合，其中 729 个梯度余弦为有限值。按预注册规则 `cosine < 0` 记为冲突：

| 参数块 | 有限观测 | 负余弦 | 冲突比例 | 平均余弦 | 最小余弦 |
|---|---:|---:|---:|---:|---:|
| encoder | 243 | 112 | 46.09% | 0.0343 | -0.9064 |
| history | 243 | 107 | 44.03% | 0.0618 | -0.8956 |
| decoder | 243 | 96 | 39.51% | 0.1079 | -0.6993 |
| 合计 | 729 | 315 | 43.21% | 0.0680 | -0.9064 |

按 horizon 的汇总如下：

| horizon | encoder | history | decoder | 解释 |
|---|---:|---:|---:|---|
| short | 43.75% | 40.97% | 39.58% | 局部近期窗口已存在跨域方向冲突 |
| mid | 53.57% | 51.19% | 39.29% | 冲突最集中在 representation/history，支持 source-domain optimization mismatch 假设 |
| long | 26.67% | 33.33% | 40.00% | 有效观测只有每块 15 个，需谨慎解释 |

最强负余弦包括：

- short encoder：MATR fold 的 `Tongji` 与 `UL_PUR`，`-0.9064`；
- short history：同一 pair，`-0.8956`；
- mid history：MATR fold 的 `CALCE` 与 `RWTH`，`-0.8276`；
- mid encoder：ISU_ILCC fold 的 `HUST` 与 `MATR`，`-0.7170`；
- mid decoder：MATR fold 的 `HUST` 与 `ISU_ILCC`，`-0.6993`。

## 结论

**跨 source dataset 的梯度冲突确实存在，而且并不只发生在 decoder。** 在当前固定 H0 checkpoint 上，encoder 与 history 的冲突比例高于 decoder；mid horizon 的 encoder/history 冲突超过一半。这为此前“某些 held-out domain 上升、另一些下降”的现象提供了直接的局部优化解释：普通样本加权 ERM 可能让一个 source domain 的下降方向损害另一个 source domain。

这项审计支持把 source-domain optimization 作为下一层研究变量，但它没有证明任何特定的重加权、domain-mean ERM、MMD 或 DANN 方法一定有效。N8.0 是诊断实验，不是方法比较。

## 限制与下一步边界

1. 只有单 seed，且每个 fold 只在一个固定 checkpoint 上取局部梯度；不能外推到整个训练轨迹。
2. long horizon 的有效 pair 数较少，不能把 long 的低冲突比例当作稳定结论。
3. raw gradient-vector archives 按低磁盘空间策略删除；提交的是可审计的 pairwise cosine、norm、loss、manifest、checkpoint/hash 和协议文件。
4. 若继续，建议先预注册最小的 domain-balanced objective（domain-mean ERM 或有限重加权），沿用相同 backbone、fold、seed、预算与 source-validation 选择；不要在 N8.0 结果上事后挑选方法。

## 可复核文件

- runner：`scripts/run_n8_0_source_gradient_conflict.py`
- 协议锁定：`configs/N8_0_SOURCE_DOMAIN_GRADIENT_CONFLICT_LOCK.json`
- 审计：`audit/N8_0_PROTOCOL_AUDIT.json`
- 汇总：`results/n8_0_gradient_conflict/N8_0_COMPLETION.json`
- pair 结果：`results/n8_0_gradient_conflict/cosine_pairs_all_folds.csv`
- horizon/block 汇总：`results/n8_0_gradient_conflict/conflict_summary_by_horizon_block.csv`
- domain-pair 汇总：`results/n8_0_gradient_conflict/conflict_summary_by_domain_pair.csv`
