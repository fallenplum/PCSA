# N34 / N34R：SADT 的 source-domain MLDG 优化审计

## 结论

在固定 N33 B0 SADT（GlobalConv + 四层 pre-norm Transformer + masked mean + direct anchored head）上，source-domain MLDG 没有形成可接受的稳定增益，因此**不进入最终网络**，也不补三种子正式确认。这个结论只适用于本协议的四个 source-internal nested holdout 任务，不等同于外层 LODO 结论。

## 协议

- 开发任务：`HUST→ISU_ILCC`、`ISU_ILCC→MATR`、`RWTH→Stanford_2`、`MATR→Tongji`。
- 外层目标域被加载前裁剪；inner holdout 只在训练结束后评估一次；没有使用 outer test。
- 四层 SADT 与参数初始化完全固定，总参数量 `807,652`；四个任务的初始 core hash 均为 `c7713e55800dbe7d4e69c9e6acfb79a1a18027a27b58b89d03d87cc699dbf95b`。
- 每个 batch 从 8 个 source dataset 各抽取 4 个样本，允许小域有放回抽样。E1/E2 使用完全相同的 episode schedule、40 epoch 上限、AdamW、source-validation 选择规则。
- E1 是 `alpha=0` 的 domain-uniform ERM；E2 是真正的可微 inner update + query-domain loss，使用二阶梯度。
- GPU 上高效 SDPA 的 double backward 不可用，正式 E1/E2 使用可微 math SDPA；这是实现二阶 MLDG 的必要条件。

## 结果：弱内步长敏感性（N34，alpha=1e-5）

| 任务 | E0 sample ERM | E1 domain-uniform ERM | E2 MLDG | E1−E2 (pp) |
|---|---:|---:|---:|---:|
| HUST→ISU_ILCC | 4.306833 | 4.205811 | 4.205822 | -0.0000115 |
| ISU_ILCC→MATR | 2.783477 | 2.975494 | 2.975549 | -0.0000549 |
| RWTH→Stanford_2 | 3.874202 | 4.638374 | 4.638285 | +0.0000891 |
| MATR→Tongji | 0.907775 | 0.957641 | 0.957665 | -0.0000243 |
| **均值** | **2.968072** | **3.194330** | **3.194330** | **−0.0000004** |

这个步长几乎没有改变 query loss 后的参数，不能作为 MLDG 原理的有力检验，但清楚表明 `alpha=1e-5` 在当前 SADT 上过于保守。

## 结果：MAGNet 官方步长复核（N34R，alpha=0.005）

`0.005` 直接取自已复核的 MAGNet 官方实现 `meta_learning_rate`，没有在本数据上调参。

| 任务 | E1 domain-uniform ERM | E2 MLDG | E1−E2 (pp) |
|---|---:|---:|---:|
| HUST→ISU_ILCC | 4.205811 | 4.207550 | -0.001739 |
| ISU_ILCC→MATR | 2.975494 | 2.995605 | -0.020111 |
| RWTH→Stanford_2 | 4.638374 | 5.055359 | **-0.416985** |
| MATR→Tongji | 0.957641 | **0.952230** | +0.005410 |
| **均值** | **3.194330** | **3.302686** | **−0.108356** |

E2 只有 `1/4` 任务为正，均值退化 `0.108356 pp`，最差任务退化 `0.416985 pp`；未达到预注册的“均值至少改善 0.03 pp、至少 3/4 任务为正、最差退化不超过 0.15 pp”门槛。

## 审计判断

### 做到的事情

1. **确实实现了 MLDG，而不是静态加权**：support loss 用 `create_graph=True` 求梯度，query loss 在虚拟更新参数上用 `functional_call` 计算，并反传到原参数。
2. **有严格的 alpha=0 控制**：E1/E2 的域划分、样本、训练轮数、验证选择和参数量相同；两者的 episode schedule hash 完全一致。
3. **没有把 domain-uniform 采样误写成普通 mixed-batch loss**：每个 batch 显式包含全部 8 个 source dataset。

### 不能宣称的事情

- 不能宣称 MLDG 在外层 LODO 上无效：本轮只完成 source-internal nested holdout，outer target 被封存。
- 不能宣称 domain-uniform sampling 普遍有益：在四任务均值上，E1 比同一 FP32 sample ERM 差 `0.226258 pp`，方向不稳定。
- 不能把 N34R 的负结果归因于网络容量或 decoder；模型结构和参数完全没变，差异来自优化目标和域 episode。

## 下一步决策

停止继续堆叠 MLDG、DANN、MMD 等 domain optimizer。当前证据更支持：问题不是简单的 source-domain 平均风险估计，而是不同 source domain 的任务梯度和目标风险结构不一致。下一轮应先做**梯度冲突定位审计**（encoder / history / direct head、short/mid/long horizon），再决定是否尝试冲突投影或保留 sample ERM；不能直接把 MLDG 写成最终创新模块。

## 复核入口

- 锁定配置：`configs/N34_MLDG_OPTIMIZATION_LOCK.json`、`configs/N34R_MLDG_MAGNET_STEP_LOCK.json`
- 可复现实验入口：`scripts/run_n34_mldg_optimization_audit.py`
- 结果：`results/n34_mldg_optimization/`、`results/n34r_mldg_magnet_step/`
- 重要限制：结果目录只含 manifest、训练历史、域风险和逐电池指标，不含 checkpoint 或 dense prediction。
