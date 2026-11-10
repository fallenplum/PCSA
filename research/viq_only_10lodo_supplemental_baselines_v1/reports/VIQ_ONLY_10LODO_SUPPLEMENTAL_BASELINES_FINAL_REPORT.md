# VIQ-only 10LODO 补充 baseline 与消融最终报告

> **2026-11-10 有效性更正。** 80 个新增 native 单元的 source 选模、早停和评分存在单位失配，归档 S-Mamba/SambaMixer 实现已更名为 Custom-BiMamba2-FFN/Custom-Mamba2-MLP。以下原数值和历史身份声明保留归档，综合排名暂停引用。NORM/FUSE 的 60 个评价回执另行核验通过。详见[完整更正](../../srsr_kernel_efficiency_evidence_v1/PRIOR_RESULT_CORRECTION.md)。

## 协议与身份

统一使用前 100 条合法 provided-record VIQ、point mask、10-domain LODO、目标域各自 source-only 选模和原合法评分支持。新增 S-Mamba 的官方身份为论文 S-Mamba: Is Mamba Effective for Time Series Forecasting? 的 Simple-Mamba，官方仓库锁定 wzhwzhwzh0921/S-D-Mamba，commit e7e8bf04066135afa43d85b0a87afa97cda16e3f。由于原论文代码依赖 mamba_ssm 且任务不是标准长序列数据集，本轮使用双向 Mamba 与 inverted tokenization 的 VIQ-only 适配，不能称为原论文电池任务原生复现。SambaMixer 同样是已登记的纯 PyTorch DenseMamba2 任务适配。

Mamba-SL 没有被当作 S-Mamba；它是不同模型身份。

## 完成情况

| 项目 | 单元数 | 状态 |
|---|---:|---|
| S-Mamba 适配 | 30（10 折×3 seed） | source/target 全部完成 |
| SambaMixer 适配 | 30（10 折×3 seed） | source/target 全部完成 |
| NORM | 30（10 折×3 seed） | source/target 全部完成 |
| FUSE | 30（10 折×3 seed） | source/target 全部完成 |
| iTransformer | 30（10 折×3 seed） | seed 31415 新训 10；2024/3407 复用既有同协议回执 |
| CPMLP | 30（10 折×3 seed） | seed 31415 新训 10；2024/3407 复用既有同协议回执 |

因此本轮统一评价为 180 个单元，其中新增正式训练 140 个，既有回执复用 40 个（iTransformer/CPMLP 各 20）。没有新增目标域、标签、split 或输出后处理。

## 统一结果

下面的 MAPE、MAE、RMSE 是先在每个 unit 内评分，再对 10 个目标域和 3 个 seed 等权平均；MAPE 为 full 电池等权口径，另保留 near/mid/tail 时距口径。数值单位按原评分定义，MAE/RMSE 为真实 SOH 单位。

| 模型 | Full MAPE | MAE | RMSE | Near MAPE | Mid MAPE | Tail MAPE |
|---|---:|---:|---:|---:|---:|---:|
| FUSE | 5.922 | 0.0541 | 0.0579 | 5.892 | 5.594 | 9.498 |
| NORM | 7.247 | 0.0650 | 0.0687 | 6.933 | 7.391 | 10.218 |
| iTransformer | 9.555 | 0.0839 | 0.0907 | 8.085 | 9.896 | 10.864 |
| S-Mamba 适配 | 9.978 | 0.0868 | 0.0955 | 7.815 | 10.671 | 7.728 |
| CPMLP | 10.281 | 0.0924 | 0.1090 | 7.797 | 9.473 | 21.509 |
| SambaMixer 适配 | 11.045 | 0.0948 | 0.1030 | 7.979 | 11.229 | 14.058 |

FUSE 在本批次 full 指标最低；NORM 次之。S-Mamba 适配没有超过 iTransformer，也没有超过 NORM/FUSE。S-Mamba 的远端 tail MAPE 是本组较低者，但 mid MAPE 偏高，说明近远端收益不能合并成单一优势。CPMLP 的 tail 代价最大。

## 来源代价

S-Mamba 适配在 MATR、Stanford_2、MICH 较低，但 UL_PUR（17.13）、Tongji（14.93）、RWTH（13.24）明显偏高。SambaMixer 适配在 MICH、Stanford_2 较低，但 RWTH（17.81）、Tongji（16.56）、UL_PUR（17.02）偏高。iTransformer 的主要高代价来源是 RWTH（15.31）、Tongji（13.65）和 UL_PUR（12.33）。CPMLP 在 HUST（19.03）、ISU_ILCC（16.74）和 SNL（12.54）较差。NORM 的 RWTH（16.75）代价明显；FUSE 的 MATR（13.92）和 ISU_ILCC（9.90）代价明显。

这些是域内开发集 LODO 结果，不是独立盲测证明。

## 工程恢复记录

首轮重试遇到 /data2 无空间，导致部分 checkpoint 无法落盘。已成功回执和失败目录均保留，新的重试输出切换到 /data1，通过符号链接复用既有成功工件，没有删除原始训练回执。另修复了 S-Mamba clone 中硬编码的 run_unit 包名，以及评价器对 compact validation archive、native AMP 和 scaler 字段的错误假设。评价阶段保留 selected checkpoint、source receipt、target archive 和逐 unit 结果；compact source snapshot 的完整历史 replay 未强行重算，差异已记录。

## 结论边界

本轮能支持：在同一 VIQ-only、10LODO 协议下，普通双视图 FUSE 和 NORM 的 target 结果高于新增的 S-Mamba/SambaMixer 任务适配；iTransformer 在这三 seed 组合下优于 S-Mamba 适配；不同模型存在明显来源和时距代价。

本轮不能支持：S-Mamba 原论文在电池任务上的原生复现、SambaMixer 原论文结果的直接迁移、Mamba-SL 充当 S-Mamba、任何模型已获得普遍跨域泛化或物理退化状态识别结论。

详细逐 unit、逐域、逐 seed 结果见同目录 VIQ_ONLY_10LODO_SUPPLEMENTAL_BASELINES_COMBINED_SUMMARY.json/.csv。
