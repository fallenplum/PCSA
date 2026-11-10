# VIQ-only 10LODO supplemental baselines V1

> **2026-11-10 有效性更正。** 80 个新增 native 单元的 source 选模、早停和评分存在单位失配，两个自定义 Mamba2 实现的官方身份归属已更正。以下原报告与原表留作历史记录，综合准确率排名暂停引用。NORM/FUSE 的 60 个回执另行核验通过。请先阅读[完整更正](../srsr_kernel_efficiency_evidence_v1/PRIOR_RESULT_CORRECTION.md)。

本目录保存本轮实验的可共享代码快照、配置锁、复用身份依据和脱敏聚合结果。

## 实验范围

- 输入：前 100 条合法 provided-record VIQ 与 point mask。
- 评价：10-domain LODO，source-only checkpoint 选择，target 统一评分。
- 新增训练：140 个；统一评价：180 个。
- 模型：S-Mamba、SambaMixer、iTransformer、CPMLP、NORM、FUSE。
- iTransformer/CPMLP 的 seed 2024、3407 复用既有同协议回执，seed 31415 为本轮新增训练。

## 身份边界

S-Mamba 指论文 *S-Mamba: Is Mamba Effective for Time Series Forecasting?* 的 Simple-Mamba，官方仓库为 `wzhwzhwzh0921/S-D-Mamba`，锁定 commit `e7e8bf04066135afa43d85b0a87afa97cda16e3f`。本目录中的实现是 VIQ-only 电池轨迹任务适配，不是原论文标准数据任务的原生复现。SambaMixer 也记录为任务适配。Mamba-SL 没有被用作 S-Mamba。

## 结果

- [最终报告](reports/VIQ_ONLY_10LODO_SUPPLEMENTAL_BASELINES_FINAL_REPORT.md)
- [逐单元聚合 JSON](reports/VIQ_ONLY_10LODO_SUPPLEMENTAL_BASELINES_COMBINED_SUMMARY.json)
- [逐单元聚合 CSV](reports/VIQ_ONLY_10LODO_SUPPLEMENTAL_BASELINES_COMBINED_SUMMARY.csv)
- 三个新增阶段的 `EXPERIMENT_LOCK.json` 位于 `locks/`。

## 私有文件边界

本目录不包含原始电池数据、checkpoint、凭证、逐电池标签、逐电池预测或服务器缓存。训练在授权 Linux/A6000 环境完成；服务器完整私有路径和恢复日志只保留在执行环境中。

源码快照中的部分模块依赖 PCSA 历史基础脚本；快照用于审计和复现身份追踪，运行时应先恢复同一 PCSA 基点及基础模块。
