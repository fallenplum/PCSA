# SMHT P0 本地执行报告

日期：2026-10-17（Asia/Shanghai）。**状态：P0 部分完成，缺少原包前置材料；S0 尚未启动，正式 fit 为 0。** 此状态是工程材料缺口，不是 SMHT 的科学失败或有效性结论。

## 已实际执行

- 从 PCSA `01439623d7a1065cfbcce8bb04c6bf8fcff9fe63` 建立独立分支 `codex/smht-support-matched-trajectory`；三份用户文档逐字节复制到 `experiment_packages/smht_v0_1/`。未覆盖 N46 原实现、锁或结果。
- 独立实现 flat SOH-only、可逆 128 维分层输出、掩码安全主损失、有效相邻块均值差与 source-only 支持正则。
- **29/29 本地集成测试通过**，含 CPU/CUDA 相同 dropout RNG 初始化、无效 NaN/极值梯度不变、有效非有限值报错、空支持 NA、角色/ID 守卫与物理坐标一致性。它们不是文档要求的原包 37 项测试。
- 四任务既有 cache 哈希、N14 角色 ID、N46 原 source scaler 逐项相同；全部 K100 可见，P0 只保留 source-train 的 future 标签。没有 inner 标签选型、outer loader、EOL 列读取或新 split。
- parent 与 hierarchy 参数均为 **29,440**，宽 MLP **58,752**；固定 basis 为 buffer，T 满秩 128。seed2024 parent 随机初始权重 SHA 与旧 N46 SOH_MLP 相同，但这不构成历史 fit 全合同复用验收。
- 真实源批次同 dropout RNG 的最大输出差异 **4.76837158e-07 encoded SOH**；转换保持 CPU/CUDA RNG。
- 对源训练的 1402 个 task-battery 条目执行固定网格目标投影诊断。这些条目跨任务有物理电池重叠，不能计作同数量独立样本；投影使用每条源目标自身标签，不是可部署预测或新神经 fit。

## Source-only 支持与梯度审计

| outer / inner | train / val / inner 电池数 | 归一化细节权重范围 | 0.1×delta / point 中位梯度比 | 0.001×support / point 中位梯度比 |
| --- | --- | --- | --- | --- |
| HUST / ISU_ILCC | 352 / 38 / 142 | 0.1846–1.3569 | 0.027046 | 0.000709 |
| ISU_ILCC / MATR | 299 / 32 / 103 | 0.2009–1.4766 | 0.067239 | 0.000318 |
| RWTH / Stanford_2 | 386 / 41 / 101 | 0.2595–1.9075 | 0.052683 | 0.000487 |
| MATR / Tongji | 365 / 39 / 69 | 0.2569–1.8885 | 0.051127 | 0.000449 |

以上为源数据前向/反向诊断，**optimizer 更新为 0**。支持权重均非退化常数，各项梯度有限且未超过主项十倍；没有据此改变 alpha、lambda、grid 或启动开发调参。support 梯度较小只是记录事实，不能预判其有效或无效。

完整细节权重、域覆盖、梯度及 mask 哈希见 `P0_SUPPORT_WEIGHTS.csv`、`P0_SOURCE_DOMAIN_COVERAGE.csv`、`P0_SOURCE_GRADIENTS.csv`、`P0_SOURCE_AUDIT.json`。目标投影单列于 `P0_SOURCE_GRID_ORACLE.csv`，不得混入性能主表。

## 尚未满足的门槛

当前未找到原包 `protocol_proposal.json`、`smht_reference.py`、`test_smht_reference.py`，因而未执行原包 37 项测试，也未核对原协议 JSON 与参考实现的完整身份。已向用户请求其本地目录/压缩包路径。集成测试或本报告不能替代该门槛。

`configs/SMHT_IMPLEMENTATION_PLAN.json` 是从已提供文档提取的计划，**不是正式执行锁**。尚未登记/推送 `SMHT_EXECUTION_LOCK.json`，未批准历史 F_QUERY fit 复用，未启动 40 组合 S0、S1 或 seed3407。材料补齐后先做差异和本地测试复核、完整 P0 验收与远端执行登记，再开始正式训练。

## 研究边界与风险

本轮只实现观测 SOH 历史到真实未来的直接监督问题，不验证共享预测器残差外推或 RAW 给定 SOH 的条件增量。完整分层128与flat128共享函数空间，Adam/weight decay 坐标及监督权重变化才可能解释未来训练差异；不将其称为新增表达能力。

优势是强 SOH-only 起点、初始化对齐和明确支持/信息预算。风险是源/目标映射变化、非随机删失、真实拐点被正则压平，以及多轮开发暴露。P0 工程检查的置信度高，实际预测增益尚无新证据。旧 N46 STOP_PRIMARY 与全部负结果保留。

本地重新打开的原论文/官方代码及与 N5/N6、SAED、N34、N43、N45、N46 的对齐见 [文献和旧路线审计](LOCAL_LITERATURE_AND_OLD_ROUTE_AUDIT.md)；所附更早的审计陈述与本轮实际阅读范围分开记录。

## 复核命令

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' scripts/prepare_smht.py
& 'D:/Anaconda/envs/tslib/python.exe' scripts/verify_smht.py
```

第一个命令只重新执行本地测试及 source-only P0，不训练部署模型；第二个只核对工件并生成本报告。两者不会自动启动 S0，也不会把缺失材料视为通过。
