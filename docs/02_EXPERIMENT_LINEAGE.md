# 02｜实验主线：PCSA 是怎样一步步提出的

## 总览

PCSA 不是从一次结构搜索直接得到的。主线经历了“建立强基础表征 → 暴露跨域退化问题 → 引入结构化状态条件 → 修复协议泄漏 → 机制消融与多种子反证 → 冻结 Full PCSA”的过程。

| 阶段 | 当时要解决的问题 | 实验/改动 | 得到的结论 |
|---|---|---|---|
| 0. 任务与基线 | 早期循环能否预测完整未来轨迹 | 统一 K=100 轨迹任务与基础 baseline | 必须按物理电池和真实数据集评价 |
| 1. 基础模型 | 通用时序表征不足以贴合电池曲线 | Moirai-MoE + battery-specific LoRA | 获得稳定的逐循环 foundation features |
| 2. A0-PM | 检查简单预测头的能力上限 | generic temporal encoder + anchor MLP | 在跨域 LODO 上出现 level、stage 与长尾误差 |
| 3. Full PCSA | 同一表示在不同退化阶段/域中语义不一致 | 多尺度状态、pattern、状态条件块、阶段池化、dual-coordinate decoder | 多个域显著改善，但出现 Stanford 等负迁移 |
| 4. 普适性审计 | “PCSA 普遍有效”是否成立 | 12-family screening 与 selected multiseed | 原始现象为条件性收益；同时发现复用 LoRA split 泄漏 |
| 5. leakage-safe 重建 | 排除 upstream representation contamination | fold-specific source-only LoRA/features | HUST、MATR 正收益，Stanford 负收益被真实保留 |
| 6. support-aware 机制 | 能否用 source support distance 决定是否启用 PCSA | validation-only routing gate | gate 在 Stanford 上选错，机制不受支持 |
| 7. 功能消融 | 收益来自哪个组件 | NoPattern、NoStage、AbsoluteOnly、RelativeOnly、NoAnchor | 无单一普适组件；stage/pattern 作用域依赖 |
| 8. selected multiseed | 单 seed 机制是否稳定 | HUST/Stanford 三种子确认 | stage 与 relative 机制不稳定，只能作经验方法叙述 |
| 9. GRU residual | 是否能修复 Full 的剩余误差 | 有界 GRU residual；加法/乘法审计 | Li 总体略有增益，但不能修复所有域；乘法不优于加法 |
| 10. 跨化学体系 | 最终模型能否扩展到 Na/Zn | Li-only → Na/Zn zero-shot，三种子 | Na 强收益；Zn 不确定；GRU 被退役，Full 被选为最终模型 |
| 11. 论文锁定 | 避免后验挑选 | 10-dataset Li LODO、Na/Zn、K=100、三种子 | 当前正式结果与声明边界冻结 |

## 为什么不是“GRU 版本”作为最终模型

历史 `Final = Full PCSA + GRU residual` 在 Li 三折上把 family-macro MAPE 从 5.3763% 降到 4.8847%，但：

- Stanford 仍未优于 A0-PM；
- 乘法 residual 相对加法 residual 的差异为 -0.000242 pp，95% CI `[-0.003693, 0.003565]`，不支持乘法原则；
- 既有 Na/Zn 证据未显示 GRU 稳定优于 Full；
- Full 更简单，且已在 Li 10-dataset 与 Na/Zn 统一协议下完成三种子验证。

因此最终选择是 Full PCSA。仓库仍保留 `Final` 的配置和历史结果，用于解释决策，不把它包装成当前模型。

## 为什么收益有时很大

这不是“参数更多”的简单结果：Full 为 1,483,171 个可训练参数，A0-PM 为 1,520,777。更合理的解释是三种结构偏置共同降低了 generic head 的错配：

- 前缀退化状态直接调制时序计算，减少同一 foundation token 在不同阶段的语义混淆；
- 阶段金字塔保留早/中/晚前缀证据，避免单次全局池化抹平局部趋势；
- current-SOH 相对坐标为未来 level 提供强锚点，同时绝对分支为跨域尺度偏移保留自由度。

但“共同作用”不是“每一组件都在每个域有效”。Na-ion 上 A0-FM→Full 的结构化算法效应非常大；Zn-ion 上总体收益区间跨零；Li 的 Stanford_2 发生明显负迁移。这正是仓库保留消融和失败分析的原因。

## 历史证据如何阅读

`history/legacy_evidence/` 中的结果来自不同协议、不同数据分组或已知污染的表示。它们用于说明研究决策，不应与 `results/` 的正式数字横向拼表。每个历史阶段的报告都保留了自身的有效性说明。
