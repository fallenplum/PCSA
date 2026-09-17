# PCSA：面向电池早期退化轨迹预测的状态条件适配器

本仓库记录 PCSA（Pattern- and Conditioned State Adapter）的完整研究链路：问题如何定义、模型为何提出、哪些尝试失败、最终协议如何冻结、结果如何复核，以及下一位研究者应从哪里继续。

> 当前论文模型是 **Moirai-MoE + Battery LoRA + Full PCSA**。曾经加入的 GRU residual 仅保留为历史消融；它不再是最终模型，也不参与后续 Na-ion/Zn-ion 实验。

## 先看结论

- 任务：只观察电池前 100 个循环，预测 cycle 101 到 EOL 的完整 SOH 轨迹。
- 主指标：固定 `K=100` 的 physical-battery MAPE，再做数据集等权宏平均；`K=10/25/50` 仅作辅助分析。
- Li-ion：10 个真实数据集、576 节电池、3 个随机种子。Full PCSA 为 **3.6728%**，A0-PM 为 **4.9931%**，收益 **1.3203 个 MAPE 百分点**。
- Na-ion：Full PCSA 为 **0.9060%**，A0-PM 为 **6.0906%**；配对分层 bootstrap 收益 5.1846 pp，95% CI `[3.6929, 6.4974]`。
- Zn-ion：Full PCSA 为 **13.7930%**，A0-PM 为 **14.5917%**；收益区间跨零，不能声称稳定提升。
- 域级边界：Li 的 MICH、RWTH、Stanford_2 未获得正迁移。PCSA 是总体有效、域依赖的方法，不是逐域普适方法。
- 机制消融：Li 上“结构化算法效应”大于“描述符特征效应”；但 pattern 分支单独移除的效应不确定，不能把整体增益归因于一个单一模块。

数值源文件见 [`results/`](results/)；完整解释见 [`docs/04_RESULTS_AND_LIMITATIONS.md`](docs/04_RESULTS_AND_LIMITATIONS.md)。

## 模型直觉

普通预测头把前缀编码成一个向量后直接输出未来轨迹。PCSA 针对电池退化加入三类归纳偏置：

1. 多尺度状态：当前 SOH/效率、5-cycle 与 25-cycle 变化、相对首循环变化及前缀进度；
2. 退化模式：斜率、端点变化、局部波动、线性度、残差自相关与恢复比例；
3. 双坐标解码：同时预测绝对 SOH 轨迹和相对当前 SOH 的残差轨迹，再学习逐时间位置的混合门。

```mermaid
flowchart LR
    A[前 K 个循环原始曲线] --> B[Moirai-MoE + Battery LoRA]
    B --> C[冻结的逐循环表征]
    D[SOH / CE / EE] --> E[多尺度状态与模式描述符]
    C --> F[状态条件时序块]
    E --> F
    F --> G[阶段金字塔池化]
    G --> H[绝对坐标轨迹]
    G --> I[相对当前 SOH 的轨迹]
    H --> J[逐位置门控融合]
    I --> J
    J --> K[cycle K+1 到 EOL 的 SOH]
```

代码入口是 [`src/models/moirai_battery_adapter/model.py`](src/models/moirai_battery_adapter/model.py)，架构逐项解释见 [`docs/03_PCSA_ARCHITECTURE.md`](docs/03_PCSA_ARCHITECTURE.md)。

## 阅读顺序

1. [`docs/01_PROBLEM_AND_PROTOCOL.md`](docs/01_PROBLEM_AND_PROTOCOL.md)：任务、数据边界和评价方法。
2. [`docs/02_EXPERIMENT_LINEAGE.md`](docs/02_EXPERIMENT_LINEAGE.md)：从早期候选到 Full PCSA 的全过程。
3. [`docs/03_PCSA_ARCHITECTURE.md`](docs/03_PCSA_ARCHITECTURE.md)：算法组件、张量流和消融定义。
4. [`docs/04_RESULTS_AND_LIMITATIONS.md`](docs/04_RESULTS_AND_LIMITATIONS.md)：主结果、负结果与可声明边界。
5. [`docs/05_REPRODUCTION.md`](docs/05_REPRODUCTION.md)：环境、数据准备和运行命令。
6. [`docs/06_HANDOVER_AND_ROADMAP.md`](docs/06_HANDOVER_AND_ROADMAP.md)：当前状态、接手清单和下一步优先级。

## 仓库结构

| 路径 | 作用 |
|---|---|
| `src/models/moirai_battery_adapter/` | Full PCSA、LoRA 与双视图实现 |
| `src/paper_bdtf/` | 统一协议、指标和结果聚合 |
| `scripts/` | 数据构建、训练、评估、baseline 与审计入口 |
| `configs/` | 冻结的模型配置和 K=100 协议 |
| `results/` | 当前正式结果；JSON 是机器可读的事实源 |
| `audit/` | 数据身份、配置、依赖与 Git 安全审计 |
| `history/legacy_evidence/` | 已被新协议替代但对研究决策有价值的历史证据 |
| `src/models/*` 其他目录 | 探索过的替代架构；不是当前最终模型 |
| `baselines/BatteryMFormer/` | vendored baseline 代码与本项目适配层 |
| `tests/` | 协议、K-slice 指标和功能消融测试 |

## 最小复核

```bash
conda env create -f environment.yml
conda activate battery-paper
pytest -q
python scripts/audit_git_safety.py
```

完整训练需要未纳入 Git 的规范化数据包和 Moirai 权重。数据放置与命令见复现文档；缺少这些资产时，仍可阅读代码、检查协议和复核已提交的 CSV/JSON 聚合结果。

## 当前实验状态

| 工作项 | 状态 |
|---|---|
| Li：A0-PM / Full / 历史 Final，10 datasets × 3 seeds | 完成，90/90 |
| Na/Zn：A0-PM / Full × 3 seeds | 完成，12/12 |
| A0-FM 与 PCSA-NoPattern，Li/Na/Zn，seed=2024 | 完成，24/24 |
| 严格同协议 BatteryMFormer / CPTransformer / iTransformer | 运行中；快照见 `status/` |

运行中不等于已有比较结论。正式 baseline 表只能在 108/108 单元完成并通过聚合审计后更新。

## 数据、权重与许可

- 原始电池数据、派生 `.npz/.npy/.pkl`、checkpoint 和第三方预训练权重均不进入 Git。
- 公开结果只含聚合统计或无法还原原始曲线的评估表。
- 第三方代码与模型受各自许可证约束。
- 本仓库当前未附统一开源许可证；在作者明确授权前，默认保留全部权利。

## 研究结论的正确表述

可以说：Full PCSA 在锁定的 Li LODO 总体指标和 Na-ion zero-shot 上获得明显收益，并表现出与退化状态相关的结构优势。

不应说：PCSA 在所有数据集、所有化学体系上都有效；pattern 分支是唯一增益来源；GRU 或乘法残差已被证明为最终必要组件。
