# N44：从文献模块拆解到可证伪实验

## 阅读顺序

1. [文献、设计与训练前协议](DESIGN_AND_LITERATURE.md)：2025—2026 主来源、适用条件、已验证机制与负结果、张量维度和严格数学性质。
2. [四域筛选报告](N44_EXPERIMENT_REPORT.md)：七个 cell；原主候选 C5 未通过，原判定保留。
3. [C3 独立确认计划](C3_CONFIRMATION_PROTOCOL.md)：明确记录 C3 是看过筛选结果后选出的探索性候选，冻结新种子、新域确认条件。
4. [C3 确认报告](N44_C3_CONFIRMATION_REPORT.md)：实际六域三种子结果和最终结论，以其中的完成状态为准。
5. `figures/`：Python 图、可编辑 SVG、PDF、源数据及图表口径。

## 对应代码与结果

- 模型：`src/models/n44_state_differential.py`。
- 原筛选：`scripts/run_n44.py`、`scripts/finalize_n44.py`；结果 `results/n44/`。
- 独立确认：`scripts/run_n44_c3.py`、`scripts/finalize_n44_c3.py`；结果 `results/n44_c3_confirmation/`。
- 训练前配置：`configs/N44_STATE_DIFFERENTIAL_LOCK.json`、`configs/N44_C3_CONFIRMATION_LOCK.json`。
- 必要结构验证：`scripts/check_n44_structure.py`，不存权重。
- 文献 URL/获取状态/哈希：`PRIMARY_SOURCES.json`；双源检索回执：`SEARCH_RESULTS.json`。
- 完成与文件校验：两个结果目录的 `DONE` 文件和 `report/n44/DELIVERY_MANIFEST.json`。

## 解释边界

本轮验证的是预测结构的增量价值。零初始化和注意力行和性质可严格验证；准确识别实验室噪声、电化学机制分离、跨任意新域有效均未由这些性质保证。DIFF 注意力来自已有工作，不能把引入它本身表述为首创。

保留原 SADT 输入、K=100、SOH100 Anchor、四层 Transformer 主路径、直接预测头、source-internal 划分和 real-SOH MAPE。旧结果未覆盖。外层六 Baseline 表未改动；内部结果不能直接写入外层性能排名。
