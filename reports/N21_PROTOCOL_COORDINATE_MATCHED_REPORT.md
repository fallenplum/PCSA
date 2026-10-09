# N21 — Protocol Coordinate Matched Screen

## 研究问题与协议

N21 只替换 H0 的第四个 within-cycle 输入通道。GlobalConv、四层 pre-norm
Transformer、masked mean、direct anchored head、807,652 个参数、初始化、
优化器、训练预算、source-validation 选择和数据边界全部保持不变。C0 是
已完成的 N14 H0，C1 使用历史归档的 protocol-derived coordinate，C2 在每块
battery 内打乱 C1 的 100×300 对应关系，C3 保留每块 battery 的观测范围但
替换为固定三角形曲线。C1/C2/C3 各完成 4 个 source-internal development
tasks × 3 seeds = 12 fits；C0 复用同 12 个已完成控制，共 48 行配对结果。

归档坐标由 protocol SOC 区间和 cumulative capacity 推导，并非直接测量的 SOC。
归档包前三个 V/I/Q 通道逐点通过 canonical identity gate；本实验没有访问 outer
target，也没有保存 checkpoint 或密集预测。

## 完整性审计

独立审计检查了每个拟合的 runner/parent/lock/feature/corpus hash、参数量、
初始化 hash、train/selection/inner ID、归一化统计、训练与 epoch 选择边界、
选中 epoch、逐 battery 指标重聚合、增益计算和禁止的权重文件。结果为
**PASS（36 个新增拟合 + 12 个复用控制）**；runner 的决定与独立复算一致。

证据文件：`results/n21_protocol_coordinate_screen/ARTIFACT_AUDIT.json`、
`INDEPENDENT_AUDIT.json`、`independent_summary_by_cell.csv`。

## 结果

| Cell | 含义 | Inner unseen-domain MAPE (%) |
|---|---|---:|
| C0 | H0 synthetic coordinate（复用） | 3.180597 |
| C1 | archived protocol coordinate | 3.211329 |
| C2 | within-battery shuffled control | 3.172073 |
| C3 | static range control | 3.213458 |

C1 相对 C0 的均值增益为 -0.030732 pp，正向配对
4/12，正向 task 2/4，
正向 seed 1/3，最差 task 为
-0.201178 pp。C1 相对 C2 的均值增益为
-0.039256 pp，正向配对 6/12，
正向 task 1/4，正向 seed 1/3。

锁定门槛要求均值至少 +0.03 pp、至少 3/4 个 task、3/3 个 seed、9/12 个配对
为正且最差 task 不低于 −0.15 pp；C1 对 C0 和 C2 均未通过。C2 也只带来
0.008524 pp 的非稳定波动，C3 为
-0.032861 pp。

## 决策、优势与风险

**STOP_ARCHIVED_COORDINATE_NO_STABLE_GAIN。** 在当前严格 matched 的 source-internal
审计中，没有证据证明归档 protocol coordinate 提供稳定的预测增益，也没有证据
支持继续添加 physics/mechanism 模块来放大该通道。C1 甚至略差于 C0，且 C1
不优于保持边际分布但破坏 battery correspondence 的 C2。

优势是该结论来自参数、初始化、数据边界和选择协议均锁定的配对实验，并且保留
了 correspondence control；风险是任务数只有 4 个 source-internal pairs，绝对
数值不能跨 protocol 排名，也不能据此断言所有可能的 electrochemical coordinate
都无效。对“本归档坐标在此协议下无稳定增益”的置信度：**高**；对更广泛物理
表示的否定性结论：**低**。

当前没有建立可宣称的最终新端到端架构；N21 是一个明确的停止门，而不是正向
架构证据。
