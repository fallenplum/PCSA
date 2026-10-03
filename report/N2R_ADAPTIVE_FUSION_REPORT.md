# N2R adaptive fusion 报告

## 结果

R3 使用 R2 的 absolute/deformation 表示，并通过 `sigmoid(129→64→64)` 进行 feature-wise fusion。R2→R3 平均增益为 **+0.0444054343 pp**，HUST、ISU_ILCC、RWTH、MATR 四折分别为 +0.0164812、+0.0854552、+0.0266488、+0.0490364 pp，因此 **Gate F 通过**。

R3 相对 R1 的平均增益为 +0.1070594299 pp，正向 3/4 折，说明在本开发筛选中，adaptive fusion 比双绝对固定控制更好。但 R3 相对 R0 的平均增益为 -0.0321866912 pp，仅 1/4 折为正，所以不能将其解释为对强 baseline 的整体改进。

## 门控诊断

R3 的门控均值约 0.4998，按周期均值的标准差约 0.00013，满足 prompt 的 near-static 判定（<0.01）。总体 gate mean 与 raw deformation magnitude 的描述性 Pearson 相关约 0.250，与 early SOH slope 约 0.265。相关性只说明当前样本中的统计共变，不支持“门控识别电化学阶段”的结论。

## 判断

结论是**局部 adaptive-fusion gain**，而不是已解决的 battery-specific encoder。后续如继续研究，应预注册门控动态性、跨折稳定性和容量/计算代价的控制，不能从当前近静态门控推断机制。
