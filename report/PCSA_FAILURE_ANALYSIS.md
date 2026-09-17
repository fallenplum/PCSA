# Full PCSA 低成本失效分析（K=100）

## 观察

- Li 负迁移：MICH -0.6719 pp，Stanford_2 -1.7102 pp；RWTH -0.0117 pp，近似中性。
- Na-ion：+5.1846 pp，三种子配对区间完全为正。
- Zn-ion：+0.7987 pp，但区间跨零。
- 简单 support distance、非单调性、电压范围或寿命长度都不能单独解释所有域的正负方向。

## 解释边界

可以把统计表作为 domain-shift 描述，也可以提出“PCSA 更适合某些有可辨识阶段结构的退化域”的假设；不能据此宣称已定位化学因果机制。历史 source-only support gate 在 Stanford 上选错，已直接反证“当前距离指标可以安全路由 PCSA”。

逐数据集统计、定义与完整小数见 `results/PCSA_FAILURE_ANALYSIS.json` 和 `results/pcsa_failure_analysis.csv`。
