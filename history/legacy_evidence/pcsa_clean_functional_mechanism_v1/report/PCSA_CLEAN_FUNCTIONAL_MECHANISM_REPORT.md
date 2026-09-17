# PCSA Clean Functional Mechanism Report

## Protocol and decision

- Preflight: **PCSA-FUNCTIONAL-PREFLIGHT-PASS**
- Task alignment: **PCSA-TASK-ALIGNMENT-PARTIALLY-SUPPORTED**
- Training: 5 removals × 3 folds × seed2024; train-only fitting and validation-only checkpoint selection.
- Outer test: 15 new cells evaluated once after all locks; six prior clean A0/Full predictions reused byte-for-byte.
- No LoRA retraining, no feature re-extraction, no contaminated Li features.

## Table A — Clean Functional Ablation

| Variant | HUST | MATR | Stanford | Family-Macro | Trainable params |
|---|---:|---:|---:|---:|---:|
| A0-PM | 10.678% | 6.337% | 2.851% | 6.622% | 1,520,777 |
| Full PCSA | 5.325% | 2.649% | 6.015% | 4.663% | 1,483,171 |
| NoPattern | 8.407% | 3.430% | 6.128% | 5.988% | 1,481,483 |
| NoStage | 5.547% | 3.192% | 6.294% | 5.011% | 944,580 |
| AbsoluteOnly | 6.483% | 3.143% | 4.959% | 4.861% | 1,383,715 |
| RelativeOnly | 5.369% | 2.597% | 4.808% | 4.258% | 1,383,715 |
| NoAnchor | 5.904% | 3.898% | 4.041% | 4.615% | 1,483,171 |

## Table B — Component effects by family

Positive means the component helps because removal worsens MAPE.

| Component | HUST | MATR | Stanford | Macro | Gate |
|---|---:|---:|---:|---:|---|
| Visible pattern | +3.082 | +0.781 | +0.113 | +1.325 | WEAK |
| Stage conditioning | +0.222 | +0.543 | +0.279 | +0.348 | BROADLY-SUPPORTED |
| Dual-coordinate | +0.043 | -0.052 | -1.207 | -0.405 | HARMFUL |
| Anchor/baseline | +0.579 | +1.249 | -1.974 | -0.049 | HARMFUL |

## Table C — Family-macro trajectory geometry

| Variant | Early MAPE | Mid MAPE | Late MAPE | Level MAE | Slope error | Curvature error | Endpoint error |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0-PM | 6.103% | 7.490% | 6.326% | 0.0644 | 0.3239 | 17.6124 | 0.0921 |
| Full PCSA | 3.134% | 5.630% | 5.261% | 0.0445 | 0.2998 | 16.4919 | 0.0768 |
| NoPattern | 4.016% | 7.612% | 6.354% | 0.0577 | 0.2889 | 14.4650 | 0.0715 |
| NoStage | 3.469% | 5.594% | 6.006% | 0.0477 | 0.3013 | 15.7529 | 0.0882 |
| AbsoluteOnly | 4.229% | 5.592% | 4.824% | 0.0470 | 0.2507 | 11.8460 | 0.0842 |
| RelativeOnly | 2.688% | 5.136% | 4.993% | 0.0406 | 0.2431 | 10.9483 | 0.0829 |
| NoAnchor | 4.173% | 4.857% | 4.880% | 0.0443 | 0.2596 | 13.0135 | 0.0941 |

## Table D — Visible-pattern intervention

| Family | Condition | MAPE | Permutation SD | Permutations |
|---|---|---:|---:|---:|
| HUST | Normal | 5.325% | 0.0000 | 0 |
| HUST | Zero | 5.788% | 0.0000 | 0 |
| HUST | Within-family shuffle | 5.338% | 0.0091 | 100 |
| MATR | Normal | 2.649% | 0.0000 | 0 |
| MATR | Zero | 3.163% | 0.0000 | 0 |
| MATR | Within-family shuffle | 2.630% | 0.0097 | 100 |
| Stanford | Normal | 6.015% | 0.0000 | 0 |
| Stanford | Zero | 6.054% | 0.0000 | 0 |
| Stanford | Within-family shuffle | 6.016% | 0.0012 | 100 |
| Family-Macro | Normal | 4.663% | 0.0000 | 0 |
| Family-Macro | Zero | 5.002% | 0.0000 | 0 |
| Family-Macro | Within-family shuffle | 4.661% | 0.0046 | 100 |

## Paired physical-battery bootstrap

| Comparison | Improvement | 95% CI | Favor probability | Battery win fraction |
|---|---:|---:|---:|---:|
| Full vs A0-PM | +1.959 pp | [+1.742, +2.173] | 1.000 | 0.556 |
| Full vs NoPattern | +1.325 pp | [+1.225, +1.422] | 1.000 | 0.839 |
| Full vs NoStage | +0.348 pp | [+0.249, +0.444] | 1.000 | 0.815 |
| Full vs AbsoluteOnly | +0.198 pp | [+0.131, +0.267] | 1.000 | 0.556 |
| Full vs RelativeOnly | -0.405 pp | [-0.499, -0.316] | 0.000 | 0.250 |
| Full vs NoAnchor | -0.049 pp | [-0.141, +0.046] | 0.152 | 0.560 |

## 必须回答的 17 个问题

1. Full PCSA 相对 A0-PM 的 Family-Macro 增益为 **+1.959 个百分点**（6.622% → 4.663%）。
2. 按 removal 的 Family-Macro effect，贡献最大的是 **Visible pattern**（+1.325 pp）。
3. 综合跨 family 方向、bootstrap 与预注册 geometry，最稳定的是 **Stage conditioning**；这仍只是单 seed 稳定性，不等同跨 seed 稳定。
4. **不存在已获机制证据支持的单一 dominant component。** Visible pattern 的 removal effect 数值最大，但其 geometry gate 为 WEAK，且 battery-identity shuffle 未造成宏观恶化。
5. **未证明 visible pattern 携带并使用 battery-specific identity information。** 结构移除效应为 +1.325 pp，Zero 使 MAPE 从 4.663% 升至 5.002%，但 Shuffle 为 4.661%、未劣于 Normal；因此当前只支持 pattern branch/非零统计量有用，不支持特定电池 pattern 身份被利用。
6. **是，证据主要指向 late-life。** Stage gate 为 BROADLY-SUPPORTED；NoStage 的 early/mid/late MAPE 差值分别为 +0.336/-0.036/+0.745 pp，late 恶化最大。
7. **部分支持。** RelativeOnly 相对 AbsoluteOnly 的 slope error 差为 -0.0076，且总体 MAPE 更低；但 late MAPE 未同步优于 AbsoluteOnly，不能概括为全面改善 long-horizon error。
8. Dual-coordinate gate 为 **HARMFUL**；Full 的 Family-Macro MAPE 未同时低于两个单坐标版本。
9. **聚合结果不支持 anchor 减少 level bias。** Anchor gate 为 HARMFUL；Full/NoAnchor 的绝对 signed bias 为 0.0266/0.0138。它对 HUST/MATR 有益，但对 Stanford 明显有害。
10. Stanford negative transfer 的最强定位组件为 **Anchor/baseline**；完整逐组件证据保存在 diagnosis CSV。
11. 是；至少一个组件符合 HUST/MATR 正而 Stanford 负的 domain-conditional 定义。
12. 当前 synergy 结论为 **PCSA-COMPOSITIONAL-SYNERGY-NOT-SUPPORTED**，best partial 为 RelativeOnly。
13. 当前证据门控为 **PCSA-TASK-ALIGNMENT-PARTIALLY-SUPPORTED**，因此只能按该等级陈述 PCSA 与退化轨迹结构对齐。
14. 直接支持：clean outer MAPE、组件 removal effect、物理电池 bootstrap、统一 128 点 geometry、固定 checkpoint 的 Zero/Shuffle 干预和 Stanford component effects。
15. 解释性推断：这些统计效应对应的生物电化学原因、跨数据集可迁移因果机制，以及单 seed 之外的稳定性。
16. Selected multi-seed mechanism confirmation：**建议**；原因是 anchor 呈现清晰的 HUST/MATR 正、Stanford 负方向，但本阶段按成本门禁未自动执行额外 seeds。
17. **是。** 当前仅 PARTIALLY-SUPPORTED，论文应把 PCSA 定位为 empirically effective degradation-specific adapter，并明确限制 battery-specific pattern 与因果机制表述。

## 优势与风险

- 优势：所有结构消融在 outer 解封前锁定；统计单位是物理电池；所有 family（包括 Stanford 负结果）完整保留。
- 风险：只有 seed2024；removal retraining 同时反映表示与优化适应；inference intervention 不等同 retrained ablation；门控阈值是预注册逻辑而非普适因果判据。

## 拓展思考与下一步

- 下一项单一推荐实验：仅补 selected multi-seed：最强正收益 fold、Stanford、关键组件、Full PCSA 与 A0-PM。
- Optional incremental Stage 4 未执行，因为当前 removal matrix 已能区分组件效应；避免在看过 outer 后扩展解释性搜索。
