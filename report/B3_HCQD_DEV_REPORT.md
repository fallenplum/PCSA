# B3 HCQD P1 单种子开发报告

## 结论

**结论：UNSUPPORTED。** 本报告只覆盖 prompt 规定的 P1 matched development screening：4 个 fold、seed=2024、context-100 验证选择指标。P1 的四项门槛均未满足，因此按 prompt 停止；没有运行 P2、多种子、outer test、query self-attention、query 数量或 decoder 深度调参。

P0 审计文件：`audit/B3_HCQD_P0.json`、`audit/B3_HCQD_P0.md`。P0 已通过，说明实现边界、B0 prefix encoder 一致性、固定 query 坐标、参数预算和测试封存检查通过；这不等于 B3 性能通过。

## P1 验收表

| fold | B0 val context-100 MAPE (%) | B3 val context-100 MAPE (%) | Δ=B0−B3 (pp) |
|---|---:|---:|---:|
| HUST | 1.721873 | 1.806423 | -0.084550 |
| ISU_ILCC | 1.466684 | 1.573421 | -0.106737 |
| RWTH | 2.014821 | 2.154931 | -0.140110 |
| MATR | 1.786529 | 2.081693 | -0.295164 |

| **4-fold macro** |  |  | **-0.156640** |

| Gate | Observed | Required | Result |
|---|---:|---:|---|
| macro Δ | -0.156640 pp | ≥ +0.10 pp | FAIL |
| positive folds | 0/4 | ≥ 3/4 | FAIL |
| hard Δ (HUST, ISU_ILCC) | -0.095643 pp | ≥ 0.00 pp | FAIL |
| RWTH/MATR worst Δ | -0.295164 pp | ≥ −0.20 pp each | FAIL |

## 诊断

- 四折平均 query-output pairwise cosine：**0.642201**；没有达到 `QUERY_COLLAPSE > 0.98`。
- 四折平均 normalized attention entropy：**0.989826**；四折均触发 `UNIFORM_ATTN > 0.95` 警告。该警告按 prompt 只做诊断，不作为额外失败门槛。
- 四折均未触发 `query_collapse` 或 `attn_collapse`；short/mid/long 的熵和末 25 个 prefix cycle 注意力质量差异很小，未给出 horizon query 学到明显位置差异的证据。
- 每折还保存了 `context100_per_battery.csv`，并生成四张开发阶段图：`report/figures/b3_hcqd_dev/`。

## Prompt 要求的十个问题

1. **B3 是否击败 B0？** 否。四折 context-100 Δ 全为负，macro Δ=-0.156640 pp。
2. **改善是否来自 hard folds 且牺牲 easy folds？** 没有改善；hard Δ=-0.095643 pp，easy Δ=-0.217637 pp。
3. **Future queries 是否学习到不同 prefix attention？** 未观察到可靠的 horizon-specific 差异；attention 熵接近 0.99 且 uniform warning 在四折均出现。
4. **是否 query/attention collapse？** query collapse=False、attention collapse=False；但存在 uniform-attention warning。
5. **horizon-conditioned output 是否有效？** 在本次 matched P1 单种子开发筛选中没有有效性证据，且性能门槛失败。
6. **cross-attention 是否比 pooled global context 更有效？** 未比较。P1 失败后 prompt 禁止进行 A0/A1/A2 attribution。
7. **参数和运行时间增加多少？** B0=493,824，B3=572,929，增加 79,105（16.02%）；四折训练时间比的平均值为 1.437×。这只是训练时间比，不是 inference time ratio。
8. **formal outer test 的 B3 paper metric？** 未运行；outer test 仍 sealed，因此该数值为 NA。
9. **相对 B0 3.430013% 的绝对/相对提升？** 未运行 formal outer test，不能从 development MAPE 推导 paper metric 的提升；绝对和相对提升均为 NA。
10. **是否值得成为下一代完整电池网络的第一个核心 decoder mechanism？** 当前结论为否。P0 机制审计通过，但 P1 性能门槛失败，不能进入 formal validation 或下一代网络整合。

## 复现与封存边界

- prompt 副本：`reports/b3_hcqd/B3_HCQD_Experiment_Prompt.md`；其 SHA-256 在 P0 审计中记录。
- B0 仅复用已匹配 development results；四折 feature hash 与 B3 manifest 一致，seed、split、metric、strict deterministic 和 AMP 指纹已核对。
- B3 四折 summary 的 `test_status=sealed_not_evaluated`、`outer_test=sealed`。
- 四折已完成 fit 计时之和为 **26.556 分钟**；该值是各 fit 的 runner wall-clock 计时之和，不包含先前被手动中断的 HUST 尝试。P2 wall time 为 0，因为 P2 未运行。
- P2 状态：`NOT_RUN_USER_SINGLE_SEED_ONLY_AND_P1_STOP`。没有生成 architecture lock，因为 P1 未通过。
