# SAED4R — Baseline-Preserving Global–Local Fusion

## 目的

本轮只审计一个缺口：训练后是否保留并记录了 global/local fusion gate 的真实行为，同时避免把上一轮 SAED4 的新 direct decoder 混入比较。

## 锁定协议

- B0：复用已完成 T1 A1 true-anchor 的 H0D0 结果。
- B1：完整 H0 direct path + generic summary-only correction。
- B2：完整 H0 direct path + electrochemical local correction。
- B3：完整 H0 direct path + electrochemical local correction + learned horizon gate。
- H0 主路径固定为 `SOH_100 + base.direct_head(masked_mean(Transformer history))`。
- correction head 最后一层零初始化，因此三个新 cell 初始化时与 H0 输出逐点相同。
- B1/B2 gate 锁定为 1；B3 使用 sigmoid horizon gate。
- B1/B2/B3 活跃参数均为 1,579,268，auxiliary branch 均为 722,850。
- 4 个 development folds × 3 seeds；不访问 outer test，不使用 target-domain labels，不保留 checkpoint 或预测数组。

## 结果

源验证 dataset-macro MAPE（越低越好）：

| Cell | Mean (%) | Seed std (%) | 相对 B0 |
|---|---:|---:|---:|
| B0 | 1.746469 | 0.032385 | — |
| B1 generic correction | 1.737577 | 0.042917 | +0.008893 pp |
| B2 local correction | 1.753365 | 0.043010 | −0.006895 pp |
| B3 local + horizon gate | 1.750795 | 0.019101 | −0.004325 pp |

B1 的平均变化很小，3 个 seed 中 2 个为正；B2 和 B3 没有稳定正增益。B3 相对 B2 的平均增益为 +0.002570 pp，只有 1/3 seed 为正。

## Gate-level 证据

12 个 B3 selected checkpoints 的验证集平均 gate：

| Future offset | mean gate |
|---:|---:|
| 50 | 0.860044 |
| 100 | 0.860092 |
| 200 | 0.860195 |

- mean gate-horizon Pearson correlation：0.985949。
- mean query-axis gate std：0.004103。
- `g(200) − g(50)` 的平均差：0.000152。
- gated correction 的平均绝对幅度：0.360743（编码坐标）。

因此，B3 确实学习到了数值上可检测的 horizon-dependent gate，但在 50–200 周期区间的实际变化只有约 1.5×10^-4。该证据支持“gate 存在并有轻微单调变化”，不足以支持“短期明显偏 local、长期明显偏 global”的强物理叙事。

## 审计结论

`SAED4R_AUDIT.json` 为 PASS：36/36 新 fit 完成，12/12 B0 复用通过，初始化输出差异为 0，gate diagnostics 齐全，无 outer-test 访问、checkpoint 或预测数组残留。

本轮不能把 local electrochemical correction 或 horizon gate 认定为独立有效机制。B1 的微小改善更接近 generic correction/capacity effect；B2/B3 的负向均值与跨 seed 不稳定性说明当前 local branch 仍未提供可靠增益。

## 风险与限制

- B1/B2 为保持总参数量一致而保留了不参与 forward 的 gate 参数；它们被显式锁定为 1，审计中单独记录。
- B0 是严格复用既有 T1 artifact，不重新训练；因此 B0 的证据边界由 T1 artifact 完整性决定。
- gate 相关性很高，但相关性不能代替效应大小；本轮 effect size 很小。
