# B5 P1 Predictability-Aligned Subspace 报告

- 协议：'B5_PAFSD_V1_P1'
- seed：2024
- P0：**PASS**
- outer test：'sealed_not_materialized'

## 结果

| 指标 | P1-U：B4 基 + 线性预测 | P1-P：可预测子空间双初始化均值 |
|---|---:|---:|
| 四折宏平均 validation MAPE | 2.346781% | 1.687177% |
| P1-U − P1-P | — | +0.659604 pp |
| 改善折数 | — | 4/4 |
| 最差折提升 | — | +0.544337 pp |
| 两初始化宏平均差异 | — | 0.049279 pp |
| 最大主角宏平均 | — | 89.371° |
| 投影矩阵距离宏平均 | — | 3.558589 |

P1 五项门槛全部通过。预测子空间与 B4 的差异来自 64 个固定绝对 horizon cubic B-spline control points，不是 B4 rank-8 内的 rotation。
