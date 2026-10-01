# B6 P1 互补性与严格 OOF 审计

## 结论

**P1 = PASS**。seed=2024，K=100；四个开发配置等权，折内电池等权 future MAPE。outer test 未评估。

B0 macro=1.608389%，B5 macro=1.605091%。B5 赢得 97/191 个验证电池；四折胜率均在 25%–75% 内。

Oracle-Hard 增益=+0.247833 pp；Oracle-Convex-MAPE 增益=+0.294082 pp。Gate A/B 通过。

## Gate C

| 配置 | 源训练 OOF 全局 alpha | GLOBAL-MIX MAPE (%) | Oracle 相对 GLOBAL-MIX 增益 (pp) |
|---|---:|---:|---:|
| HUST | 0.35 | 1.419389 | +0.219806 |
| ISU_ILCC | 0.55 | 1.385611 | +0.165050 |
| RWTH | 0.45 | 1.735750 | +0.182928 |
| MATR | 0.45 | 1.538972 | +0.254710 |

Gate C macro 增益=+0.205623 pp，门槛 0.08 pp。

每个配置分别执行 3×(1 B0+2 B5) 拟合。inner-fit 用于拟合基础均值、低秩基和分支；inner-meta 用于 checkpoint 选择；inner-heldout 只用于随后推理。完整 OOF 数组和每个拟合的 manifest/history 已保留。先前无效尝试见 audit/B6_INVALIDATED_RUNS.json，未用于本次结论。

## 优势与劣势（风险）

优势：同一固定预测支持、显式电池等权指标、完整 OOF 覆盖；全局 alpha 未使用 source-validation 选择。

风险：Oracle 依赖未来真值，仅作上界诊断；互补性并不证明 gate 可预测或正式外域泛化。置信度：当前单种子开发证据为高，推广结论尚未建立。
