# B5 PAFSD P2 单种子开发报告

- 协议：'B5_PAFSD_V1_P2'
- seed：2024
- 初始化：'init1_b4_projection' 与 'init2_deterministic_random'，预测 ensemble 平均
- trainable parameters：436936
- basis parameters：512
- outer test：'sealed_not_evaluated'

## 四折结果

| Fold | B0 MAPE (%) | B4-LRFD MAPE (%) | B5 ensemble MAPE (%) | B0 − B5 (pp) |
|---|---:|---:|---:|---:|
| HUST | 1.721873 | 1.655597 | 1.496055 | +0.225818 |
| ISU_ILCC | 1.466684 | 1.476495 | 1.724331 | -0.257647 |
| RWTH | 2.014821 | 1.850763 | 1.893532 | +0.121290 |
| MATR | 1.786529 | 1.920420 | 1.995005 | -0.208475 |

宏平均 B0 − B5：**-0.029754 pp**；相对 B4：**-0.051412 pp**。B5 相对 B0 改善 2/4 折，相对 B4 改善 1/4 折。

## P2 门槛

- 'primary_macro_delta_ge_0_10pp': **FAIL**
- 'primary_positive_folds_ge_3_of_4': **FAIL**
- 'primary_hard_delta_ge_0': **FAIL**
- 'primary_no_rwth_matr_regression_gt_0_15pp': **FAIL**
- 'secondary_b5_beats_b4_macro_ge_0_05pp': **FAIL**
- 'secondary_b5_beats_b4_ge_3_of_4': **FAIL**

因此 P2 结论为：**UNSUPPORTED**。按 prompt，P2 未通过时不运行 P2B 或 P3，outer test 继续封存。

## 机制诊断

B5 训练后各折均显示多个系数具有可预测相关性，且 B5 basis 与 B4 子空间保持较大主角/投影距离；这支持机制假设，但没有转化为稳定的 B0/B4 指标提升。

## Prompt 最终问题

1. B4 与 B5 子空间确实不同：P1 最大主角宏平均为 89.371°，投影距离宏平均为 3.558589。
2. 在相同线性预测器形式下，P1-P 相对 P1-U 提升 +0.659604 pp，四折均改善。
3. P1 的提升为 4/4 折稳定；端到端 P2 相对 B0 仅改善 2/4 折。
4. B5 训练后的 Pearson 相关达到 0.3 的系数数量为 HUST=5、ISU_ILCC=4、RWTH=3、MATR=3，预测信号不再集中于单一系数。
5. B5 没有超过 B4-LRFD：宏观差值为 -0.051412 pp，改善 1/4 折。
6. B5 没有超过 B0：宏观差值为 -0.029754 pp，改善 2/4 折。
7. HUST/ISU_ILCC hard-domain 平均差值为 -0.015914 pp，未改善。
8. P2B 未运行，因为 P2 未通过。
9. B5 trainable parameters 为 436936，其中 spline basis 参数为 512；四折每种初始化的训练时间已写入各 fold summary，峰值显存约 1068 MB。validation context-100 inference 平均约 0.1486 ms/battery（每种初始化分别计时）。
10. P3 未运行，因此没有 formal 10-fold × 3-seed MAPE。
11. development 宏观相对 B0 变化为 -1.703%，正式 3.430013% 口径下的变化尚不可报告。
12. 现有证据不足以把 predictability-aligned degradation coordinates 确立为最终网络核心创新；P1 机制证据成立，P2 性能门槛失败。
