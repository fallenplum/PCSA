# N2R Global-Conv Deformation + Adaptive Fusion

## 实验边界

N2R 是对 N2 的定向修复实验。保持 N1A/N2 的数据划分、source-train-only 归一化、100 个观测周期、SOH 前缀、四层 history Transformer、直接 128-anchor 解码器、插值、轨迹损失、AdamW 和早停协议不变。使用 seed 2024，开发折为 HUST、ISU_ILCC、RWTH、MATR；多种子和正式 outer test 按 prompt 延后。P0 结构审计为 **PASS**，outer-test-accessed 为 `false`。

## 候选与结果

| 候选 | HUST | ISU_ILCC | RWTH | MATR | 平均 macro MAPE (%) | active 参数 | 平均单折时间(s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 Global Conv baseline | 1.614474 | 1.758168 | 2.078904 | 1.857699 | **1.827311** | 690,784 | 29.91 |
| R1 dual-absolute control | 2.069084 | 1.844662 | 2.005639 | 1.946842 | 1.966557 | 674,464 | 13.65 |
| R2 absolute+deformation fixed | 1.720390 | 1.854812 | 2.032034 | 2.008376 | 1.903903 | 674,464 | 16.71 |
| R3 absolute+deformation adaptive | 1.703909 | 1.769357 | 2.005385 | 1.959340 | 1.859498 | 686,944 | 17.63 |

R0 直接复用已完成且哈希链一致的 N1A-V4/N2-C0 验证结果，没有重复训练。

## 预注册门槛

增益定义为 `MAPE(left)-MAPE(right)`，正值代表右侧更好。

| 门槛 | 平均增益(pp) | 正向折数 | 结论 |
|---|---:|---:|---|
| Gate D: R1→R2 | +0.0626539956 | 1/4 | **失败**，不能宣称 deformation-specific predictive value |
| Gate F: R2→R3 | +0.0444054343 | 4/4 | **通过**，支持局部 adaptive-fusion gain |
| Gate P: R0→R3 | -0.0321866912 | 1/4 | **失败**，R3 不能晋级为全局 backbone |

R3 相对 R1 的增益为 +0.1070594299 pp，正向 3/4 折；这不能替代 R0→R3 晋级门槛。

## 诊断结论

- R1 的 `e_abs` 与 `e_second` 平均 cosine 约 0.99967，符合双绝对分支控制的预期。
- R2/R3 的分支明显非同一表示：四折 cosine 均值约 0.584–0.745，feature deformation norm 明显高于 R1。
- R3 门控均值约 0.4998，按周期均值标准差约 0.00013，低于 prompt 规定的 0.01 near-static 阈值；应报告为**近静态门控**。门控与 raw deformation 的总体描述性相关约 0.250，与早期 SOH slope 约 0.265；这不是机理识别证据。
- 逐 horizon 和分层结果仅作 post-hoc 描述，未用于改选模型。R3 的改善分布在不同 horizon 和折上并不一致。

## 对 prompt 问题的直接回答

1. R0 是否复现/复用 N1A-V4/N2-C0：**是，复用已锁定结果**。
2. R2 是否击败 R1：平均值为正，但仅 1/4 折，**未通过 Gate D**。
3. deformation 信息是否得到支持：**没有得到预注册门槛支持**。
4. R3 是否击败 R2：**是，4/4 折且平均 +0.04441 pp**。
5. R3 是否击败 R1：平均 +0.10706 pp，3/4 折。
6. R3 是否击败真实强基线 R0：**否**，平均 -0.03219 pp。
7. R3 击败 R0 的折数：**1/4**（RWTH）。
8. 增益是否足以承担额外复杂度：**不足**，因为最终晋级门槛失败。
9. 增益是否能归因于参数量：R3 active 参数比 R0 少约 0.56%，不能用“显著增宽”解释；但这不构成 R3 的预测优势证据。
10. delta 分支是否非平凡：**是，表示诊断支持非同一分支**。
11. adaptive gate 是否动态：**近静态**，没有支持阶段性或机理性解释。
12. R3 在哪些 horizon 帮助：存在局部 horizon 改善，但未形成跨折一致的全局模式，不能反向改变模型选择。
13. 哪些折改善/退化：相对 R0，HUST -0.089435 pp、ISU_ILCC -0.011189 pp、RWTH +0.073518 pp、MATR -0.101641 pp。
14. active 参数和运行开销：R3 686,944 active 参数，平均单折约 17.63 s；R0 为 690,784 active 参数、29.91 s，受 R0 复用/记录方式影响，时间不可作严格硬件效率结论。
15. R3 是否成为 N3 battery-specific encoder：**不应成为锁定 encoder**。
16. 保留的 backbone：**R0 Global Conv baseline（N1A-V4/N2-C0）**。
17. 下一阶段：不要在“R3 已解决 encoder”前提下进入 backbone 特化；应以 R0 为 backbone，另行预注册 Transformer/Mamba/TSFM 比较，或先针对跨折不稳定性设计新的 encoder 控制实验。

## 最终状态

**N2R_LOCAL_GAIN_ONLY**

R3 的 adaptive fusion 相对 R2 有局部稳定改善，但未通过 R0 promotion gate。该结论只适用于当前单种子开发协议；多种子确认仍未执行。
