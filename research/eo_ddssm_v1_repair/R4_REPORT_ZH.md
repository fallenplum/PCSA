# EO-DDSSM V1 · R4 rev2 正式训练与训后闭环干预报告

> 状态：**R4 COMPLETE**（16/16 源单元完成，封存通过，16 个目标预测与统一评分、独立复算通过）；**POSTFIT_DIAGNOSTICS = COMPLETE**（8 个物理单元全部覆盖）。
> 固定门槛结论：**PASS_DEV_SCREEN**。这只是预先登记的两域开发队列筛选，**不**证明十域泛化，也**不**证明优于外部强基线。

## 1. 研究动机与实际结构

- 起点为已推送的 R3 rev2 PASS 提交 `451beed0e9bd606bfa332e1db31c7090ab7e46fc`，R1/R2/R3 代码与回执未改动（见第 10 节）。
- 四臂 2×2 结构（模型、损失、数据、预算、实验矩阵均沿用 R3 冻结实现，直接使用 `EODDSSMModel(arm, calibration, seed=seed)`）：

| Arm | 圈内 Module 1 | 跨记录 Module 2 | R3 总有效参数 |
|---|---|---|---:|
| M00 | 普通 32 维选择性 ZOH SSM + 因果电压头 | 两层 64 维全耗散 SSM | 104659 |
| M10 | R2 物理闭环观测器 + 有序读出 | 两层 64 维全耗散 SSM | 101459 |
| M01 | 同 M00 | 两层 64 维（32 耗散 + 32 非负累积） | 104659 |
| M11 | 同 M10 | 同 M01 | 101459 |

- 物理臂保留共同 20 维记录字段（含相对电量跨度等），因此是“限定旁路的结构对照”，不是纯物理模型。
- 评价口径：ISU_ILCC 142 颗、MATR 103 颗，共 245 颗；主指标为 MAPE，百分点（pp）差值正值 = 改善（M00 − Mxx）。

## 2. 16 单元真实完成状态

- 16/16 `COMPLETE`，`resume_count` 全为 0，源执行审计 `R4_SOURCE_EXECUTION_AUDIT.json`：`completed_units=16`，`target_reads=0`。
- 实际步数：11 个单元 2500 步（ISU_ILCC 全部 8 个、MATR 的 M01 两 seed 与 M10/2024），MATR M00/2024 与 M11/2024 为 3500 步，MATR M10/1234 与 M11/1234 为 3200 步，MATR M00/1234 跑满 4000 步（`max_steps_4000`，best_update 3800）；其余均为早停（patience 10，起点 1500，最早 2500）。各臂因早停实际更新数不同，监督总量不完全相等，未声称相等。
- 选定 checkpoint 的 source clean K100 point MAPE 范围：2.431%（ISU_ILCC M10/2024）至 4.947%（ISU_ILCC M01/1234）。完整逐单元数据见 `TRAINING_COST.csv`。
- 执行环境：16 个单元在远端服务器 5 张 NVIDIA RTX A6000 上并行（每卡 3–4 个进程）；FP32，TF32 关闭。单元总耗时 1143–2541 s（训练 + 验证 + IO）。峰值显存：M00/M01 约 1344.9 MB allocated，M10/M11 约 434.8 MB。并行共享 GPU，单元耗时不能直接外推为单卡独占速度。
- 源 checkpoint 与预测由远端回传至本地，216 个文件的 SHA256 与远端清单逐一核对，0 个不一致；封存、目标预测与评分均在本地完成，目标数据从未上传远端。

## 3. 封存与目标访问

- `seal_sha256`：`b876bc159cb9b0a2ef533b48d19ffbf43d699a1d6bbf5f35b70dad61a0ba11b9`；`lock_sha256`：`c5562cebd48d6a742ac9c1360379ecc56497e6621a3ee8fc3755887fa7facec3`。
- `R4_TARGET_ACCESS_GATE.json`：`pre_seal_target_reads=0`，`post_seal_target_roles_opened=2`，`predictions_count=16`，`target_optimizer_updates=0`，状态 `OPENED_AFTER_ALL_16_SOURCE_SEALED`。
- `R4_INDEPENDENT_SCORE_REPLAY.json`：状态 `VERIFIED`，源 16 单元与目标 16 单元均已独立重放，最大绝对差 0.0（容差 1e-10）。

## 4. 四臂主结果（目标域，245 颗，两 seed 配对平均）

等域（两域等权）full MAPE（%）：

| Arm | full | near | mid | far800 | far1000 | tail |
|---|---:|---:|---:|---:|---:|---:|
| M00 | 11.966 | 10.314 | 11.875 | 13.620 | 13.864 | 11.891 |
| M10 | 6.960 | 5.820 | 6.537 | 8.767 | 9.034 | 8.195 |
| M01 | 11.247 | 10.646 | 10.720 | 12.837 | 13.172 | 12.492 |
| M11 | 7.450 | 5.710 | 6.810 | 9.514 | 9.881 | 8.715 |

分域 full MAPE（%）：

| Arm | ISU_ILCC | MATR |
|---|---:|---:|
| M00 | 9.154 | 14.777 |
| M10 | 8.050 | 5.870 |
| M01 | 9.287 | 13.207 |
| M11 | 7.370 | 7.530 |

分域分 seed full MAPE（%）（seed 2024 / 1234）：

| Arm | ISU_ILCC | MATR |
|---|---|---|
| M00 | 10.128 / 8.181 | 14.253 / 15.302 |
| M10 | 8.681 / 7.420 | 4.761 / 6.979 |
| M01 | 10.466 / 8.107 | 13.532 / 12.882 |
| M11 | 8.207 / 6.533 | 8.446 / 6.614 |

要点：
- 物理闭环观测器（M00→M10、M01→M11）带来主要改善；M10 在等域 full 上优于 M11（差 0.490 pp）。
- 域间不均：MATR 上 M11（7.530）明显差于 M10（5.870），seed 2024 的 MATR 上 M11 为 8.446 对 M10 的 4.761；ISU_ILCC 上则是 M11 最好（7.370）。M11 在 MATR 上的表现不稳定，不能写成“双模块一致更好”。
- 全 245 颗主表始终保留；逐电池改善/恶化数见 `CANDIDATE_COMPARISONS.csv`。

## 5. 固定门槛（`R4_DECISION.json`，M00 − M11）

| 门槛 | 阈值 | 实测 | 结果 |
|---|---|---:|---|
| 1 等域 full MAPE 增益 | ≥ 0.10 pp | 4.516 | PASS |
| 2 两域配对 seed full 均 > 0 | > 0 | ISU_ILCC 1.784；MATR 7.247 | PASS |
| 3 四个 fold×seed 中至少 3 个 > 0 | ≥ 3/4 | 4/4（ISU 1234: 1.648；ISU 2024: 1.920；MATR 1234: 8.688；MATR 2024: 5.806） | PASS |
| 4 等域 tail MAPE 增益 | ≥ −0.20 pp | 3.175 | PASS |

决策：**PASS_DEV_SCREEN**。逐窗口等域增益（M00 − M11）：full 4.516、near 4.604、mid 5.066、far800 4.107、far1000 3.983、tail 3.175；full 上 195 颗改善、50 颗恶化（配对 seed 均值）。

## 6. 两个模块的条件效应与交互（等域 full，pp，正 = 改善）

| 效应 | 值 |
|---|---:|
| 物理观测器 | 在 M00 基线上 M00−M10 = 5.006 |
| 物理观测器 | 在 M01 基线上 M01−M11 = 3.797 |
| 物理主效应 | 4.401 |
| 有序读出/累积模块 | 在 M00 基线上 M00−M01 = 0.719 |
| 有序读出/累积模块 | 在物理基线上 M10−M11 = −0.490 |
| 累积模块主效应 | 0.115 |
| 交互（M10+M01−M11−M00） | −1.209 |

- 累积模块（Module 2）在普通臂上有小幅增益，在物理臂上为负（full），交互为负：两模块增益不叠加。near 窗口上累积模块在普通臂为负（−0.332），说明其效应依赖窗口与基底。
- 同电池 near/tail（两窗口均有合法支持的 61 颗）M00−M11：near 增益 6.246、tail 增益 3.175，有 7 颗近/尾符号相反。

## 7. 锚点与变化量诊断（离线，合法交集；真实锚点不用于预测）

等域，paired seed 平均：

| Arm | anchor_K100 MAPE（233 颗） | change_full MAE | change_tail MAE（59 颗） |
|---|---:|---:|---:|
| M00 | 9.455 | 0.0350 | 0.0588 |
| M10 | 5.556 | 0.0349 | 0.0535 |
| M01 | 10.845 | 0.0344 | 0.0544 |
| M11 | 5.264 | 0.0349 | 0.0593 |

- 四臂的变化量 MAE（full）几乎相同（0.0344–0.0350），而锚点 MAPE 差别很大（5.264–10.845）。因此 M00/M01 与 M10/M11 的 full MAPE 差异在很大程度上来自锚点（起始水平）误差，而不是未来衰退形状的预测；这限制了对“物理机制改善长期预测”的归因。
- 观测器与交叉诊断见 `OBSERVER_DIAGNOSTICS.csv`（τ/R/G 饱和率、γ、模式权重等）。

## 8. 训后零更新联合置零干预（Section 7.1，`POSTFIT_DIAGNOSTICS = COMPLETE`）

- 在 8 个物理单元（M10/M11 × ISU_ILCC/MATR × 2024/1234）的 selected checkpoint 上，零更新地同时屏蔽 `delta_z_read[5]`、`innovation_dynamic/sV[1]` 与记录级 `log1p(E_total)[10]`，其余输入、权重、参考与五参数生成器不变。回执：`optimizer_updates=0`，`model_weights_mutated=false`，各单元 checkpoint 与模型状态 SHA 前后相同。
- 约定：D_MAPE = MAPE_zero − MAPE_full，正值 = 置零后更差（即这些通道对预测有正向条件效用）。

等域 D_MAPE（pp，full 窗口）：

| Arm | source_val_clean | source_val_masked | target_clean |
|---|---:|---:|---:|
| M10 | +3.707 | +3.712 | +0.488 |
| M11 | +3.853 | +3.918 | +0.439 |

目标域分域 D_MAPE（full，pp）：

| Arm | ISU_ILCC | MATR |
|---|---:|---:|
| M10 | +1.819 | −0.844 |
| M11 | +1.875 | −0.997 |

- 源验证上置零显著恶化（约 +3.7–3.9 pp），说明训练好的物理臂确实依赖这些通道；但在目标域上，等域平均效应仅 +0.44–0.49 pp，且在 MATR 上置零反而使 MAPE 变好（−0.84/−1.00 pp）。目标 tail 窗口等域 D_MAPE 为 M10 −0.232、M11 −0.517（置零后更好）。
- 解释边界：这是对已训练预测器的输入通道敏感度，不是物理机理的因果证据；源与目标差异说明这些通道在 MATR 上可能引入分布偏移，或其作用与域有关。逐视图、分 seed、分窗口明细见 `POSTFIT_FEEDBACK_INTERVENTION.csv`、`POSTFIT_FEEDBACK_SENSITIVITY.csv`、`POSTFIT_FEATURE_SCALE.csv`。

## 9. 外部基线匹配（`EXTERNAL_BASELINE_MATCH.csv`）

- Mamba3-Direct 与 TimeMixerPP-VIQ 在封存后核验，状态均为 **NOT_MATCHED**：历史为十域 LODO（9 个源域对本次 2 域源队列）、seed 为 1234/2024/31415、仅干净数据训练且无 0.1·L_V 辅助项，协议不同，只作历史背景，不作同口径比较。
- 背景数值（full MAPE，%，seed 1234 / 2024）：Mamba3-Direct ISU_ILCC 8.309 / 8.236，MATR 13.460 / 14.682；TimeMixerPP-VIQ ISU_ILCC 8.627 / 9.028，MATR 3.801 / 3.929。
- 需如实说明：TimeMixerPP-VIQ 在 MATR 上的历史背景数值（3.8–3.9%）低于本次四个臂的 MATR 数值（5.870–14.777%）。由于协议未匹配，不能据此判断优劣，也不能声称本方法优于外部基线。

## 10. 工程说明与完整性

- 轻量执行器验收（`tests/test_eo_ddssm_v1_r4.py`，5 项）：锁身份与篡改/角色门禁、seal 门禁与 patience 规则、FAIR cursor 与原子恢复一致性（含损坏拒绝）、聚合/因子分析/决策数学、训后置零不变性。合成测试的 2 步更新不计入正式单元，使用临时目录且不保留权重。
- 中途修复：`run_r4.py` 的 lineage 校验最初遗漏 R3 的监督覆盖/分块两张表的哈希登记，在生成执行锁之前已补全并重新验证，未影响任何训练或数据。
- **已知缺陷（如实披露）**：`evaluate_r4.py` 最后一行打印摘要时缺少 `import json`，在 `SCORING_RECEIPT.json` 写出之后抛出 `NameError`，进程退出码为 1。所有结果 CSV、`R4_DECISION.json`、`R4_INDEPENDENT_SCORE_REPLAY.json`、后验诊断收据与 `SCORING_RECEIPT.json` 均已在此之前写出。由于 `evaluate_r4.py` 的哈希已写入执行锁，不能在锁内修改，故保持原样且未改写任何结果；该缺陷仅影响终端摘要打印。
- 同分支 R1/R2/R3 代码、测试与回执：未修改（`git status` 仅显示 R4 新增文件）。

## 11. 优势、局限与下一步建议

- 优势：物理闭环观测器在两域上相对 M00 一致降低 full MAPE（4/4 fold×seed 为正），同时 tail 未恶化；主要差异来自更低的起始水平（anchor）误差。
- 局限：仅两域、两 seed、开发队列筛选；M11 在 MATR 上不稳定，累积模块在物理臂上无增益且交互为负；后验置零在目标域效应小且在 MATR 为负；外部基线未匹配，TimeMixerPP-VIQ 的历史 MATR 背景数值更低。
- 未验证：十域泛化、同口径外部基线比较、物理机理因果、锚点误差来源的进一步分解。
- 建议（需用户决策，本次不自动启动）：先分析为何 MATR 上 M11 弱于 M10 及置零反而更好（域依赖通道），再决定是否启动新的、预先登记的候选与更多域；不在本锁内混跑新训练。

## 12. 公开工件

- `research/eo_ddssm_v1_repair/`：`R4_SOURCE_EXECUTION_LOCK.json`、`R4_SOURCE_EXECUTION_AUDIT.json`、`R4_SOURCE_SELECTIONS_SEALED.json`、`R4_TARGET_ACCESS_GATE.json`、`R4_INDEPENDENT_SCORE_REPLAY.json`、`R4_DECISION.json`、`R4_POSTFIT_DIAGNOSTIC_LOCK.json`、`R4_POSTFIT_DIAGNOSTIC_RECEIPT.json`、`R4_REPORT_ZH.md`。
- `results/eo_ddssm_v1_repair/r4/`：全部聚合 CSV 与 `SCORING_RECEIPT.json`（输出 SHA 登记于回执）。
- 私有（不入 Git）：`.cache/eo_ddssm_v1_repair/r4/` 下的 fits、预测与诊断缓存。
