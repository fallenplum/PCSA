# EO-DDSSM 最终验证协议

本协议记录 `fallenplum/PCSA` 在分支 `codex/eo-ddssm-final-validation` 上实际执行的《FreeSpectrum 消融 + P3 十域单种子 LODO》零泄漏完整合同与密码学核验结果。

## 1. 实验矩阵与执行锁

执行锁文件：`FINAL_VALIDATION_EXECUTION_LOCK.json`（`lock_sha256 = d793845a799766c175e4a4a26ca8beb872dbf525666e26aebf23b130fdfc704e`，对应实现提交 `713a476a91025ba8561a319aaa0ad923ecfcbb1f`）。

1. **实验 A（FreeSpectrum 消融，2 域 × 2 种子）**：
   - 覆盖 `ISU_ILCC` 与 `MATR`，种子 `2024`、`1234`。
   - `Route-10-FixedSpectrum`（`101459` 参数）：通过复用门审核后复用 P1-B1 已封存 4 个完整监督 checkpoint（`source_val_replay_diff = 0.0`）。
   - `Route-10-FreeSpectrum`（`101463` 参数）：从正式随机初始化全新训练 4 个单元，不使用 P1-B4 时间截断权重或冒烟测试权重。
2. **实验 B（P3 十域单种子 LODO，`seed=2024`，576 颗电池）**：
   - 十个目标域严格按协议固定为 `CALCE, HUST, ISU_ILCC, MATR, MICH, RWTH, SNL, Stanford_2, Tongji, UL_PUR`（不拆分 `Tongji`）。
   - 复用通过复用门检验的 `ISU_ILCC__Route-10__2024` 与 `MATR__Route-10__2024`。
   - 其余 8 个 LODO 折全部按独立 9 域源训练集重新执行 `source-train-only` 标准化、物理标定与 R1 static cache 构建，并从正式初始化全新训练。

## 2. 十域 EO 输入构建与复用门核验

- 所有 10 折数据构建记录于 `P3_DATA_IDENTITY_AUDIT.csv` 与 `P3_SOURCE_PREP_SUMMARY.json`，训练前严格锁定 `pre_seal_target_reads = 0`。
- 每一折均从 PCSA canonical corpus 获取 `soh_trajectory` 与 `trajectory_mask`，仅使用 P0 bridge archive 提供 `processed_ordinal_index` 到容量状态的序数支持映射，并与历史 `ISU_ILCC`、`MATR` R1 缓存及校准边界逐项比对（`max_cal_diff = 0.0`，`max_cache_diff = 0.0`）。
- 源支持边界按每折 9 域 `source-train` 独立复算（见 `P3_SOURCE_SUPPORT_AUDIT.csv`）：`ISU_ILCC` 折因留出了唯一含超过 3200 圈长寿命电池的目标域，其稀疏/稠密支持边界为 `3187 / 3197`（源验证最大稠密支持为 `2178`）；其余 9 折 `source-train` 均包含 `ISU_ILCC`，故稀疏/稠密支持边界均为 `4884 / 4904`（源验证为 `3558`）。

## 3. 联合源封存与单次目标访问门

1. **训练与选模阶段**：`target_reads = 0`，`target_optimizer_updates = 0`。全部 12 个新增训练单元与 4 个复用单元在仅访问各自 `source-val` 的条件下完成验证曲线记录与 checkpoint 选模。
2. **联合源封存**：运行 `scripts/eo_ddssm_final_validation/trainer.py seal` 生成 `FINAL_VALIDATION_SOURCE_SEAL.json`（`seal_sha256 = 214bbb04b053f82cfe18486a0435eb18b65b3faf61fa81c8a2a7f69294f936d5`）：
   - `status = "ALL_FINAL_VALIDATION_SOURCE_SELECTIONS_SEALED"`
   - `new_trained_units = 12`，`reused_units = 4`，`pre_seal_target_reads = 0`，`target_optimizer_updates = 0`
   - `max_independent_source_replay_diff = 0.0`（均 `<= 1e-10`）
3. **单次后封存目标评价**：在验证源封存 SHA 后，仅开启一轮 10 域目标角色推理与评分（`FINAL_VALIDATION_TARGET_GATE.json`，`FINAL_VALIDATION_EVAL_RECEIPT.json`）：
   - `post_seal_target_roles_opened = 10`，`predictions_count = 16`，`target_optimizer_updates = 0`
   - `max_mse_identity_gap = 1.3877787807814457e-17`（严格验证 `traj_MSE = anchor_MSE + change_MSE + cross_term`）
   - `max_certified_scorer_diff = 0.0`（与历史认证评分器完全一致）
   - `max_p1b1_cross_gpu_replay_diff = 4.089692035691428e-06`（复用 4 个 P1-B1 控制组从 RTX A6000 迁移至本地 RTX 4060 FP32 推理的归约序差异，预测数组最大元素差 `2.21e-05`）
4. **单向原则**：目标域评估后未执行任何模型重训、重选、超参数调整或预测改写。

## 4. 公平对比与认证评分规则

- 主表对比统一锁定 `seed=2024`、`full` 窗口及全 10 域 576 颗电池（见 `P3_BASELINE_COMPARABILITY.csv`）。
- 12 个历史可比 `VIQ-only` baseline 均标记为 `TASK_MATCHED_TRAINING_DIFFERENT`，直接由历史 390 单元认证归档核验（在全 576 颗电池上复算差异 `<= 3.55e-15`）。
- 按协议第 5.2 条严格排除已废弃前代模型 `SR-111` 与欠训练的 `TimeMixerPP-VIQ (native_budget_v1)`（仅保留认证修复版 `time_batched_v2`）。
- 严格区分等域均值（Equal-Domain Mean）、全电池宏平均（576-cell Macro MAPE）、点平均（Point MAPE）及不同域数子窗口（`near`, `mid`, `far800`, `far1000`, `tail`, `inside_source_query_range`, `outside_source_query_range`），小样本域（`UL_PUR` n=2，`CALCE` n=5）均显式标注统计不确定性。
