# P3 协议复核、支持边界口径修正与执行环境披露

> 范围说明：本文档为针对分支 `codex/eo-ddssm-final-validation` 上已封存 P3 结果的只读复核审计。不触发任何新增训练（`target_reads` 不作二次调整，零参数更新），不修改历史预测数组、认证评分窗口或 `P3_BASELINE_COMPARISON.csv` 中的历史成绩。

---

## 1. 基线版本、数据身份与评分协议核查

通过只读脚本 [p3_diagnosis.py](../../scripts/eo_ddssm_final_validation/p3_diagnosis.py) 对 10 折 LODO 目标测试集（576 颗电池，`seed=2024`）进行全量数组重加载、SHA256 校验与认证评分器复算，确认如下：

1. **Baseline 版本核实**：
   - 主对比表 [P3_BASELINE_COMPARISON.csv](P3_BASELINE_COMPARISON.csv) 与 [P3_BASELINE_COMPARABILITY.csv](P3_BASELINE_COMPARABILITY.csv) 中纳入的 `TimeMixerPP-VIQ` 确认为经过时间批校准重训的 **`time_batched_v2`** 版本（参数量 `62,462,025`），已按协议排除欠训的 `native_budget_v1`（43.657%）及已废弃前驱 `SR-111`。
   - 5 个深度分解对比模型（`EO-DDSSM-Route-10` 参数量 `101,459`、`Vanilla-Mamba2-Flow` 参数量 `100,525`、`Mamba3-Direct` 参数量 `177,109`、`Mamba3-Flow` 参数量 `163,349`、`TimeMixerPP-VIQ (time_batched_v2)` 参数量 `62,462,025`）全部通过私有 390 单元清单与认证回放文件 `ARRAY_REPLAY_AUTHENTICATION.json` 的逐折 `archive_sha256` 校验。
2. **数据身份与矩阵形状对齐**：
   - 在全部 10 个目标域上，基线预测压缩包与 [p3_data.py](../../scripts/eo_ddssm_final_validation/p3_data.py) 构造的标准化测试包在电池 `ids` 与 `score_mask` 上完全逐元素一致（`np.array_equal = True`）。
   - 全 10 域、5 模型（`50` 个 `(model, domain)` 组合）在认证 `full` 窗口上的复算 MAPE 与 `P3_BASELINE_COMPARISON.csv` 最大绝对差值 **`max_baseline_cert_diff = 0.0`**。
   - 使用已封存 `EO-DDSSM-Route-10` 权重在 clean target cache 上重新前向推理，预测结果与已封存预测压缩包的最大绝对偏差为 **`1.1920928955078125e-06`**（符合 FP32 推理误差量级）。
   - Anchor / Change / Cross-Term 正交恒等式 `traj_MSE = anchor_MSE + change_MSE + 2 * e_a * change_bias` 在全部窗口上的最大误差 **`max_baseline_id_gap = 5.5511e-17`**。
3. **单种子与小样本协议披露**：
   - P3 十域主实验严格固定为 `seed=2024` 单种子评测，历史部分基线在 3 种子平均上报告的参考值（如 `Background_3Seed_EqualDomain_MAPE`）仅作背景参考。
   - 目标域样本量存在高度不均衡，`UL_PUR`（`N=2`）与 `CALCE`（`N=5`）标注为小样本高不确定性域（见 [P3_PAIRED_STATISTICS.csv](P3_PAIRED_STATISTICS.csv) 中 `small_N_uncertainty_flag=True`）。

---

## 2. `P3_SOURCE_SUPPORT_AUDIT.csv` 稀疏/稠密支持口径说明与精确对账

历史 [P3_SOURCE_SUPPORT_AUDIT.csv](P3_SOURCE_SUPPORT_AUDIT.csv) 保留原文件不变，历史认证窗口（`full`、`near`、`mid`、`far800`、`far1000`、`tail`）定义保持完全不变。针对此前发现的 `ISU_ILCC` 折 `target_outside_sparse_points = 6566` 口径疑问，现给出逐点核实结论：

### 2.1 三套边界计数对比（`ISU_ILCC` 测试集，`N=142`）

在 `ISU_ILCC` 源训练集上：
- 128 点稀疏 `QUERY_RECORDS` 中，最大有监督训练坐标 `source_train_max_supported_query = 3187`；大于 `3187` 的无监督稀疏坐标共有 `47` 个（首个未覆盖坐标为 `3226`）。
- 全长 `[1..5000]` 稠密 `score_mask` 中，最大有监督训练循环为 `source_train_max_dense_score_cycle = 3197`。

通过独立重算 [p3_diagnosis.py](../../scripts/eo_ddssm_final_validation/p3_diagnosis.py) 中的 `compute_support_count_reconciliation()`，三类统计量精确对账如下：

| 统计口径名称 | 边界定义 | 评价网格 | 命中电池数 | 命中点数 | 原 `P3_SOURCE_SUPPORT_AUDIT.csv` 对应栏位及含义说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 稀疏边界切分的**稠密**超支持点数 | 1-based `cycle > 3187`（即 `3188..5000`，0-based 切片 `[3187:]`） | 5000 维稠密 `score_mask` | `11` | `6566` | 原表记作 `target_outside_sparse_cells=11` / `target_outside_sparse_points=6566`（实为按稀疏边界 `3187` 统计的**稠密**评分点数） |
| 稠密边界切分的**稠密**超支持点数 | 1-based `cycle > 3197`（即 `3198..5000`，0-based 切片 `[3197:]`） | 5000 维稠密 `score_mask` | `11` | `6459` | 原表记作 `target_outside_dense_cells=11` / `target_outside_dense_points=6459` |
| 区间差值 `(3187, 3197]` | 1-based `3188..3197`（`3187 < cycle <= 3197`） | 5000 维稠密 `score_mask` | — | `107` | 两套稠密超界点数的精确差值（`6566 - 6459 = 107`） |
| **真实稀疏 Query 超支持点数** | 1-based `cycle > 3187` | 128 点稀疏 `QUERY_RECORDS`（47 个坐标） | **`10`** | **`164`** | 真实落于 128 点稀疏查询网格的超支持电池数与查询点数（此前未单独列示） |

### 2.2 结论与其余 9 域核查

1. **命名口径澄清**：[evaluate_post_seal.py](../../scripts/eo_ddssm_final_validation/evaluate_post_seal.py) 在生成 `P3_SOURCE_SUPPORT_AUDIT.csv` 时，将 0-based 切片 `dense_score_mask[:, max_sq:]`（对应 1-based 循环 `cycle > 3187`，即 `3188..5000`）的点数（`6566`）写入了 `target_outside_sparse_points` 列。因此 `6566` 是“以稀疏训练边界 `3187` 为界线的稠密评分点数”，而非 128 点稀疏查询网格上的点数（后者真实值为 **`164` 点 / `10` 颗电池**）。
2. **`far800` / `far1000` 与 `outside` 重叠核查**：
   - 在 `ISU_ILCC` 上，`outside` 边界位于第 `3187`（稀疏）/ `3197`（稠密）循环，因此 **`far800`（801–1000 圈）与 `far1000`（1001–1500 圈）均完全处于源支持边界内部，与 `outside` 窗口零重叠**；超支持外推点仅分布在 `tail`（2001–5000 圈）尾部。
   - 在其余 9 个 LODO 折（含 `RWTH`、`MATR` 等）上，`source_train_max_supported_query = 4884`，`source_train_max_dense_score_cycle = 4904`，所有目标电池的 `target_outside_sparse_cells = 0`、`target_outside_dense_cells = 0`，均不存在超源时间边界外推重叠。

---

## 3. 实际训练设备与预登记服务器执行要求差异披露

根据 [FINAL_VALIDATION_EXECUTION_LOCK.json](FINAL_VALIDATION_EXECUTION_LOCK.json) 与 [P3_TRAINING_COST.csv](P3_TRAINING_COST.csv) 的运行时审计记录，如实披露实际算力执行情况与初始“服务器 GPU 执行”预登记要求的差异：

1. **实际 GPU 分布**：
   - **2 个复用的 P1-B1 开发折单元**（`ISU_ILCC__Route-10__2024`、`MATR__Route-10__2024`）：在远程服务器 **`NVIDIA RTX A6000`** 上训练封存，经由 Section 3.3 严格复用门控（checkpoint / fit / source_predictions SHA256 与 scaler 一致性）后免重训复用。
   - **8 个扩展域新训单元**（`CALCE`、`HUST`、`MICH`、`RWTH`、`SNL`、`Stanford_2`、`Tongji`、`UL_PUR`，均为 `Route-10`, `seed=2024`）以及 **ExpA `FreeSpectrum` 消融实验**：由于实验阶段远程 GPU 服务器 SSH 连接持续超时，依据执行锁 [FINAL_VALIDATION_EXECUTION_LOCK.json](FINAL_VALIDATION_EXECUTION_LOCK.json) 中登记的回退策略（`hardware_policy`），统一转由本地工作站 **`NVIDIA GeForce RTX 4060 Laptop GPU`** 执行正式训练与测试推理。
2. **数值精度与协议等价性说明**：
   - 所有单元无论在 `RTX A6000` 还是 `RTX 4060 Laptop GPU` 上，均严格锁定 `FP32`、`TF32 off`、相同 FAIR 随机种子映射（`fair_seed_salt=20261030`）、`Effective Batch=32 / Microbatch=8`、`lambda_V=0`、`target_reads=0` 与源验证早停选模协议。
   - 在本轮诊断中对全部 10 折已封存模型执行 clean target replay 时，`max_r10_repro_diff = 1.192e-06`，证实跨会话前向数值完全可复现。尽管如此，不同显卡硬件执行环境差异在此予以显式备案，以便后续多机复核与严格审计对照。
