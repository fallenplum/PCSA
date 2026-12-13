# Phase Baselines-9 Fix & Extension：176K 最终主表修正、审计闭环与重点基线补齐报告

> **协议与红线回执**：
> - **数据划分与封存**：BatteryLife `V10`，官方 `Liion_split_seed2024`（`Train_578 → VAL_183`），`S ∈ {10, 25, 50, 100}`，`seed ∈ {42, 2024}`。全程严格封存 `Test_171`（所有脚本与缓存 `test_accessed: false`）。
> - **零重训红线**：主模型锁定最终认证版 **`ElectroSSM (176K)`**（即 `7f7dc6b` 中的 `ElectroSSM-Lite`，`176,042` 训练参数 / `170,788` 活跃推理参数），9 个已有基线全部零重训直接复用认证 `.npz` 预测制品；仅在 Stage 2A 新增官方仓库现成的 Batch C 基线 **`DLinear`** 与 **`ConvTimeNet`**（各 2 个种子）。
> - **因果断言**：全部 12 个模型在 `VAL_183` 上对 `c > S` 未来循环注入高斯噪声，输出最大绝对差异均为 **`0.00e+00 < 1e-6`**（`PASS`）。

---

## 1. 最终 12 模型统一主表（主模型切换至认证 `ElectroSSM 176K`）

`ElectroSSM (176K)` 预测制品 SHA256 核验与 `electrossm_lite_artifacts_manifest.json` 100% 一致（`s42: 19afcd9a...`, `s2024: b599ca01...`），精确复现 `Cell Change MSE = 0.0005733`、`Point MAPE = 1.8820%`、`Macro MSE = 0.0005115`。

| 排名 | 模型 | 来源标记 (`Source Type`) | Total Params | Active Params | Cell Change MSE (↓) | Seed 42 / 2024 | Point MAPE (↓) | MacroDS MSE (↓) | ElectroSSM 相对降幅 | 7 域胜率 |
|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| **1** | **ElectroSSM (176K)** | **Proposed (176K)** | **176,042** | **170,788** | **0.0005733** | 0.0005700 / 0.0005767 | **1.8820%** | **0.0005115** | **—** | **—** |
| 2 | PG-LSTM | Implemented Baseline | 295,554 | 295,554 | 0.0007385 | 0.0007451 / 0.0007318 | 2.1198% | 0.0006485 | **+22.36%** | 6/7 |
| 3 | CPMLP | Official Code (BMF Repo) | 2,796,168 | 2,795,912 | 0.0008057 | 0.0007968 / 0.0008146 | 2.1723% | 0.0007378 | **+28.84%** | 6/7 |
| 4 | CPTransformer | Official Code (BMF Repo) | 128,655,376 | 64,650,120 | 0.0008323 | 0.0008175 / 0.0008471 | 2.2151% | 0.0008077 | **+31.11%** | 7/7 |
| 5 | BatteryMFormer (Full) | Official Code (BMF Repo) | 24,422,675 | 5,126,025 | 0.0008362 | 0.0008499 / 0.0008226 | 2.1644% | 0.0007819 | **+31.44%** | 7/7 |
| 6 | CP-Mamba | Implemented Baseline | 64,728,440 | 64,728,440 | 0.0008764 | 0.0008711 / 0.0008817 | 2.2631% | 0.0007771 | **+34.58%** | 6/7 |
| 7 | TimeMixer++ | Official Code (BMF Repo) | 113,882,511 | 113,882,511 | 0.0009615 | 0.0009526 / 0.0009704 | 2.3981% | 0.0009138 | **+40.37%** | 7/7 |
| 8 | IC2ML | Official Code (BMF Repo) | 8,572,138 | 8,222,472 | 0.0010560 | 0.0010154 / 0.0010967 | 2.5768% | 0.0009817 | **+45.71%** | 7/7 |
| 9 | PatchTST | Official Code (BMF Repo) | 65,478,536 | 65,478,536 | 0.0011573 | 0.0011172 / 0.0011974 | 2.7312% | 0.0012343 | **+50.46%** | 7/7 |
| 10 | iTransformer | Official Code (BMF Repo) | 6,825,224 | 6,825,224 | 0.0011873 | 0.0011468 / 0.0012278 | 2.7045% | 0.0011438 | **+51.71%** | 7/7 |
| 11 | DLinear *(Batch C)* | Official Code (BMF Repo) | 300,010,004 | 300,010,004 | 0.0030415 | 0.0035813 / 0.0025017 | 4.5328% | 0.0026663 | **+81.15%** | 7/7 |
| 12 | ConvTimeNet *(Batch C)* | Official Code (BMF Repo) | 64,991,186 | 64,991,186 | 0.0112245 | 0.0102837 / 0.0121653 | 7.2609% | 0.0114375 | **+94.89%** | 7/7 |

> **Batch C 异常收敛说明**：
> - **`DLinear`**：在 `current_voltage` 模式下将 `100 × 300 = 30,000` 长度直接线性映射至 `5,000`（单层即 `300M` 参数），在 578 颗电池上第 2 个 epoch 后即严重过拟合（双种子均在 `best_ep=2/52` 早停）。
> - **`ConvTimeNet`**：官方默认启用 `BatchNorm1d (norm='batch')` 与 `deformable=True`；在 `1..100` 多前缀训练时平均约 50% 右侧补零，导致推理 `S=100`（全非零）时出现严重 `BatchNorm` 分布漂移（`S=10` MSE `0.0031` 恶化至 `S=100` MSE `0.0296`）。二者均按官方配置如实汇报，不做私有魔改。

---

## 2. 精确 `eq_cell_chg_mse` 配对 Cluster Bootstrap（10,000 次重采样，95% CI）

逐电芯精确 `eq_cell_chg_mse` 明细已全量导出至 [baseline_final_per_cell.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/baseline_final_per_cell.csv)（所有模型均通过 `|mean(eq_cell_chg_mse[valid]) - overall_cell_change_mse| < 1e-12` 断言）。按老化工况簇进行 10,000 次配对重采样，**`ElectroSSM (176K)` 对全部 11 个基线均达到 95% 严格统计显著（`11/11`, `prob_positive = 100.0%`）**：

| 对比组 (`ElectroSSM 176K vs Baseline`) | 基线 Cell MSE | ElectroSSM Cell MSE | 相对降幅 (%) | 95% CI 下界 (%) | 95% CI 上界 (%) | 显著性 (`95%`) | 胜出电芯占比 |
|---|---:|---:|---:|---:|---:|:---:|---:|
| vs PG-LSTM | 0.0007385 | 0.0005733 | **+22.362%** | +12.875% | +31.747% | **True** | 67.21% |
| vs CPMLP | 0.0008057 | 0.0005733 | **+28.838%** | +17.585% | +39.718% | **True** | 69.40% |
| vs CPTransformer | 0.0008323 | 0.0005733 | **+31.113%** | +20.692% | +41.316% | **True** | 71.04% |
| vs BatteryMFormer (Full) | 0.0008362 | 0.0005733 | **+31.437%** | +21.512% | +40.533% | **True** | 74.86% |
| vs CP-Mamba | 0.0008764 | 0.0005733 | **+34.581%** | +24.439% | +44.293% | **True** | 72.68% |
| vs TimeMixer++ | 0.0009615 | 0.0005733 | **+40.372%** | +29.293% | +50.267% | **True** | 76.50% |
| vs IC2ML | 0.0010560 | 0.0005733 | **+45.708%** | +36.422% | +54.324% | **True** | 80.87% |
| vs PatchTST | 0.0011573 | 0.0005733 | **+50.460%** | +38.576% | +61.322% | **True** | 78.14% |
| vs iTransformer | 0.0011873 | 0.0005733 | **+51.710%** | +42.600% | +60.097% | **True** | 85.79% |
| vs DLinear | 0.0030415 | 0.0005733 | **+81.150%** | +74.902% | +85.489% | **True** | 98.36% |
| vs ConvTimeNet | 0.0112245 | 0.0005733 | **+94.892%** | +92.227% | +96.458% | **True** | 99.45% |

---

## 3. 零重训 `S=10 → 100` 误差反升现象诊断

为排查外部基线在 `S=10 → 100` 观测更多循环时 `Cell Change MSE` 反升的原因，我们在同一有效未来掩码下对 `ElectroSSM (176K)`、`BatteryMFormer (Full)`、`CPTransformer`、`CPMLP` 和 `CP-Mamba` 进行了零重训拆解（完整表见 [s10_to_s100_diagnostic.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/s10_to_s100_diagnostic.csv)）：

| 模型 | 前缀 `S` | Cell Change MSE | Abs SOH MSE | 事后去锚偏移 `ShiftMSE` *(仅诊断)* | 截断处偏差 `\|ŷ(S)-y(S)\|` | 真实变化方差 `Var(Δy)` |
|---|---:|---:|---:|---:|---:|---:|
| **ElectroSSM (176K)** | 10 | 0.0006036 | 0.0006036 | 0.0006036 | **0.00000** | 0.002743 |
| **ElectroSSM (176K)** | 100 | **0.0005585** | **0.0005585** | **0.0005585** | **0.00000** | 0.002387 |
| **BatteryMFormer (Full)** | 10 | 0.0008391 | 0.0008391 | 0.0008623 | 0.00661 | 0.002743 |
| **BatteryMFormer (Full)** | 100 | 0.0008741 *(↑)* | 0.0008741 | **0.0007907** *(↓)* | **0.00909** *(↑)* | 0.002387 |
| **CPTransformer** | 10 | 0.0007761 | 0.0007761 | 0.0007352 | 0.00933 | 0.002743 |
| **CPTransformer** | 100 | 0.0009171 *(↑)* | 0.0009171 | **0.0007241** *(↓)* | **0.01128** *(↑)* | 0.002387 |
| **CPMLP** | 10 | 0.0007606 | 0.0007606 | 0.0007346 | 0.01008 | 0.002743 |
| **CPMLP** | 100 | 0.0008727 *(↑)* | 0.0008727 | **0.0007110** *(↓)* | **0.01155** *(↑)* | 0.002387 |
| **CP-Mamba** | 10 | 0.0008265 | 0.0008265 | 0.0009790 | 0.01407 | 0.002743 |
| **CP-Mamba** | 100 | 0.0009659 *(↑)* | 0.0009659 | 0.0010195 | **0.01857** *(↑)* | 0.002387 |

**核心归因结论（彻底排除对齐代码 Bug）**：
1. **无任何对齐代码错误**：在完全相同的未来掩码下，`Cell Change MSE` 与 `Abs SOH MSE` 在 `S=10, 25, 100` 上数值严格相等（因 `(ŷ(t) - a_S) - (y(t) - a_S) ≡ ŷ(t) - y(t)`），且认证锚点误差 `|a_S - y(S)| = 0.00000`。
2. **真实根因为“无锚绝对 SOH 预测器在 `S=100` 处的截断漂移放大”**：在 `S=10` 时，绝大多数电芯 `SOH ≈ 1.0`，未锚定模型在截断点的偏移较小（`0.0066–0.0101`）；而到 `S=100` 时，不同工况电芯已发生显著分化，未锚定外部基线的截断点偏差同步放大至 `0.0091–0.0186`，且剩余未来轨迹缩短导致恒定偏移在 MSE 中占比骤增。一旦通过纯诊断性的事后去锚偏移（`ShiftMSE = ŷ(t) - ŷ(S) + a_S`）消除该截断偏移，`BatteryMFormer`、`CPTransformer` 和 `CPMLP` 的误差立即恢复 `S=10 → 100` 单调下降！
3. **即使赋予外部基线事后锚定修正，`ElectroSSM (176K)` 在 `S=100` 仍保持 21%–29% 的绝对优势**（`0.0005585` vs `0.0007110 / 0.0007241 / 0.0007907`），证明其领先不仅来自认证锚定，更来自更精准的退化演化动力学表征。

---

## 4. 审计闭环：参数规范、复现差异与 `Qwen3_total.pkl` 封存证明

1. **Total vs Active 参数精确核对**：
   - `ElectroSSM (176K)`：`176,042` Total / `170,788` Active（推理期移除 `5,254` 训练期辅助过电位头）。
   - `BatteryMFormer (Full)`：`24,422,675` Total / `5,126,025` Active（推理期移除 `19,296,650` 仅用于训练重构的 `trajectory_encoder/decoder/life_predictor`）。
   - `CPTransformer`：`128,655,376` Total / `64,650,120` Active（`current_voltage` 模式下不激活 `soh_output_projection / soh_embed`）。
   - `IC2ML`：`8,572,138` Total / `8,222,472` Active（轨迹预测分支不使用 `soh_predictor / norm2 / intraintercycle_embedding / cnn_projection / cross_attention / RUL_predictor`）。
   - `PG-LSTM` 与 `CP-Mamba` 均已显式标记为 **`Implemented Baseline`**。
2. **官方仓库源码与训练配置差异**：
   - 官方 `BatteryMFormer` 仓库精确 commit：`febe174032ad4861fa057b9af23f5bcee8a8fb77`，全部模型源码 SHA256 记录于 [baseline_final_repro_receipt.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/baseline_final_repro_receipt.json)。
   - 配置差异如实记录：单卡 RTX A6000 BF16 autocast（`TimeMixer++` 使用 `64×2=128` 保持等效 batch size）；外部基线沿用官方 `1..100` 密集前缀训练 + `VAL_183` 早停，`ElectroSSM (176K)` 仅用 `S ∈ {10,25,50,100}` 固定 60 epochs 无 VAL 挑轮训练；全部模型在同一认证评估器上对齐评估。
3. **`Qwen3_total.pkl` 封存证明闭环**：
   - 官方静态文本嵌入归档 `data_provider/prompt_embeddings/Qwen3_total.pkl`（`4,695,317 B`，SHA256 `1a35163ba95947a10725ccbf721194dfa06b63752fc5c36e278a81ac6f85368f`，共 1,129 条 `(1, 1024) float32` 静态电池规格与老化工况文本向量，不含任何充放电波形、SOH 或 EOL）。
   - 预处理脚本 `prepare_bmf_v10_cache.py` 严格仅按 `Train_578 + VAL_183 = 761` 白名单索引提取写入 `bmf_v10_cache_notest.npz`（`train_qwen3=[578,1,1024]`, `val_qwen3=[183,1,1024]`, `test_accessed=False`），原始归档未挂载至 GPU 训练服务器，全程零触碰 `Test_171`。
4. **`MAGNet` 与 `PGTL-LSTM` 门禁裁决**：
   - 详见独立书面审计报告 [magnet_pgtl_feasibility_audit.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/magnet_pgtl_feasibility_audit.md)：`MAGNet` 判定为 **`MAGNET_PROTOCOL_GAP`**（滑动窗口 `150/500` 步短预测 + 仅 `(Qd, Ed)` 标量 + 单化学体系 + TDDG 真实剩余寿命依赖，4 项结构性冲突），按红线跳过不魔改；`PGTL-LSTM` 无公开官方仓库且存在目标微调/寿命比例泄露冲突，仅出具书面评估。

---

## 5. 交付文件清单（`reports/phase_baseline_final/`）

- [baseline_final_report.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/baseline_final_report.md) — 本最终审计报告
- [baseline_final_summary.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/baseline_final_summary.csv) — 12 模型统一主表（含 Total/Active Params 与 Source Type）
- [baseline_final_per_prefix.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/baseline_final_per_prefix.csv) — 分前缀 (`S=10,25,50,100`) 明细表
- [baseline_final_per_domain.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/baseline_final_per_domain.csv) — 7 域明细表
- [baseline_final_per_cell.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/baseline_final_per_cell.csv) — 183 颗验证电芯逐电芯 `eq_cell_chg_mse` 明细表
- [baseline_final_paired_bootstrap.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/baseline_final_paired_bootstrap.csv) — 精确 `eq_cell_chg_mse` 配对 Cluster Bootstrap (`10,000` 次，95% CI)
- [s10_to_s100_diagnostic.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/s10_to_s100_diagnostic.csv) — `S=10 → 100` 零重训误差拆解诊断表
- [magnet_pgtl_feasibility_audit.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/magnet_pgtl_feasibility_audit.md) — `MAGNet` 与 `PGTL-LSTM` 可行性体检与协议冲突审计报告
- [baseline_final_repro_receipt.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_final/baseline_final_repro_receipt.json) — 完整源码 SHA256、`Qwen3_total.pkl` 封存证明与制品回执

`PHASE_BASELINE_FINAL_DONE — STOP`
