# CSGEL Stage 1：数据质量准入、Quantile-VRCSS 预检与因果门禁审计

## 1. 数据隔离与审计范围

- **严格白名单准入**：仅扫描认证 `train (578)` 与 `val (183)` 合计 **`761`** 颗原始 `.pkl`，`test_accessed = False`（`171` 颗封存 test 零读取）。

## 2. 四项专项数据质量核查结论

### 2.1 `Tongji c132` (`Tongji2_CY45-05`, `train n=24`) 温度元数据核实
- 逐文件扫描全部 `24` 颗 `Tongji c132` 原始 `.pkl`：`cycle_data[*]['temperature_in_C']` 全部缺失（`raw_sensor_temp_cycles = 0`），顶层字典亦无任何温度字段（`has_top_level_temp_key = False`），`meta['temp_med_c_le100']` 与 `d3_causal_temp_notest.npz` 均为 `NaN`。
- **结论与处理**：唯一出现 `45` 的来源是文件名中的标签 `CY45-05`（非传感器实测与非正式温度元数据字段）。严格遵循“无法从传感器或规范元数据确认时标记缺失、绝不猜测”的原则，**继续保持 `Tongji c132` 因果温度为缺失（`NaN`, `temp_is_finite = 0.0`），训练/推理统一采用外层源域稳健统计量插补**。

### 2.2 True-EOL (`right_censored == False`) 但末端 `SOH > 0.85` 电芯核查
- 全量 `761` 颗电池中，所有 `True-EOL` 电芯仅有以下 **`2`** 颗满足末端 `SOH > 0.85`：
  - **`ISU-ILCC_G21C3.pkl`** (`train`, `ISU_ILCC`, `ac=260`): `eol_orig=449`, `end_soh=0.9445`, `n_raw_cycles=737`。第 `447` 圈仍正常放电（`Qd_max=0.23612`, `I_min=-0.125`）；随后出现连续 **`38`** 圈零容量采集断档（`Qd_max=0.0`, `I_min=I_max=0.0`），致使原 V10 规则将断档前两圈（`c=449`）误判为 80% 真实 EOL；断档后于第 **`486`** 圈重新恢复正常完整循环（共恢复 `252` 圈合法放电），并在原文件后续实测中于第 **`634`** 圈才真正连续两圈跌破 `80%`。
  - **`ISU-ILCC_G43C3.pkl`** (`train`, `ISU_ILCC`, `ac=317`): `eol_orig=994`, `end_soh=0.9839`, `n_raw_cycles=16463`。第 `992` 圈仍正常放电（`Qd_max=0.09989`, `I_min=-0.5807`）；随后出现连续 **`135`** 圈零容量采集断档（`Qd_max=0.0`, `I_min=I_max=0.0`），致使原 V10 规则将断档前两圈（`c=994`）误判为 80% 真实 EOL；断档后于第 **`1128`** 圈重新恢复正常完整循环（共恢复 `15336` 圈合法放电），并在原文件后续实测中于第 **`2541`** 圈才真正连续两圈跌破 `80%`。
- **病因判定与 `DQ-Corrected` 修正**：`G21C3`（断档 `c=448..485`，真 `80%` 在 `c=634`）与 `G43C3`（断档 `c=993..1127`，真 `80%` 在 `c=2541`）**均非电化学突发失效，而是中期采集断档导致原流程过早触发虚假 `eol=449/994` 且截断后续观测**。
- **修正规则**：在 `DQ-Corrected` 口径下，保留二者完全合法的前段轨迹（`1..447` 与 `1..992`）参与主实验评估，同时将二者修正为**右删失前段**（`rc_dq=True, eol_dq=447/992`，从 `810` 对 `True-EOL` 寿命排序中剔除虚假 `449/994` 标签；另记录将二者按实测 `634/2541` 更新后的 810 对对照）。

### 2.3 单位、符号、循环编号及采集故障全局扫描
- 扫描 `761` 颗电池全部循环：`dup_cnum=0`、`nonmono_cnum=0`、`q_extreme_hi=0`（无全局单位错位或乱序循环）；共发现 **`45`** 颗电芯存在局部循环传感器故障：
  - `RWTH`（`35` 颗，`cn >= 290` 后期循环）：单圈出现 `-250 ~ -355 Ah` 计数器归零/溢出跳变，早期 `1..100` 均正常；
  - `MATR_b1c18.pkl`（`cn=48..51`）、`SNL` `3` 颗 train + `1` 颗 val、`Tongji3_CY25-05_4--2.pkl`（`cn=964`）：个别循环出现 `<0.5V` 或 `>6.0V` 瞬时电压毛刺（最高 `6.608V`）。

### 2.4 冻结 Clean-Core 准入规则与名单计数
- R1: Exclude confirmed acquisition-fault / dead-zero termination cells flagged by True-EOL with terminal SOH > 0.85 and zero post-termination Qd/current (ISU-ILCC_G21C3.pkl, ISU-ILCC_G43C3.pkl) — note their pre-fault prefix/trajectories remain legal in Full-LODO!
- R2: Exclude cells with non-monotonic or duplicate cycle numbering, extreme capacity artifacts (Qd > 20x Q_nom), or invalid early voltage quantile references (dp_valid_S100 == False).
- R3: Strictly FORBID excluding any complete dataset, RPT cells, valid right-censored cells, irregular rebound curves, or high-error cells.
- **准入统计**：`train` Clean-Core = **`537/578`**（分域：`{'CALCE': '5/5', 'HUST': '44/44', 'ISU_ILCC': '140/142', 'MATR': '102/103', 'MICH': '30/30', 'RWTH': '13/48', 'SNL': '31/34', 'Stanford_2': '101/101', 'Tongji': '69/69', 'UL_PUR': '2/2'}`）；`val` Clean-Core = **`181/183`**（分域：`{'CALCE': '4/4', 'HUST': '18/18', 'ISU_ILCC': '44/44', 'MATR': '36/36', 'SNL': '9/10', 'Stanford_2': '41/41', 'Tongji': '29/30'}`）。**10 个训练域与 7 个验证域 100% 保留，零整域剔除**。

## 3. Quantile-VRCSS 预检与分位桶 vs 等宽桶对比
- **`train (578)`**：`edges_ok=100.0%`, `eff_rank_mean=7.891`, `dup_edges=7.96%`, `cons_err_p50=0.0`, `cons_err_p99=4e-07`, `neg_bins=0`, `ref_balance_max_dev=0.00556`。
  - 归一化香农熵均值：旧等宽桶 **`0.7679`** -> 分位桶 **`0.9904`**；前缀覆盖率 (`S=10/25/50/100`) = `100.0% / 100.0% / 100.0% / 100.0%`。
- **`val (183)`**：`edges_ok=100.0%`, `eff_rank_mean=8.0`, `dup_edges=0.0%`, `cons_err_p50=0.0`, `cons_err_p99=4e-07`, `neg_bins=0`, `ref_balance_max_dev=0.00123`。
  - 归一化香农熵均值：旧等宽桶 **`0.7921`** -> 分位桶 **`0.9998`**；前缀覆盖率 (`S=10/25/50/100`) = `100.0% / 100.0% / 100.0% / 100.0%`。

## 4. 因果硬门禁回执
- 对来自不同数据集的 `8` 颗代表性电芯在所有 `S in {10, 25, 50, 100}` 处对未来周期 (`> S`) 的 `V / I / Q / T`、未来 `SOH` 与 `EOL` 施加 `+9.9` / 置 `False` 极端扰动并重新提取全部早期输入（`b7`, `p_ref`, `Δp(S)`）：**`max|diff| = 2.220e-16 <= 1e-7`（PASS）**。
- 全量 `761` 颗电芯 `a_1` 有限率 `100.0%`。
