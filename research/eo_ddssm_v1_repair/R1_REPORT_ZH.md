# EO-DDSSM V1 · R1 rev3 数据几何、静态参考缓存与源训练校准报告

> **阶段边界声明：本阶段新增正式训练 0 次、目标读取 0 次、目标评分 0 次、未生成任何选模封存（`source_selection_sealed = false`）。R1 通过后即止，不实现 R2/R3/R4，不复用旧原型权重。**

## 1. 工件身份与基线核验

- 修复分支：`codex/eo-ddssm-v1-repair`
- 原型基点提交：`ace9a9c347e97582a80e6ca711d655251bff2579`（`codex/eo-ddssm-v1`，已核验为当前分支祖先）
- 指定历史基点：`9796f7ebe6a6d315e845884c0b7b5257a6fee36f`（`codex/electrode-feasible-joint-v1`，已核验为当前分支祖先）
- 历史读取/遮挡/训练/评分依赖文件在修复分支中保持**零修改**，内容 SHA256 与基线完全一致：
  - `scripts/voltage_state_mamba/source_data.py`：`da6609a532b20c3da0ac0fa2147aa0016519104a9a8521c15ec47d0097af1552`
  - `scripts/voltage_state_mamba/voltage.py`（连续 V-block 遮挡规则 `held_voltage_blocks`）：`fb63e46774e03cd955cc7e21de28bddfb2c08e369c6435820ca9812e01d4b7f1`
  - `scripts/voltage_state_mamba/train.py`：`6255ce48d2841724ca079a3cc6b823ea54196904148d36d134d3eef7bf756fed`
  - `scripts/voltage_state_mamba/replay_benchmark_scoring.py`：`f92304b0916e63456a2a5c368647e0e74832f5bffdd49754f6f27e33f973459d`
  - `scripts/shared_degradation_state_v1/data.py`：`5bc9aff9bd8bd5e3bedee6da6debd07ea1170a04bca17f28ab06184fb1f65c76`
  - 历史统一评分器 `scripts/signal_only_4lodo_epo/metrics.py`：`1b9613456328199fff0d99458b7df7a189a3e91a34ddec0320db91dfb7f1dcdc`（已验证可导入且未执行任何目标评分）
- 私有绑定文件 `BINDING_PRIVATE.json` 经 SHA256 校验（`c13b136859bcb2211c13f62d43e2044dd70887fd5c658f01a561851bcaa88fa9`）显式定位并缓存于本地私有忽略目录。
- 旧原型入口 [scripts/eo_ddssm_v1/run.py](../../scripts/eo_ddssm_v1/run.py) 的 `fit_unit` 与 `main`（`check/source/target/all`）已全部显式阻断（抛出 `RuntimeError("BLOCKED: ...")`）。`research/eo_ddssm_v1/` 下的历史文档与原型日志仅作非正式阻塞记录保留；旧 `ISU_ILCC__M00__2024` 与 `M10` 工件保持非正式状态，不予复用。
- 两折源角色严格按原合同读取：`ISU_ILCC` train/val = `392 / 42`，`MATR` train/val = `427 / 46`，128 个查询网格 `round(linspace(101, 5000, 128))` 与原标签支持核验通过，`test` 角色未打开（`target_reads = 0`）。

## 2. 参数无关几何与静态多曲线参考实现

核心代码位于 [scripts/eo_ddssm_v1/geometry.py](../../scripts/eo_ddssm_v1/geometry.py)、[scripts/eo_ddssm_v1/median_ops.py](../../scripts/eo_ddssm_v1/median_ops.py) 与 [scripts/eo_ddssm_v1/r1_pipeline.py](../../scripts/eo_ddssm_v1/r1_pipeline.py)，完全独立于旧 `run.py` 的 232 维分箱 MLP 特征。

### 2.1 物理单位清理与几何张量

1. **先清理再运算**：所有数学运算前，先根据 `point_mask`（及截止 `cutoff` 后清零）和 `isfinite(I) & isfinite(Q)` 构造 `iq_valid`，再用 `where` 将无效位置清零，杜绝 `NaN * 0`。主动遮挡 `V`（`held_v_mask`）仅作用于可见电压，绝不改变 `iq_valid` 与 `I/Q` 几何。
2. **个体固定 `Qref`**：仅从前 20 条记录的 `phase1`（放电）中选取 `iq_valid` 点数 $\ge 2$、至少 2 个不同 `Q` 且跨度 $> 0$ 的记录，计算 `max(Q_valid) - min(Q_valid)` 的中位数（偶数样本取中间两值均值；无绝对跨度门槛以保证尺度协变性）。两折 392+427 颗源训练电池全部有效（`fallback = 0`），仍按合同计算源训练中位数作为 `fallback`（`ISU_ILCC = 1.074216 Ah`，`MATR = 0.275317 Ah`）。
3. **归一化坐标与合法时间边**：`q = (Q - Q_first_valid_phase) / Qref`、`u = I / Qref`（单位 `h^-1`）、`w = u / (1 h^-1)`。仅在同一记录/相位相邻存储位置均 `iq_valid`、同非零电流方向、严格 `dq > 0`、`abs(u_bar) >= 1e-4 h^-1` 且 `dt_h = dq / abs(u_bar)` 有限正值时置 `edge_valid = True`；其余边断开并清零数值，标记 `segment_start`。独立保留每记录 `S_chg`、`S_dis`、`S_chg_valid`、`S_dis_valid`、`integrated_dq`、`integrated_dq_valid`。

### 2.2 静态原始参考与确定性规则

- **候选筛选与双网格**：按时间顺序在前 20 条中每相位独立挑选最早至多 5 条满足 `可见 V 点数 >= 16`、`不同 q 数 >= 4`、`q 跨度 > 0` 的记录；至少 3 条才建立参考。对满足 3-of-M 共同范围 `[grid_lo, grid_hi]` 的相位构造 64 结点主网格 `ref_grid_q` 与 16 结点参数生成器视图 `calib_grid_q`。
- **连续片段与确定性 tie 规则**（登记于 [R1_CACHE_SCHEMA.json](R1_CACHE_SCHEMA.json)）：
  - **片段切分**：相邻位置必须同为 `visible_v_mask` 有效、同非零电流方向且 `q` 非递减（保留量化平台 `dq == 0`，断开 mask 缺口、主动遮挡段、符号断点与 Q reset）。
  - **同曲线多片段在 `q` 上重叠**：固定取最早完整覆盖目标结点的连续片段（起始存储位置最小）。
  - **精确命中与重复 `q`**：取选定片段内最早出现 `q == q_g` 的存储位置 `j0`，记 `idx = (j0, j0)`、`weight = (1.0, 0.0)`。
  - **保守区间支持**：`ref_curve_interval_mask` 仅在相邻两结点 `g` 与 `g+1` 命中同一曲线的**同一连续片段**时置 `True`，防止跨洞或跨片段插值；至少 3 条曲线同时完整覆盖同一区间才置 `ref_common_interval_mask = True`。
- **可微有限中位数原语**：[median_ops.py](../../scripts/eo_ddssm_v1/median_ops.py) 提供无参数 `supported_median(values, mask)`，严格拒绝任何 `NaN/Inf` 输入（含无效槽），有效数 3/4/5 时对 4 条取中间两值均值，少于 3 条输出 `0` 且 `supported = False`。
- **严格排除动态量**：R1 缓存不包含任何 `U_ref`、`z_open`、`z_closed`、`tau/R/G` 或记录 token。

## 3. 源训练校准（仅 clean 源训练集）

统计结果见 [R1_SOURCE_CALIBRATION.json](R1_SOURCE_CALIBRATION.json)（线性分位数 `method="linear"`，零 val/test 参与）：

| 折 | `Qref` fallback (Ah) | `tau_min` (h) | `tau_max` (h) | Phase0 `sV` (V) / `u90` (h^-1) / `R_max` (V·h) / `eps` (V^2) | Phase1 `sV` (V) / `u90` (h^-1) / `R_max` (V·h) / `eps` (V^2) | 16结点 `calib_V` mean / std (V) |
|---|---:|---:|---:|---|---|---|
| `ISU_ILCC` | 1.074216 | 0.002445 | 1.663943 | 0.6062 / 3.8500 / 0.1574 / 0.000919 | 0.7077 / 3.7465 / 0.1889 / 0.001252 | Chg: 3.7083 / 0.3506；Dis: 3.4016 / 0.4206 |
| `MATR` | 0.275317 | 0.002901 | 1.983904 | 0.5624 / 2.7247 / 0.2064 / 0.000791 | 0.6811 / 3.4938 / 0.1949 / 0.001160 | Chg: 3.8795 / 0.2963；Dis: 3.6010 / 0.3631 |

## 4. 两折静态缓存构建与覆盖统计（CPU batch=32）

全部 8 个静态缓存均以 `batch_size = 32` 在 CPU 构建、原子落盘并重载验收（详见 [R1_CACHE_MANIFEST.json](R1_CACHE_MANIFEST.json)）。**注：参考支持率仅反映输入数据覆盖度，不构成任何预测有效性结论。**

| 角色 / 视图 | 电池数 | `Qref` fallback | 参考相位支持率 | 合法时间边 | `dq==0` / `reset` / 缺口断边 | 耗时 (s) | 峰值内存 (MB) |
|---|---:|---:|---:|---:|---|---:|---:|
| `ISU_ILCC__train__clean` | 392 | 0 | 784/784 (100%) | 11,476,594 | 26,414 / 0 / 12,428 | 73.85 | 784.74 |
| `ISU_ILCC__train__masked` | 392 | 0 | 784/784 (100%) | 11,476,594 | 26,414 / 0 / 12,428 | 58.99 | 784.74 |
| `ISU_ILCC__val__clean` | 42 | 0 | 84/84 (100%) | 1,227,414 | 2,933 / 1 / 1,285 | 6.40 | 120.95 |
| `ISU_ILCC__val__masked` | 42 | 0 | 84/84 (100%) | 1,227,414 | 2,933 / 1 / 1,285 | 5.99 | 120.95 |
| `MATR__train__clean` | 427 | 0 | 854/854 (100%) | 12,606,578 | 26,413 / 47 / 3,842 | 65.24 | 845.08 |
| `MATR__train__masked` | 427 | 0 | 854/854 (100%) | 12,606,578 | 26,413 / 47 / 3,842 | 54.96 | 845.08 |
| `MATR__val__clean` | 46 | 0 | 92/92 (100%) | 1,359,590 | 2,933 / 1 / 372 | 5.96 | 120.95 |
| `MATR__val__masked` | 46 | 0 | 92/92 (100%) | 1,359,590 | 2,933 / 1 / 372 | 5.27 | 120.95 |

在真实数据中观察到 `cross_segment_interval_breaks`（如 `ISU_ILCC` train 197 次、`MATR` train 58 次）、`multi_segment_overlap_hits`（41 / 32 次）及 `repeated_q_tie_hits`（86 / 86 次），验证了多片段隔离与确定性 tie 规则的必要性。`masked` 视图下训练遮挡监督点数分别为 `ISU_ILCC train = 373,853`、`MATR train = 416,703`。

## 5. R1 实测验收结果汇总

测试代码位于 [tests/test_eo_ddssm_v1_r1.py](../../tests/test_eo_ddssm_v1_r1.py)，完整回执见 [R1_ACCEPTANCE.json](R1_ACCEPTANCE.json) 与 [R1_REFERENCE_REPLAY.json](R1_REFERENCE_REPLAY.json)。

- **运行命令与实测结果**：
  1. `python -m scripts.eo_ddssm_v1.r1_pipeline --batch-size 32` → `{"status": "PASS", "training_updates": 0, "target_reads": 0, "target_scoring": 0, "replay_keys": 8}`
  2. `python -m unittest tests/test_eo_ddssm_v1_r1.py -v` → `Ran 7 tests in 74.254s`、`OK`（0 failures, 0 errors, 0 skipped）
- **第 1 项（历史身份与旧入口阻断）**：4 个源角色、`query_records`、原始标签支持与 `metrics.py` SHA256 校验通过；`run.py check/source/target/all` 均返回非零退出码并输出 `BLOCKED`；`target_reads = 0`。
- **第 2 项（尺度协变性与异常断边）**：`I/Q` 同乘 `0.1` 与 `10.0` 后所有 mask 与索引精确一致，浮点张量最大差 `<= 1e-5`；`dt_h` 与物理 $\Delta Q / |\bar{I}|$ 一致（`<= 1e-6`）；`dq=0`、Q reset、低电流、变号、mask 缺口、非有限输入与孤立点均正确断边，无参考时触发 fallback 标记。
- **第 3 项（独立简单 CPU 复算）**：纯标量参考实现在合成极端例（3 颗：非连续索引、<5/<3 曲线、缺口、重叠 reset 片段、重复 `q`、fallback）最大绝对误差 `0.0`，在 4 个真实源角色采样（30 个 cell-views，含真实 `dq==0` 与 `dq<0` reset 电池）最大绝对误差 `0.0`（容差 `1e-5`）。
- **第 4 项（遮挡隔离与 cutoff 隔离）**：对 `held_v_mask` 处的 V 注入 `NaN / +/-Inf / +/-1e9`，所有可见输入、参考选择、静态参考、16 结点视图及全部支持 mask 差异为 `0`；对 `cutoff = 40/60/80` 后方扰动并置 `NaN`，对应前缀输出差异为 `0`；几何与参考函数签名不包含任何 SOH 或未来 mask。
- **第 5–6 项（8 份缓存重载与合成 5D R2 复算）**：全部 907 颗电池 × 2 视图（1,814 个 cell-views）重载缓存与原始 VIQ 逐曲线重建比对：`max_abs_curve_V = 0.0`、`max_abs_V_ref_raw = 0.0`、`max_abs_curve_u <= 9.54e-7`、`max_abs_u_ref_raw <= 9.54e-7`。随采样位置变化的合成 5D `z_open` 模拟 R2 gather/插值/扣除/`supported_median`/lookup 复算：`max_abs_z_interp = 0.0`、`max_abs_U_ref_dynamic <= 4.77e-7`、`max_abs_U_lookup <= 9.18e-7`，`support_match = true`。
- **第 7 项（`supported_median` 前向/反向与 NaN 拒绝）**：覆盖有效数 `0..5`、负值、并列值与任意有限占位（`+/-1e5`）：`n=4` 精确输出中间两值均值 `5.0` 及梯度 `[0, 0, 0, 0.5, 0.5]`；`n=3/5` 输出精确唯一中值梯度 `1.0`；`n<3` 与无效槽梯度严格为 `0.0`；占位值改写前后输出与梯度差 `0.0`；`NaN/+Inf/-Inf` 输入（含无效槽）均被 `ValueError` 拒绝；合成遮挡 `V` 置 `NaN` 后缓存仍全有限且结果不变。

## 6. 执行状态与未实现模块清单

- **本阶段新增正式训练：0 次**
- **本阶段目标读取与目标评分：0 次**
- **本阶段选模封存：`false`（未生成）**
- **未实现 / 未验收模块**：
  - **R2**：可微五参数生成器 MLP、参考曲线开环状态逐条扣除与动态 `U_ref`、合并 `microbatch/record/phase` 的向量化低秩闭环观测器递推及与顺序实现的梯度一致性验收。
  - **R3**：四臂（`M00` / `M10` / `M01` / `M11`）模型集成、共同未来读出头、同信息轮换 `K40/60/80` + 遮挡电压损失、`effective batch = 32 / microbatch = 8` 显存吞吐验收。
  - **R4**：16 个正式训练单元端到端从头训练、源选模封存及目标域统一评分与归档。
