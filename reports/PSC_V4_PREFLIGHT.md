# PSC-Mamba2 V4 训练前强制检查报告 (Preflight A–F)

- **协议版本**：`psc_mamba2_v4_decisive_validation_v1`
- **严格只读源域**：`target_reads = 0`（未触碰 `ISU_ILCC/test.npz` 与 `MATR/test.npz`）
- **Preflight 总判定**：`PASS_CORE_GATES_READY_FOR_LOCK_AUDIT`

## Check A：数学、数值、梯度与零泄漏正确性
- 判定：**PASS**
- A1 恒定输入稳态增益误差（T=2..256, tau=10000）：FP64 max err = `1.753e-12`, FP32 max err = `3.099e-06`
- A2 `Delta=0` 严格状态保持：`max|H_k - H_{k-1}| = 0.0e+00`
- A3 恒定输入划分不变性（tau=50 均匀/细划分/非均匀）：FP64 `max err = 5.551e-17`, FP32 `max err = 2.235e-08`
- A4 稠密 SSD vs 显式串行递推前向一致：FP64 `1.776e-14`, FP32 `5.245e-06`
- A5 梯度一致（x/delta/B/C/D max diff）：FP64 `4.619e-14`, FP32 `1.144e-05`
- A6 小步长与大半衰期 (`Delta=1e-7, T=256`)：finite=`True`, `g` 相对误差 `3.321e-08`
- A7 零未来泄漏（截断 `k>=20` 与 `cutoff in {40,60,80}` 注入 NaN/极值）：`Q_ref diff = 0.0e+00`，各截止位模型输出与 `A_k/Delta` 差均为 `0.0`
- A8 缺失槽位隔离：缺失位置输出最大幅值 `0.0e+00`；`conv1d(kernel=4)` 在缺失后的紧邻 3 个有效位置产生 `8.951e-01` 的 3-lag 边界影响，第 4 个位置起完全恢复 `1.035e-02`。

## Check B：记录格式公平性审计 (`PSC_V4_FORMAT_AUDIT.csv`)
- 判定：**PASS**
- 合成对比（等负荷 dual vs chg_only vs dis_only vs multistage_chg）：`Delta` 最大差 = `0.000e+00`（完全消除 2 倍机械放大）。

| 源域数据集 | 参照方式 | 单程删减 | 总双程对中位绝对相对变化 (%) | P90 变化 (%) | 同负荷子集 P90 (%) | 阈值判定 |
|---|---|---|---:|---:|---:|---|
| ISU_ILCC/train | fixed_ref | chg_only | 2.21% | 5.31% | 5.92% | PASS |
| ISU_ILCC/train | fixed_ref | dis_only | 2.21% | 5.31% | 5.92% | PASS |
| ISU_ILCC/train | reestimated_ref | chg_only | 2.18% | 5.23% | 5.65% | PASS |
| ISU_ILCC/train | reestimated_ref | dis_only | 2.34% | 5.98% | 5.90% | PASS |
| ISU_ILCC/val | fixed_ref | chg_only | 2.41% | 5.82% | 7.63% | PASS |
| ISU_ILCC/val | fixed_ref | dis_only | 2.41% | 5.82% | 7.63% | PASS |
| ISU_ILCC/val | reestimated_ref | chg_only | 2.41% | 5.87% | 7.63% | PASS |
| ISU_ILCC/val | reestimated_ref | dis_only | 2.43% | 5.82% | 7.58% | PASS |
| MATR/train | fixed_ref | chg_only | 2.51% | 6.49% | 8.78% | PASS |
| MATR/train | fixed_ref | dis_only | 2.51% | 6.49% | 8.78% | PASS |
| MATR/train | reestimated_ref | chg_only | 2.52% | 6.42% | 8.75% | PASS |
| MATR/train | reestimated_ref | dis_only | 2.68% | 7.44% | 8.91% | PASS |
| MATR/val | fixed_ref | chg_only | 2.70% | 6.88% | 9.90% | PASS |
| MATR/val | fixed_ref | dis_only | 2.70% | 6.88% | 9.90% | PASS |
| MATR/val | reestimated_ref | chg_only | 2.77% | 6.67% | 9.90% | PASS |
| MATR/val | reestimated_ref | dis_only | 2.71% | 6.78% | 9.65% | PASS |

## Check C：缺失观测中性回退审计
- 判定：**PASS**
- 合成 4 种缺失模式 `(1,1)/(1,0)/(0,1)/(0,0)` 调制乘数：`{'mI=1_mV=1': 1.5, 'mI=1_mV=0': 1.5, 'mI=0_mV=1': 1.5, 'mI=0_mV=0': 1.5}`（相对 `1.500000` 最大误差 `0.000e+00`），NaN 隔离通过=`True`。

| 源域集 | 缺失 `m_I` 率 | 缺失 `m_V` 率 | 不可计算回退率 | `Delta` 中位(full V) | `Delta` 中位(miss V) |
|---|---:|---:|---:|---:|---:|
| ISU_ILCC/train | 0.00% | 0.08% | 0.000% | 1.0000 | 1.0112 |
| ISU_ILCC/val | 0.00% | 0.01% | 0.000% | 0.9987 | 0.9781 |
| MATR/train | 0.00% | 0.13% | 0.007% | 0.9999 | 1.0596 |
| MATR/val | 0.00% | 0.01% | 0.000% | 0.9942 | 1.0018 |

## Check D：五模型初始化与前 100 步短训练健康审计 (`PSC_V4_INITIALIZATION_AUDIT.csv`)

| 模型 | 参数量 | Step 1 Loss | Step 100 Loss | Step 1 GradNorm | Mean GradNorm | Clip 触发率 | Mean Update/Param Ratio | Nonfinite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 100525 | 1.16933 | 0.11725 | 4.2700 | 1.4361 | 58.0% | 0.00068 | 0 |
| M1-G | 103181 | 1.14955 | 0.11748 | 4.1676 | 1.4402 | 56.0% | 0.00071 | 0 |
| M2-Const | 102125 | 1.12916 | 0.11463 | 4.1882 | 1.3089 | 47.0% | 0.00068 | 0 |
| M2-Learned | 102702 | 1.12914 | 0.11463 | 4.1881 | 1.3088 | 47.0% | 0.00069 | 0 |
| M2-Physics | 102125 | 1.12909 | 0.11458 | 4.1879 | 1.3076 | 47.0% | 0.00068 | 0 |

## Check E：固定谱慢头 (`T=128, 256`) 状态健康审计 (`PSC_V4_HEAD_DIAGNOSTICS.csv`)

| 模型 | T=128/256 最小 SSM 输出占比 | 最小 `out_proj` 梯度范数 | 最小跨电池状态 Std | 最小有效秩 (PR) |
|---|---:|---:|---:|---:|
| M1-G | 0.1181 | 0.00173 | 0.01122 | 1.32 |
| M2-Const | 0.0102 | 0.00163 | 0.00372 | 1.53 |
| M2-Learned | 0.0097 | 0.00163 | 0.00352 | 1.53 |
| M2-Physics | 0.0106 | 0.00161 | 0.00382 | 1.45 |

## Check F：时钟方差分解与源域子群样本数 (`PSC_V4_CLOCK_STATISTICS.csv`)

| 源域折/角色 | `s_r` (`h^-1`) | `s_d` (V) | `s_p` | `Delta` 域间 `R^2` | 电池级 `R^2` | 圈级残余方差占比 |
|---|---:|---:|---:|---:|---:|---:|
| ISU_ILCC/train | 1.0785 | 0.00300 | 1.5213 | 0.2519 | 0.4162 | 0.5838 |
| ISU_ILCC/val | 1.0785 | 0.00300 | 1.5213 | 0.2958 | 0.4365 | 0.5635 |
- `ISU_ILCC/val` 子群样本数：`{'RWTH': 5, 'significant_early_decay_soh100_lt_0_96': 18, 'significant_early_decay_soh100_lt_0_98': 23, 'plateau_0_98_to_1_02': 12, 'capacity_recovery_soh100_gt_1_02': 7}`
| MATR/train | 1.0582 | 0.00376 | 1.4835 | 0.1852 | 0.4138 | 0.5862 |
| MATR/val | 1.0582 | 0.00376 | 1.4835 | 0.1677 | 0.3791 | 0.6209 |
- `MATR/val` 子群样本数：`{'RWTH': 5, 'significant_early_decay_soh100_lt_0_96': 20, 'significant_early_decay_soh100_lt_0_98': 22, 'plateau_0_98_to_1_02': 13, 'capacity_recovery_soh100_gt_1_02': 9}`
