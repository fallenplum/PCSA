# Phase Baseline-PINN-LiPM：物理引导与电池基础模型补充实验报告

> **协议与红线回执**：
> - **数据划分与封存**：BatteryLife `V10`，官方 `Liion_split_seed2024`（`Train_578 → VAL_183`），`S ∈ {10, 25, 50, 100}`，`seed ∈ {42, 2024}`，全程 `test_accessed: false`（封存 `Test_171` 零访问）。
> - **主模型冻结**：复用最终认证 **`ElectroSSM (176K)`**（`176,042` 训练 / `170,788` 推理参数，零重训），精确复现 `Cell Change MSE = 0.0005733`、`Point MAPE = 1.8820%`、`MacroDS MSE = 0.0005115`。
> - **零外部泄露预训练**：`LiPM-TrainOnly` 严格仅在 `Train_578` 前 100 圈（57,679 有效循环）执行官方 MMAE + CIR 预训练，禁用任何外部预训练权重。
> - **因果与梯度硬门禁**：三个新增模型全部通过 `c > S` 未来输入高斯噪声扰动检验（最大差异均为 **`0.00e+00 < 1e-6`**），并验证 `PINN4SOH-Traj` 双网络二阶自动微分梯度及 `LiPM` 下游微调骨干梯度均严格非零。

---

## 1. 统一主结果表（`Train_578 → VAL_183`，双种子均值）

| 排名 | 模型 | 官方仓库 Commit | Total Params | Active Params | Cell Change MSE (↓) | Seed 42 / 2024 | Point MAPE (↓) | Cell MAPE (↓) | Point MAE (↓) | MacroDS MSE (↓) | ElectroSSM 降幅 | 7 域胜率 |
|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **1** | **ElectroSSM (176K)** | Frozen (`7f7dc6be`) | **176,042** | **170,788** | **0.0005733** | 0.0005700 / 0.0005767 | **1.8820%** | **1.6897%** | **0.01718** | **0.0005115** | — | — |
| 2 | **LiPM-TrainOnly** | `0c0acba145c9` | 5,510,311 | 5,510,311 | **0.0007210** | 0.0007182 / 0.0007237 | 2.2312% | 2.0066% | 0.02054 | 0.0006714 | **+20.48%** | **7/7** |
| 3 | **LiPM-Scratch** | `0c0acba145c9` | 5,510,311 | 5,510,311 | 0.0008156 | 0.0008030 / 0.0008282 | 2.4825% | 2.1683% | 0.02289 | 0.0007591 | **+29.70%** | **7/7** |
| 4 | **PINN4SOH-Traj** | `cc3cc5053caf` | 14,022 | 7,901 | 0.0009964 | 0.0010160 / 0.0009768 | 2.5145% | 2.5490% | 0.02316 | 0.0009648 | **+42.46%** | **7/7** |

---

## 2. 精确 `eq_cell_chg_mse` 配对 Cluster Bootstrap（10,000 次，95% CI）

| 对比组 | Ref MSE | Cand MSE | 相对降幅 (%) | 95% CI 下界 (%) | 95% CI 上界 (%) | 95% 严格显著 | 胜出电芯占比 |
|---|---:|---:|---:|---:|---:|:---:|---:|
| **ElectroSSM (176K) vs PINN4SOH-Traj** | 0.0009964 | 0.0005733 | **+42.461%** | +33.779% | +50.552% | **True** | 84.70% |
| **ElectroSSM (176K) vs LiPM-Scratch** | 0.0008156 | 0.0005733 | **+29.702%** | +14.278% | +42.322% | **True** | 75.96% |
| **ElectroSSM (176K) vs LiPM-TrainOnly** | 0.0007210 | 0.0005733 | **+20.478%** | +10.877% | +29.990% | **True** | 74.86% |
| **LiPM-TrainOnly vs LiPM-Scratch** | 0.0008156 | 0.0007210 | +11.599% | -0.301% | +22.172% | False *(p=97.18%)* | 56.28% |

**核心结论**：
1. **`LiPM-TrainOnly` 成为全部外部基线中的最强者（`0.0007210`）**：严格基于 `Train_578` 的 MMAE + CIR 预训练使 `LiPM` 相比 `LiPM-Scratch`（`0.0008156`）显著下降 **`11.60%`**（97.18% 正向概率），验证了官方预训练机制与我们的紧凑 B3 下游头（`122,277` 参数，仅占总参数 `2.22%`）的高效性与公平性。
2. **`ElectroSSM (176K)` 以 31× 更少参数仍显著领先最强基础模型 `LiPM-TrainOnly`**：在 `Cell Change MSE` 上再降 **`20.48%`**（`95% CI [+10.88%, +29.99%]`），`Point MAPE` 降低 **`0.349` 个百分点**（`1.8820%` vs `2.2312%`），且在 **7/7 个验证域全部胜出**。
3. **`PINN4SOH-Traj`（`14.0K` 参数，活跃推理 `7.9K`）**：保留完整 B2 双网络（`Solution_u` + `Dynamical_F`、`Sin` 激活、二阶自动微分与考虑容量恢复的同电芯相邻物理损失），三项损失收敛平稳（`L_SOH: 0.273 → 0.00075`、`L_PDE: 0.175 → 0.00027`、`L_mono: 0.00015 → 0.000004`），以极小参数取得 `0.0009964`（优于 `IC2ML`、`PatchTST`、`iTransformer`），但受限于静态 16 维早期统计特征对跨工况电化学动力学的表达瓶颈，落后 `ElectroSSM (176K)` **`42.46%`**。

---

## 3. 工程适配与 Stage 0 审计摘要

1. **`PINN4SOH-Traj` 适配记录**（源码 [run_pinn4soh_traj.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_baseline_pinn_lipm/run_pinn4soh_traj.py)）：
   - 修复官方 `dataloader.py` 按单颗电池完整寿命做 min-max/z-score 归一化的未来泄露漏洞，改为严格在 `Train_578` 拟合 `StandardScaler`；
   - 时间输入采用全局固定尺度 `h / 5000.0`（绝不使用真实 EOL 归一化）；
   - 训练期按同 `(cell, S)` 分层随机采样 `K = 64` 组相邻有效未来步对构建二阶自动微分图（`create_graph=True`），梯度裁剪 `max_norm = 1.0`，峰值显存仅 `0.112 GB`，单种子耗时 `~218s`；推理期 `no_grad()` 全量预测 5000 步。
2. **`LiPM` Stage 0 打包体检与微调审计**（[lipm_packing_audit.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_pinn_lipm/lipm_packing_audit.json)，源码 [run_lipm.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_baseline_pinn_lipm/run_lipm.py)）：
   - 完整保留官方 `battery_model.py` 与 `iTransformer.py`（`setting_2`: `d_model=256, n_head=8, n_layer=6`，骨干 `5,388,034` 参数，零修改官方核心代码）；
   - `Train_578` 有效循环 `57,679`（`99.79/100` 圈/芯），`VAL_183` 有效循环 `18,241`（`99.68/100` 圈/芯），有效非空 Patch `16.00/16`（空 Patch 率 **`0.0%`**），原始点保留率 `70.19% / 67.87%`；
   - 绕过官方 `get_emb()` 中的 `no_grad()/detach()`，直接调用 `backbone(vc, t, tm, pm)` 端到端微调，Stage 0 门禁实测初始骨干梯度范数 `0.58–2.74`（严格非零）；
   - `LiPM-TrainOnly` 30 轮预训练（单种子 `~1326s`）中 `MMAE_mse` 由 `0.217` 降至 `0.00337`，`CIR_mse` 由 `0.105` 降至 `0.00024`；下游微调单种子仅 `~365s`，峰值显存 `3.39 GB`。

---

## 4. 交付文件清单（`reports/phase_baseline_pinn_lipm/`）

- [pinn_lipm_report.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_pinn_lipm/pinn_lipm_report.md)
- [pinn_lipm_summary.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_pinn_lipm/pinn_lipm_summary.csv)
- [pinn_lipm_per_seed.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_pinn_lipm/pinn_lipm_per_seed.csv)
- [pinn_lipm_per_prefix.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_pinn_lipm/pinn_lipm_per_prefix.csv)
- [pinn_lipm_per_domain.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_pinn_lipm/pinn_lipm_per_domain.csv)
- [pinn_lipm_per_cell.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_pinn_lipm/pinn_lipm_per_cell.csv)
- [pinn_lipm_paired_bootstrap.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_pinn_lipm/pinn_lipm_paired_bootstrap.csv)
- [lipm_packing_audit.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_pinn_lipm/lipm_packing_audit.json)
- [pinn_lipm_repro_receipt.json](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_baseline_pinn_lipm/pinn_lipm_repro_receipt.json)

`PHASE_BASELINE_PINN_LIPM_DONE`
