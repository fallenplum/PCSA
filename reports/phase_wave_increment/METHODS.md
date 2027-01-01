# 方法、特征列、依赖版本与复算说明（`phase_wave_increment` W1–W3）

## 1. 提交链路与固定哈希

- **上游基线**：`fallenplum/PCSA`，`codex/phase6-ce-mamba-main`，基线 `HEAD = bfd7e4ac537c8a5948b9a87ee696bfd325010ea9`。
- **读取未来 SOH 前独立预注册提交**：`43d8a956b9e526b5a2bf0d91ce40c90de10a6cbf`（锁定 `scripts/phase_wave_increment/__init__.py`、原样附录 `wave_pair_core.py` 与 `reports/phase_wave_increment/preregistration.json`，之后未改）。
- **固定 SHA256**：
  - `reports/phase_v5b/assignment.csv`（CRLF）：`2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95`
  - `scripts/phase_wave_increment/wave_pair_core.py`：`b956876c121823ddd48ca15949a8625a5fbf202523c27150534245c11e123d44`
  - `reports/phase_wave_increment/preregistration.json`：`4fb970b4d4c137381c758e56853e8da70b76612391aafd3553e46a1b0a092b39`
  - `V5b prepared.json` / `train.pt`：`a42bef2bf8646090838ab25debd691f7046ea04c8c02cf50814764b5451ce28f` / `5cb831745a6427dce98797026a5fb9db19c0dfbff8baa90a17d3876820738b16`
  - 历史对账 `e3_e4_features_train578.npz`：`c910a4c57d84a82916372b34d303e1a8f0cb1d2d69b296dc30b7624d330d58ce`
  - 本轮仓库外因果特征包 `local_c50_w3_bundle.npz`（`0.668 MB`）：`eb6293adecf7ce75c1b1e3d544b6f8ccbe750988967daf1c40c032efbaa922e5`
  - 本轮仓库外 W2 波形块 `w2_wave_blocks_c50.npz`：`d42c4a9b64056906bded65ed3937e6aaf65614b85692f1d24ee59156eb416e5c`

## 2. 运行环境

- **本地（预注册、合成测试、无损缓存 `c≤50` 特征与 W3 匹配、离线复算）**：Windows，`Python 3.11.14`，`numpy 1.26.4`，`scipy 1.11.4`。
- **训练机（`preflight`、`features`、`w1`–`w3`、`aggregate`，纯 CPU，`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`）**：`Linux 5.15.0-67-generic`，`128` 核，`Python 3.10.22`，`numpy 2.2.6`，`scipy 1.15.3`，`torch 2.6.0+cu124`。只读上游目录：`phase6_v5b_3abf27c`、`phase6_ce_mamba`、`phase_cr_final_220fa39`（未调用旧 `prepare_oof.py` 或任何混合缓存构建入口）。

## 3. 特征列、对齐校验与分离读取

- **分离读取器**：`w2_features.py` 与 `_load_v5b_features_only()` 仅接收 `wave`（`x9, step_id, dt_sec, cyc_valid, u_init_valid`），完全不接收 `labels`；`local_raw_features.py` 仅循环 `c=1..50`（`max_causal_diff=0.0`）。
- **因果早期 SOH 对齐（`preflight.json`）**：按 `q_nom_used = 1.85 (RWTH) else nominal_capacity_in_Ah`、`q_label = q_nom_used * dod`、`qd_max / q_label` 及后向 `_causal_spike_hold(max_drop=0.03)` 重建；在 `28,817` 个有效点（`eol≤50` 的电池数 `0`、`0` 掩码差异）上与 `train.pt soh_target[:, :50]` 最大绝对差 `5.96e-08`（中位 `1.80e-08`），`A/B` 窗口最大差 `4.65e-08`（`578/578` 有效）；`y(50)` 与 `anchor[:,2]`（`a_50`）在全部 `575` 颗精确 `c=50` 电池上最大差 **`0.0`**。
- **重建特征块**：
  - `C0 (13d)`：`[is_lfp, is_nmc, is_nca, is_lco, is_si, log(q_nom_used), dod, vmin, vmax, log1p(chg_cr_c1_10), log1p(dis_cr_c1_10), temp_med_c1_50, temp_is_finite]`（二值列 `{0,1,2,3,4,12}` 不缩放）。
  - `anchor (4d)`：`[0.5, a_50, (50-c_anchor)/50, a_50_valid]`（列 `{3}` 不缩放）。
  - `soh_hist (37d)`：`[A, B, A-B]` + `10×5` 圈 SOH 均值 + `10×5` 圈有效率 + `[std, q10, q25, q50, q75, q90, theil_sen_slope, n_valid/50, first, last, last-first, half1_mean, half2_mean, half2-half1]`。
  - `C_v5b_compat (39d)`：单独使用 `fold{k}.pt` 外折预处理后的 `tr/ev[:, 2, :]`，仅作兼容性诊断，不替代原始重建 `C`。
  - `I_extra (78d)`、`Q_extra (248d)`、`B0_extra (87d, 含 η 与 u_init 无序统计及 |I| 分箱)`、`W_extra / Bsort_extra (48d)`：与 `preregistration.json` 完全一致。
  - `Wπ`：`20` 组种子 `73001..73020`，同芯/同圈/同连续段/同 `|I|` 箱内部点置乱，实测交换 `4,775,491 / 4,799,870`（`99.492%`）内部点，改变 `67,555 / 67,556`（`99.999%`）剖面（L2 中位 `0.0377`、P90 `0.1138`）；跨圈中间圈置乱对首 3/末 3/全前缀中位数数学不变（最大差 `0.0`），故跨圈顺序交由 `W3` 检验。
  - `W3`：`E0 (16d 无电压元数据)`、`E1 (9d 无序 pooled median/IQR/MAD)`、`E2 (6d 有向 late−early 中位数及真实圈隔斜率)`、`Eπ (20 次按 (c_e,c_l) 成对随机反转)`、`Ecoarse (同类型/方向/30s 窗、等配对数)`。`RC_2` 次要响应在 `1/1`、`32/32`、`109/109` 严格匹配电芯上全部通过 `cond ≤ 25`。

## 4. 内层超参诊断、偏差与资源缺口

- **历史复算通过**：`V5b`（`75/75 e60.pt`，`2,309` 有效对 `[578,578,575,578]`）：`G7=847.5656`、`Local=982.3988`、`A0=1000.2549`；`CR-Final`：`M0=1158.5791`、`F_M0_w25=715.5605`（均 `tol=0.02` 内）。
- **缺失资源与未完成项**：`V5c-C1` 权重在服务器不存在，按预注册记为 `N/A`。`Frozen_*_y50` 因 3 颗 `Train_578` 电池缺精确 `c=50` 观测记为 `INCOMPLETE`，主对比改报全量有效的部署锚定 `Frozen_*_a50`。
- **工程小修记录（不涉及统计规则改动）**：`tests.py` 修复合成数组拼接类型、`w2_features.py` 修复小批量因果扰动下标上限、`eval_pipeline.py::write_csv` 改为合并所有字典键避免禁用事件行缺列报错。
- **KRR 内层网格边界命中**（`fallback=0`，严格未扩网重搜）：
  - `w2_cv_diagnostics.csv`（`d200`，`60` 次拟合）：`lam_lo=18`, `lam_hi=17`, `gam_lo=40`, `gam_hi=4`。
  - `w3_cv_diagnostics.csv`（启用行 `30` 次拟合）：`lam_lo=4`, `lam_hi=10`, `gam_lo=12`, `gam_hi=9`。
- **匿名表独立复算边界**：`anon_group_eval.csv.gz` 使用随机置换编号 `G000..G270`（刻意不保留原始 `aging_condition_id` 顺序或映射），离线 `verify` 可精确复算 **`W2_primary`（8 项）与 `W3_primary`（6 项）** 的组等权均值（最大绝对差 **`2.21e-07`**，`W2` 为 `5.14e-08`），且 `max-t` 97.5% 同时区间与全部判决符号完全一致（因随机匿名顺序与原始 ID 顺序在 `10,000` 次 multinomial 权重分配上存在对称置换，区间端点出现极小蒙特卡洛顺序抖动，最大 **`0.1859`**，`W3` 最大 `0.1358`）；`5` 种子冻结神经模型的 `group×seed` 联合 bootstrap 与互不复用配对重算需电池级数据，仓库匿名表无法直接复算。

## 5. 实际执行命令

```powershell
# 本地预注册自检与验证
python scripts/phase_wave_increment/wave_pair_core.py reports/phase_v5b/assignment.csv
python scripts/phase_wave_increment/run_wave_increment.py selftest
python scripts/phase_wave_increment/run_wave_increment.py local_features
```

```bash
# 训练机 CPU 执行
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/phase_wave_increment/run_wave_increment.py selftest
python scripts/phase_wave_increment/run_wave_increment.py preflight --assignment "$AS" --work-cache-dir "$WC" --report-dir "$RD" --v5-out "$V5O" --v5-data "$V5D" --cr-final-out "$CRF"
python scripts/phase_wave_increment/run_wave_increment.py features --assignment "$AS" --work-cache-dir "$WC" --report-dir "$RD" --v5-out "$V5O" --v5-data "$V5D" --cr-final-out "$CRF"
python scripts/phase_wave_increment/run_wave_increment.py w1 --assignment "$AS" --work-cache-dir "$WC" --report-dir "$RD" --v5-out "$V5O" --v5-data "$V5D" --cr-final-out "$CRF"
python scripts/phase_wave_increment/run_wave_increment.py w2 --assignment "$AS" --work-cache-dir "$WC" --report-dir "$RD" --v5-out "$V5O" --v5-data "$V5D" --cr-final-out "$CRF"
python scripts/phase_wave_increment/run_wave_increment.py w3 --assignment "$AS" --work-cache-dir "$WC" --report-dir "$RD" --v5-out "$V5O" --v5-data "$V5D" --cr-final-out "$CRF"
python scripts/phase_wave_increment/run_wave_increment.py aggregate --assignment "$AS" --work-cache-dir "$WC" --report-dir "$RD" --v5-out "$V5O" --v5-data "$V5D" --cr-final-out "$CRF"
```

```powershell
# 本地离线独立复算与 manifest SHA256 核验
python scripts/phase_wave_increment/run_wave_increment.py verify
```
