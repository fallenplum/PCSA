# PhaseBand-Mamba — Phase 2A: CPU Oracle & Architecture Preflight Audit

- **Preflight Verdict**: **`PHASE2A_PREFLIGHT_PASS`** (`10 / 10` mandatory CPU checks passed)
- **S3-P0 Oracle Verdict**: **`S3-P0_PASS`**
- **Permanent Red Lines Enforced**: Bi-Role Δ routing permanently sealed; Native Mamba2 only (zero Δ/A/B/C edits); ZERO `E` features in A1/A2/A3; ZERO Flow/ODE decoders; ZERO training & ZERO Stage 2.
- **Test Set Lock**: **`test_accessed = False`** (`171` test batteries strictly untouched).
- **D: Drive Status at Audit Run**: `Free = 116.92 GB / Total = 699.70 GB` | Runtime `245.8s`.

---

## 0. Phase 1 `DirectAnchoredTrajectoryHead` 源码核查结果
- 已核查 `scripts/birole_pr_mamba_phase1/models.py` (L129-163)：
  - 实际结构为 `Linear(130, 128) -> GELU -> Linear(128, 5000)`，单输出头即占 **`658,696` 参数**（占 Phase 1 822k 总参数 **~80.1%**）。
  - 若为凑 `1%` 参数差给 `A3` 的小幅平滑残差配 640k 巨型线性头将造成严重参数膨胀悖论；故 Phase 2A `A3` 严格采用紧凑 `K=64` 均匀节点线性插值残差头，使 `params(A3) <= params(A1)` 成立。
  - `A1`/`A2`/`A3` 统一采用 `CalibratedPhysicsAnchor`：合法锚点加入有界校准 `0.05 * tanh(f_b)`，无观测锚点使用 `1.0 + 0.25 * tanh(g_b)` 学习基线（彻底消除 `0.0` 硬回退悬崖）。

---

## 1. S3-P0：五参解析退化率拟合上界结果（固定 $w=100$，FP64 有界非线性最小二乘）

### 1.1 S3-P0 门禁核对
- **Oracle Change MSE vs 冻结 `S1-FUSE`（固定 `S=100` 验证集 `m_dec` 口径）**：Oracle **`0.00004726`** vs 冻结 `S1-FUSE` 2 种子均值 **`0.00077089`** （`seed42=0.00075936`, `seed2024=0.00078242`） -> 比值 **`6.13%`**（阈值 `<= 50.0%` -> **`PASS`**）。
- **拟合 `RMSE <= 0.01 SOH` 验证电池比例**：**`93.44%`**（阈值 `>= 90.0%` -> **`PASS`**）。
- **数值与收敛稳定性**：验证集拟合失败率 **`0.00%`**，无非有限值/数值异常（**`PASS`**）。
- **验证集残差与总体指标**：Macro MAPE = `0.3489%`, Macro RMSE = `0.00427`, Point RMSE = `0.00687`, 绝对残差 P50/P95/P99 = `0.00185 / 0.01493 / 0.02655`。

### 1.2 验证集分数据集与按真实寿命分桶汇总（检验固定 $w=100$ 合理性）

| Split | Group Type | Group | Cells | Macro MAPE (%) | Point Change MSE | `RMSE<=0.01` (%) | Fail (%) | P50 / P95 / P99 | `r0` Hit% | `re` Hit% | `rk` Hit% | `lam` Hit% | `kappa` Hit% |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| val | dataset | `CALCE` | 4 | 0.7857 | 0.00007095 | 100.00% | 0.00% | 0.0059/0.0161/0.0219 | 100.0% | 0.0% | 25.0% | 0.0% | 0.0% |
| val | dataset | `HUST` | 18 | 0.1320 | 0.00000271 | 100.00% | 0.00% | 0.0011/0.0032/0.0038 | 0.0% | 0.0% | 0.0% | 72.2% | 0.0% |
| val | dataset | `ISU_ILCC` | 44 | 0.6349 | 0.00010994 | 79.55% | 0.00% | 0.0055/0.0218/0.0348 | 22.7% | 0.0% | 40.9% | 18.2% | 0.0% |
| val | dataset | `MATR` | 36 | 0.1894 | 0.00000518 | 100.00% | 0.00% | 0.0007/0.0049/0.0085 | 33.3% | 0.0% | 55.6% | 38.9% | 0.0% |
| val | dataset | `SNL` | 10 | 0.4837 | 0.00006952 | 70.00% | 0.00% | 0.0015/0.0165/0.0250 | 70.0% | 0.0% | 60.0% | 0.0% | 0.0% |
| val | dataset | `Stanford_2` | 41 | 0.4025 | 0.00002987 | 100.00% | 0.00% | 0.0021/0.0120/0.0179 | 29.3% | 0.0% | 65.8% | 17.1% | 0.0% |
| val | dataset | `Tongji` | 30 | 0.0744 | 0.00000499 | 100.00% | 0.00% | 0.0004/0.0026/0.0138 | 26.7% | 0.0% | 40.0% | 23.3% | 0.0% |
| val | life_bucket | `life_300_1000` | 102 | 0.3858 | 0.00002823 | 96.08% | 0.00% | 0.0017/0.0116/0.0188 | 43.1% | 0.0% | 68.6% | 22.6% | 0.0% |
| val | life_bucket | `life_<300` | 24 | 0.0476 | 0.00000082 | 100.00% | 0.00% | 0.0003/0.0020/0.0040 | 29.2% | 0.0% | 25.0% | 20.8% | 0.0% |
| val | life_bucket | `life_>1000` | 57 | 0.4097 | 0.00005896 | 85.96% | 0.00% | 0.0020/0.0169/0.0301 | 3.5% | 0.0% | 14.0% | 36.8% | 0.0% |
| val | overall | `ALL` | 183 | 0.3489 | 0.00004726 | 93.44% | 0.00% | 0.0019/0.0149/0.0266 | 29.0% | 0.0% | 45.9% | 26.8% | 0.0% |

> **寿命分桶审阅提示（`<300` / `300-1000` / `>1000` 圈）**：请人工审阅短寿命（`<300` 圈）子群在固定 $w=100$ 下的 `RMSE<=0.01` 与 `kappa`/`lam` 触边率，确认是否保持固定 $w=100$ 进入 Phase 2B。

---

## 2. Phase 2A 四臂参数匹配与强制 CPU Preflight 汇总

| Arm | Description | Total Trainable Params | Encoder-Only Params (excl. TrajHead) |
|---|---|---:|---:|
| `A0` (`B0-Full`) | Official BatteryMFormer (causal SOH + CE/EE + Qwen3 Meta) | 24,422,675 | - |
| `A1` (`Clean-Base`) | Pre-SSM M=4 SOC Band Aggregator + Native Mamba2 + DirectHead | 842,670 | 180,902 |
| `A2` (`PhaseBand-Mamba`) | Isolated M=4 SOC Band Shared-Weight Native Mamba2 + DirectHead | 842,670 | 180,902 |
| `A3` (`Clean-Base + Analytic-Res`) | Same A1 Encoder + 5-Param Analytic + 64-Knot Detached Residual Head | 202,283 | 180,902 (shared A1 enc) |

- `A1` vs `A2` 总参数相对差异：**`0.0000%`**（门禁 `<= 1.0%`）；仅编码器参数差异：**`0.0000%`**（门禁 `<= 2.0%`）。
- `params(A3) <= params(A1)`：**`202,283 <= 842,670`**（PASS，无 660k 冗余头）。

| Gate | Status | Measured Value | Threshold | Detail |
|---|---|---|---|---|
| `G1_cache_and_sealed_test` | **PASS** | `train=578,val=183,test_accessed=False` | `578/183,test_accessed=False,train_only_scalers` | V10 reconstructed cohort & train-only median v_ref scalers verified |
| `G2_zero_E_and_causal_future_tamper` | **PASS** | `no_E=True,max_diff=0.000e+00` | `no_E=True,max_diff==0.0` | All 4 arms immune to >S observations, future labels, and EOL tampering |
| `G3_native_mamba2_only` | **PASS** | `forbidden_count=0` | `0` | Bi-Role Delta routing and E pathways strictly absent from A1/A2/A3 |
| `G4_parameter_parity_and_a3_compact` | **PASS** | `A0=24422675,A1=842670,A2=842670,A3=202283,tot_diff=0.000%,enc_diff=0.000%` | `A1vsA2<=1% tot & <=2% enc; A3<=A1` | Symmetric pre-vs-post band SSM without dummy params; compact 64-knot A3 head |
| `G5_band_isolation_pre_fusion` | **PASS** | `local_b012_diff=0.000e+00,A2_b012_diff=0.000e+00,A2_b3_diff=4.142e+00` | `other==0.0,perturbed>1e-4` | Perturbing Band 3 changes Band 3 only; Bands 0/1/2 invariant before fusion |
| `G6_missing_band_cycle_state_lock` | **PASS** | `junk_leak_diff=0.000e+00,invalid_out_max=0.000e+00` | `0.0 / 0.0` | Unmasked junk in missing bands/cycles causes zero change; invalid states remain 0.0 |
| `G7_calibrated_anchor_fallback_and_grad` | **PASS** | `obs_calib_dev=0.04320,miss_anchor=0.8456,anc_grad=2.982e-06` | `obs_dev<=0.05,miss_in_[0.75,1.25],grad>0` | Bounded 0.05*tanh calibration, no 0.0 fallback cliff, active anchor supervision grad |
| `G8_analytic_integral_quad_and_extreme_grads` | **PASS** | `D0_np=0.0e+00,D0_t=0.0e+00,max_quad_err=7.105e-15,finite_grads=True` | `D(0)==0,quad_err<1e-10,finite_grads=True` | Exact agreement with FP64 numerical quadrature; extreme lam=1e-12/kap=5000 grads finite |
| `G9_a3_residual_bounds_and_detached_budget` | **PASS** | `eps_inf=0.00004,l2_margin=-2.085e+01,analytic_leak_grad=0.0e+00` | `eps_inf<=0.01,margin<=1e-5,leak_grad==0.0` | t in [1..1000] budget strictly detached from analytic_mlp (zero cheating gradient) |
| `G10_unified_dual_metrics_and_decomp` | **PASS** | `max_decomp_identity_err=6.939e-18` | `<1e-10` | Unified multi-prefix point MAPE + fixed-100 macro MAPE + exact MSE decomposition verified across A0..A3 |

---

**Phase 2A 状态**：CPU Oracle 与全部 4 臂架构 Preflight 完成并已封存测试集（`test_accessed = False`），等待人工审批后决定是否进入 Phase 2B 训练。
