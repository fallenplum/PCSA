# PhaseBand-Mamba — Phase 2B Validation Report

- **Independent Gate `A2` (`PhaseBand-Mamba` vs `A1 Clean-Base`)**: **`A2-NO-GO`**
- **Independent Gate `A3` (`Clean-Base + Analytic-Res` vs `A1 Clean-Base`)**: **`A3-NO-GO`**
- **Isolation Lock**: 两项创新独立评估、互不连带否决、禁止自动组合；严格固定 $w=100$，无超参数搜索、无 E 特征、无 Δ 路由。
- **Test Set Lock**: **`test_accessed = False`** (`578` train / `183` val; `171` test batteries strictly untouched), single GPU (`cuda:0`).

## 0. Section 0 CPU Preflight & Compute Cost

| Gate | Status | Measured Value | Threshold |
|---|---|---|---|
| `P1_b0_protocol_and_sealed_test` | **PASS** | `epochs=300,patience=30,bs=128,test_accessed=False` | `300/30/128,test_accessed=False` |
| `P2_fast_median_vref_equivalence_zero_E` | **PASS** | `d_diff=0.0e+00,mask_eq=True,no_E=True` | `0.0 / True / True` |
| `P3_a3_physical_init_scale_and_grads` | **PASS** | `r0=9.99e-05,re=1.96e-05,rk=1.00e-04,lam=0.0100,kap=1000.8,D100=0.0112,D1k=0.1088,min_b_grad=6.82e-06` | `matches_inits,min_b_grad>0` |
| `P4_a3_multihorizon_budget_and_detached_grad` | **PASS** | `eps_inf=0.00144,max_H_margin=0.00e+00,leak_grad=0.0e+00,res_off=0.0e+00` | `inf<=0.01,margin<=1e-5,leak==0.0` |
| `P5_param_parity_band_isolation_native_ssm` | **PASS** | `A1=842670,A2=842670,A3=202283,diff=0.000%,b012=0.0e+00` | `A1vsA2<=1%,A3<=A1,b012==0.0` |
| `P6_origin_anchor_causality_and_quad` | **PASS** | `origin_err=0.0e+00,tamper_diff=0.0e+00,quad_err=1.39e-17` | `0.0 / 0.0 / <1e-10` |

## 1. Validation Overall Summary (2-Seed Means & Compute Footprint)

| Arm | Params | Fwd ms (`bs=64`) | Peak VRAM (MiB) | Avg Train Time (s) | Official MAPE (`m`) (%) | Fixed-100 Macro MAPE (%) | Total MSE (`m_dec`) | Anchor MSE (`m_dec`) | Change MSE (`m_dec`) | Cross-Term (`m_dec`) | Overall R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0` | 24,422,675 | 16.35 | 678.7 | 993.0 | **2.1112** | 2.1719 | 0.000797 | 0.000841 | 0.001501 | -0.001546 | 0.8463 |
| `A1` | 842,670 | 47.39 | 1096.4 | 684.6 | **2.0891** | 1.8529 | 0.000884 | 0.000000 | 0.000884 | -0.000000 | 0.8289 |
| `A2` | 842,670 | 58.35 | 1096.4 | 828.8 | **2.0760** | 1.8387 | 0.000794 | 0.000000 | 0.000794 | +0.000000 | 0.8462 |
| `A3` | 202,283 | 49.65 | 1095.1 | 777.9 | **2.0888** | 1.8564 | 0.000803 | 0.000000 | 0.000801 | +0.000002 | 0.8444 |

### Per-Seed Run Details & Exact MSE Decomposition Identity (`m_dec`)

| Arm | Seed | Epochs Ran (Best) | Train Time (s) | MAPE (`m`) (%) | MAPE (`m_dec`) (%) | Fixed-100 Macro (%) | Total MSE (`m`) | Total MSE (`m_dec`) | Anchor MSE | Change MSE | Cross-Term | `|Tot-Sum|` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0` | 42 | 111 (81) | 769.8 | 2.0966 | 2.0934 | 2.1832 | 0.000789 | 0.000783 | 0.000647 | 0.001296 | -0.001160 | `3.253e-19` |
| `A0` | 2024 | 109 (79) | 1216.3 | 2.1259 | 2.1226 | 2.1606 | 0.000818 | 0.000810 | 0.001035 | 0.001707 | -0.001931 | `3.253e-19` |
| `A1` | 42 | 60 (44) | 681.6 | 2.1123 | 2.1073 | 1.8829 | 0.000943 | 0.000932 | 0.000000 | 0.000933 | -0.000000 | `6.505e-19` |
| `A1` | 2024 | 60 (40) | 687.6 | 2.0659 | 2.0610 | 1.8228 | 0.000846 | 0.000835 | 0.000000 | 0.000835 | -0.000000 | `4.337e-19` |
| `A2` | 42 | 60 (24) | 830.4 | 2.0306 | 2.0258 | 1.8598 | 0.000762 | 0.000752 | 0.000000 | 0.000751 | +0.000000 | `4.337e-19` |
| `A2` | 2024 | 60 (16) | 827.2 | 2.1215 | 2.1172 | 1.8176 | 0.000846 | 0.000836 | 0.000000 | 0.000836 | +0.000000 | `4.337e-19` |
| `A3` | 42 | 60 (34) | 698.4 | 2.1416 | 2.1364 | 1.8715 | 0.000861 | 0.000850 | 0.000000 | 0.000848 | +0.000001 | `3.253e-19` |
| `A3` | 2024 | 60 (30) | 857.4 | 2.0361 | 2.0311 | 1.8414 | 0.000766 | 0.000756 | 0.000000 | 0.000754 | +0.000002 | `3.253e-19` |

## 2. Independent Gate Adjudication

### 2.1 `A2` (`PhaseBand-Mamba`) vs `A1` (`Clean-Base`) -> **`A2-NO-GO`**
- Multi-prefix Official MAPE mean improvement: **`+0.0131 pp`** (per-seed: `[0.08172, -0.05556]`, threshold `>= +0.10 pp`)
- Change MSE relative mean improvement: **`+9.66%`** (per-seed: `[19.44, -0.12]`, threshold `>= +5.0%`)
- Fixed-100 Macro MAPE delta (`A1 - A2`): `[0.02318, 0.00525]` (non-degrading: `True`)
- Both seeds same sign (`> 0`): `False`

### 2.2 `A3` (`Clean-Base + Analytic-Res`) vs `A1` (`Clean-Base`) -> **`A3-NO-GO`**
- Multi-prefix Official MAPE mean improvement: **`+0.0003 pp`** (per-seed: `[-0.02934, 0.02988]`, threshold `>= +0.10 pp`)
- Change MSE relative mean improvement: **`+9.37%`** (per-seed: `[9.07, 9.66]`, threshold `>= +5.0%`)
- Fixed-100 Macro MAPE delta (`A1 - A3`): `[0.01143, -0.01851]` (non-degrading: `True`)
- Both seeds same sign (`> 0`): `False`
- Frozen Residual-Off Analytic-Only Change MSE vs `A1`: `[93.13, 91.12]%` (threshold `<= 105.0%` -> `True`)

### 2.3 `A3` Frozen Residual-Off, Analytic Parameters & Residual Energy Diagnostics

| Seed | Full MAPE (`m`) | Analytic-Only MAPE (`m`) | Full ChgMSE | Analytic-Only ChgMSE | Analytic/A1 ChgMSE | `max(|eps|)` | L2 Ratio H=100/500/1k/5k (mean%) | `scale < 1` (%) |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 42 | 2.1416 | 2.2295 | 0.000848 | 0.000869 | 93.13% | 0.01000 | 13.5 / 11.3 / 7.3 / 1.1 | 28.89% |
| 2024 | 2.0361 | 2.0713 | 0.000754 | 0.000761 | 91.12% | 0.01000 | 14.1 / 11.8 / 8.2 / 1.3 | 35.43% |

| Seed | `r0` mean (P10/P50/P90, Hit%) | `re` mean (P10/P50/P90, Hit%) | `rk` mean (P10/P50/P90, Hit%) | `lam` mean (P10/P50/P90, Hit%) | `kappa` mean (P10/P50/P90, Hit%) |
|---:|---|---|---|---|---|
| 42 | 0.00017 (0.0001/0.0001/0.0003, 28.3%) | 0.00011 (-0.0004/-0.0001/0.0009, 0.0%) | 0.00008 (0.0000/0.0001/0.0001, 77.8%) | 0.01440 (0.0110/0.0129/0.0183, 0.0%) | 1230.18624 (971.7520/1174.3893/1580.4690, 0.0%) |
| 2024 | 0.00015 (0.0001/0.0001/0.0003, 34.7%) | 0.00010 (-0.0004/-0.0001/0.0009, 0.0%) | 0.00008 (0.0000/0.0001/0.0001, 65.8%) | 0.01365 (0.0107/0.0128/0.0160, 0.0%) | 1259.20470 (964.6406/1193.6448/1701.0001, 0.0%) |

## 3. Prefix-Length Bucket & Per-Domain Validation Breakdown (2-Seed Means)

### 3.1 Short vs Long Prefix Buckets (`Official MAPE m (%) / Change MSE m_dec`)

| Bucket | `A0` (`B0-Full`) | `A1` (`Clean-Base`) | `A2` (`PhaseBand-Mamba`) | `A3` (`Analytic-Res`) |
|---|---|---|---|---|
| `[1,2]` | 2.348% / 0.03590 | 2.549% / 0.00100 | 2.629% / 0.00100 | 2.507% / 0.00088 |
| `[3,10]` | 2.126% / 0.00084 | 2.259% / 0.00098 | 2.250% / 0.00090 | 2.187% / 0.00085 |
| `[1,10]` | 2.170% / 0.00770 | 2.317% / 0.00099 | 2.326% / 0.00092 | 2.251% / 0.00086 |
| `[11,30]` | 2.099% / 0.00079 | 2.144% / 0.00092 | 2.140% / 0.00084 | 2.131% / 0.00083 |
| `[31,60]` | 2.103% / 0.00077 | 2.040% / 0.00085 | 2.041% / 0.00078 | 2.075% / 0.00080 |
| `[61,100]` | 2.108% / 0.00078 | 2.035% / 0.00086 | 2.001% / 0.00075 | 2.033% / 0.00077 |
| `[1,100]` | 2.111% / 0.00150 | 2.089% / 0.00088 | 2.076% / 0.00079 | 2.089% / 0.00080 |

### 3.2 Per-Dataset Validation MAPE (`m`, %), Change MSE (`m_dec`), and `R^2` (2-Seed Means)

| Dataset | `A0` MAPE / R² | `A1` MAPE / R² | `A2` MAPE / R² | `A3` MAPE / R² |
|---|---|---|---|---|
| `CALCE` | 2.885% / 0.5127 | 1.457% / 0.8511 | 1.771% / 0.7812 | 1.653% / 0.8080 |
| `HUST` | 1.786% / 0.9042 | 2.489% / 0.7838 | 2.338% / 0.8246 | 2.394% / 0.8082 |
| `ISU_ILCC` | 2.221% / 0.7881 | 2.170% / 0.8108 | 2.277% / 0.7950 | 2.295% / 0.7972 |
| `MATR` | 1.778% / 0.6150 | 1.555% / 0.6153 | 1.603% / 0.6482 | 1.575% / 0.6790 |
| `SNL` | 2.076% / 0.6202 | 1.377% / 0.8177 | 1.723% / 0.7591 | 1.568% / 0.7866 |
| `Stanford_2` | 2.704% / 0.5825 | 2.094% / 0.6874 | 1.983% / 0.7461 | 1.962% / 0.7493 |
| `Tongji` | 1.309% / 0.8704 | 2.051% / 0.5267 | 1.663% / 0.7080 | 1.891% / 0.6984 |

---

**Phase 2B 停机状态**：已完成全部 `4 × 2 = 8` 次训练、独立门禁裁决、A3 消融与分域分析（测试集 `test_accessed = False`），等待下一步指令。
