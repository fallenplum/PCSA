# Bi-Role PR-Mamba — Phase 1 Minimal Mechanism Fast-Check (Validation Report)

- **Primary Gate (`S1-IntraΔ` vs `S1-FUSE`)**: **Intra-NO-GO**
- **Incremental Gate (`S1-BiΔ` vs `S1-IntraΔ`, decoupled)**: **Bi-NO-GO**
- **Test Set Lock**: **`test_accessed = False`** (`171` test batteries strictly untouched).
- **Data Lock**: Li-ion `seed2024` V10 reconstructed cohort (`578` train / `183` val), `EPOCHS=60`, single GPU (`cuda:0`).

## 0. Mandatory Preflight Summary

- S1 Parameter Counts & Parity: `S1-FUSE=822,636`, `S1-IntraΔ=821,712`, `S1-BiΔ=821,184` (max diff **`0.177% <= 1.0%`**).
- Zero-Init Equivalence: `max_abs_diff = 0.0`.
- Step-0 `Δ` Gradients: `S1-IntraΔ d_proj=1.648e-08`, `S1-BiΔ d_proj=1.971e-08`, `S1-BiΔ e_proj=8.489e-08` (`B/C` strictly untouched).
- Missing-Cycle State Preservation, `anchor_age = S - anchor_cn`, Zero-Capacity Exclusion, Dual Metrics, and Shuffle Marginal Invariance: **ALL PASS**.

## 1. Validation Performance & Error Decomposition (2-Seed Means + Per-Seed)

| Arm | Params | Val Official MAPE (%) | Val Fixed-100 Macro MAPE (%) | Total MSE | Anchor MSE | Change MSE | Cross-Term | Overall R² |
|---|---|---|---|---|---|---|---|---|
| `B0` | 24,422,675 | **2.1277** | 2.1936 | 0.000809 | 0.000726 | 0.001385 | -0.001309 | 0.8453 |
| `B8` | 818,604 | **2.1483** | 1.8956 | 0.000973 | 0.000000 | 0.000857 | -0.000000 | 0.8138 |
| `S1-FUSE` | 822,636 | **2.1396** | 1.8978 | 0.000936 | 0.000000 | 0.000825 | -0.000000 | 0.8209 |
| `S1-IntraDelta` | 821,712 | **2.2449** | 2.0036 | 0.001034 | 0.000000 | 0.000893 | -0.000000 | 0.8021 |
| `S1-BiDelta` | 821,184 | **2.1587** | 1.9457 | 0.000970 | 0.000000 | 0.000851 | -0.000000 | 0.8144 |

### Per-Seed Detail, Shuffles & Δ Diagnostics

| Arm | Seed | Official MAPE (%) | Fixed-100 Macro (%) | Change MSE | d-Shuf ΔChgMSE | E-Shuf ΔChgMSE | `||grad Δ_d||` | `||grad Δ_E||` | Local Sat (L/H) | Hist0 Sat (L/H) |
|---|---|---|---|---|---|---|---|---|---|---|
| `B0` | 42 | 2.1549 | 2.2298 | 0.001166 | % | % | - | - | - | - |
| `B0` | 2024 | 2.1005 | 2.1575 | 0.001603 | % | % | - | - | - | - |
| `B8` | 42 | 2.1106 | 1.8935 | 0.000811 | % | % | - | - | - | - |
| `B8` | 2024 | 2.1860 | 1.8977 | 0.000903 | % | % | - | - | - | - |
| `S1-FUSE` | 42 | 2.0536 | 1.8385 | 0.000776 | 5.209% | 0.189% | - | - | 0.05806/0.38521 | 0.0/0.33428 |
| `S1-FUSE` | 2024 | 2.2255 | 1.9570 | 0.000875 | 3.593% | 0.091% | - | - | 0.05509/0.06641 | 0.0/0.08668 |
| `S1-IntraDelta` | 42 | 2.1326 | 1.9541 | 0.000813 | 3.082% | 0.213% | 9.2e-05 | - | 0.0216/0.36524 | 0.0/0.28662 |
| `S1-IntraDelta` | 2024 | 2.3572 | 2.0530 | 0.000972 | -0.003% | 0.014% | 9e-05 | - | 0.01076/0.00023 | 0.0/0.02563 |
| `S1-BiDelta` | 42 | 2.1000 | 1.8936 | 0.000817 | 0.966% | -7.86% | 4.8e-05 | 0.000187 | 0.03593/0.33197 | 0.00537/0.55231 |
| `S1-BiDelta` | 2024 | 2.2174 | 1.9978 | 0.000885 | -0.021% | 0.132% | 3.5e-05 | 0.000109 | 0.00272/0.09064 | 0.00095/0.17522 |

## 2. Gate Adjudication Details

### 2.1 Primary Gate (`S1-IntraΔ` vs `S1-FUSE`) -> **Intra-NO-GO**
- Mean Official MAPE improvement: **`-0.1054 pp`** (per-seed: `[-0.079, -0.1317]`)
- Mean Change MSE relative improvement: **`-7.94%`** (per-seed: `[-4.74, -11.15]`)
- Fixed-100 Macro MAPE delta (`FUSE - IntraΔ`): `[-0.1156, -0.096]` (non-degrading: `False`)
- Frozen `d`-SOC Shuffle Change MSE degradation on `S1-IntraΔ`: **`+1.54%`** (per-seed: `[3.08, -0.0]`)

### 2.2 Incremental Gate (`S1-BiΔ` vs `S1-IntraΔ`, Decoupled) -> **Bi-NO-GO**
- Mean Official MAPE improvement: **`+0.0862 pp`** (per-seed: `[0.0327, 0.1398]`)
- Mean Change MSE relative improvement: **`+4.26%`** (per-seed: `[-0.51, 9.04]`)
- Fixed-100 Macro MAPE delta (`IntraΔ - BiΔ`): `[0.0605, 0.0553]` (non-degrading: `True`)
- Frozen `E`-cycle Shuffle Change MSE degradation on `S1-BiΔ`: **`-3.86%`** (per-seed: `[-7.86, 0.13]`)

### 2.3 Per-Domain Validation `R^2` (2-Seed Means, Multi-Prefix `S=1..100`)

| Arm | `CALCE` | `HUST` | `ISU_ILCC` | `MATR` | `SNL` | `Stanford_2` | `Tongji` |
|---|---|---|---|---|---|---|---|
| `B0` | 0.3227 | 0.9054 | 0.7818 | 0.6232 | 0.6694 | 0.5850 | 0.8615 |
| `B8` | 0.8305 | 0.7317 | 0.7906 | 0.6924 | 0.6262 | 0.7152 | 0.4010 |
| `S1-FUSE` | 0.7411 | 0.7614 | 0.7832 | 0.7241 | 0.7702 | 0.7105 | 0.2846 |
| `S1-IntraDelta` | 0.8426 | 0.7828 | 0.7482 | 0.6533 | 0.7687 | 0.6401 | -0.1382 |
| `S1-BiDelta` | 0.8949 | 0.7801 | 0.7892 | 0.6836 | 0.7791 | 0.6391 | -0.0424 |
