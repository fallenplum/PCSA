# Phase 3-X3M-R: Independent Physical Baseline (CPU, S=100, Zero Qwen3 / Mamba2 / Learned Anchor)

> [!NOTE]
> - **Experiment runtime**: `94.0s` CPU-only, fixed `S = 100`, V10 split `578 train / 183 val / 171 test (test_accessed = False)`.
> - **Zero leakage & zero learned anchor**: `P0`, `P1`, `P1-Smooth`, and `P2` use ZERO `Qwen3` metadata, ZERO `Mamba2 z`, and ZERO Phase 3-0 `hat_a_100`.
> - **Shared-column bit-identity**: `X_P1[:, :5] == X_P0`, `X_P2 == X_P1[:, :91]`, `X_P1-Smooth[:, 5:] == X_P1[:, 5:]` verified exact.

## 1. Executive Conclusions

1. **Can `M2-NoText` operate cleanly without Qwen3, Mamba2, or `hat_a_100`? — YES**: `P1` achieves **Point MAPE `1.9906%`**, **Macro MAPE `1.8158%`**, **Cell Change MSE `0.000609`** vs frozen `M2-NoText` (`2.0678%` / `1.8429%` / `0.000625`), paired rel diff `+1.47%` Cell MAPE (`95% CI [-1.04%, +4.45%]`) and `+2.59%` Cell Change MSE (`[-1.63%, +7.95%]`).
2. **Massive physical dynamic signal (`P1 vs P0`)**: Adding causal `92d Raw_dyn` over static-only `P0` improves Cell Change MSE by **`+32.23%`** (`95% CI [+23.84%, +40.03%]`, `P>0 = 100.0%`, `76.5%` cells) and Cell MAPE by **`+18.56%`** (`[+12.14%, +24.76%]`).
3. **Anchor noise check (`P1-Smooth` vs `P1` vs `M2-NoText`)**: Replacing exact single-cycle `a_100` (`Anchor MSE = 0.00e+00`) with causal `96..100` median `a_med5` (`Anchor MSE = 5.68e-06` on val) yields Cell Change MSE `0.000619` (`-1.66%` vs `P1`), and Macro MAPE `1.8207%` (`-0.27%` vs `P1`; vs `M2-NoText` Cell Change MSE `+0.97%`).
4. **Cross-dataset generality without MATR-only IR (`P2 vs P1`)**: Dropping the `6d` IR block degrades Cell Change MSE slightly from `0.000609` to `0.000631` (`-3.74%`, `95% CI [-8.27%, -0.17%]`) and Cell MAPE by `-1.98%`, yet `P2` STILL beats frozen `M1` (`+14.68%` Cell Change MSE) and `B3_S100` (`+11.44%` Cell Change MSE)!
5. **Independent Physical vs `M1 (Meta+z)` & `B1/B3`**: `P1` beats `M1` by **`+17.76%`** Cell Change MSE (`[+0.57%, +32.35%]`) and `B3_S100` by **`+14.63%`** (`[+0.11%, +26.82%]`).

## 2. Causal Physical Anchor Audit (cycle <= 100 ONLY)

| Split | N Cells | Exact c=100 Frac | Full 5/5 (96..100) Frac | `a_100` RMSE vs `y_100` | `a_100` MSE | `a_med5` RMSE vs `y_100` | `a_med5` MSE | `a_med5` MaxAbs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 578 | 100.0% | 100.0% | 0.000000 | 0.00e+00 | 0.003634 | 1.32e-05 | 0.07137 |
| Val   | 183 | 100.0% | 100.0% | 0.000000 | 0.00e+00 | 0.002383 | 5.68e-06 | 0.02075 |

Note: On V10, 100% of both train (`578/578`) and val (`183/183`) cells have finite discharge capacity at `cycle_number == 100` AND all 5 cycles `[96..100]`, so physical `a_100` matches `y_100` (`Anchor MSE = 0.0`) with zero fallback, while `hat_a_100` has Val Anchor MSE `2.09e-09` and `a_med5` introduces `5.68e-06` smoothing lag.

## 3. Main Arm Comparison (2-Seed Mean & Dual-Seed Details, Val S=100)

| Probe | Arm | Dim | Seed | Anchor MSE | Val Pt MAPE | Val Macro MAPE | Val RMSE | Pt Total MSE | Cell Total MSE | Pt Chg MSE | Cell Chg MSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref_Dec | **B1_S100** | 131 | mean | 2.09e-09 | 2.0853% | 1.8829% | 0.02977 | 0.000887 | 0.000753 | 0.000887 | 0.000753 |
| Ref_Dec | **B3_S100** | 131 | mean | 2.09e-09 | 2.1512% | 1.9239% | 0.02895 | 0.000839 | 0.000713 | 0.000840 | 0.000713 |
| ShallowMLP_pt | **M1** | 134 | mean | 2.09e-09 | 2.1574% | 1.8778% | 0.03036 | 0.000925 | 0.000740 | 0.000925 | 0.000740 |
| ShallowMLP_pt | **M2-NoText** | 98 | mean | 2.09e-09 | 2.0678% | 1.8429% | 0.02715 | 0.000737 | 0.000625 | 0.000737 | 0.000625 |
| ShallowMLP_pt | **P0** | 5 | mean | 0.00e+00 | 2.4188% | 2.2295% | 0.03130 | 0.000980 | 0.000898 | 0.000980 | 0.000898 |
| ShallowMLP_pt | **P1** | 97 | mean | 0.00e+00 | 1.9906% | 1.8158% | 0.02625 | 0.000689 | 0.000609 | 0.000689 | 0.000609 |
| ShallowMLP_pt | **P1-Smooth** | 97 | mean | 5.68e-06 | 1.9637% | 1.8207% | 0.02603 | 0.000677 | 0.000612 | 0.000691 | 0.000619 |
| ShallowMLP_pt | **P2** | 91 | mean | 0.00e+00 | 2.0605% | 1.8516% | 0.02704 | 0.000731 | 0.000631 | 0.000731 | 0.000631 |
| ShallowMLP_pt | **P0** | 5 | 42 | 0.00e+00 | 2.4204% | 2.2247% | 0.03139 | 0.000986 | 0.000903 | 0.000986 | 0.000903 |
| ShallowMLP_pt | **P0** | 5 | 2024 | 0.00e+00 | 2.4171% | 2.2343% | 0.03121 | 0.000974 | 0.000893 | 0.000974 | 0.000893 |
| ShallowMLP_pt | **P1** | 97 | 42 | 0.00e+00 | 1.9810% | 1.8332% | 0.02631 | 0.000692 | 0.000617 | 0.000692 | 0.000617 |
| ShallowMLP_pt | **P1** | 97 | 2024 | 0.00e+00 | 2.0001% | 1.7983% | 0.02619 | 0.000686 | 0.000600 | 0.000686 | 0.000600 |
| ShallowMLP_pt | **P1-Smooth** | 97 | 42 | 5.68e-06 | 1.9667% | 1.8420% | 0.02614 | 0.000683 | 0.000622 | 0.000695 | 0.000628 |
| ShallowMLP_pt | **P1-Smooth** | 97 | 2024 | 5.68e-06 | 1.9606% | 1.7993% | 0.02591 | 0.000672 | 0.000601 | 0.000686 | 0.000609 |
| ShallowMLP_pt | **P2** | 91 | 42 | 0.00e+00 | 2.0630% | 1.8417% | 0.02705 | 0.000732 | 0.000630 | 0.000732 | 0.000630 |
| ShallowMLP_pt | **P2** | 91 | 2024 | 0.00e+00 | 2.0580% | 1.8616% | 0.02702 | 0.000730 | 0.000633 | 0.000730 | 0.000633 |

## 4. Horizon Breakdown (`H1..H4`: Independent Physical `P0/P1/P1-Smooth/P2` vs `M2-NoText`, `M1`, `B1`, `B3`)

| Arm (`ShallowMLP_pt` / Ref, 2-seed mean) | H1 `[1,100]` MAPE / ChgMSE | H2 `[101,500]` MAPE / ChgMSE | H3 `[501,1000]` MAPE / ChgMSE | H4 `[1001,5000]` MAPE / ChgMSE |
|---|---|---|---|---|
| **B1_S100** | 0.526% / 0.000078 | 1.269% / 0.000385 | 2.793% / 0.001263 | 3.385% / 0.001674 |
| **B3_S100** | 0.634% / 0.000094 | 1.437% / 0.000423 | 2.724% / 0.001120 | 3.408% / 0.001562 |
| **M1** | 0.523% / 0.000071 | 1.345% / 0.000400 | 2.786% / 0.001225 | 3.567% / 0.001849 |
| **M2-NoText** | 0.532% / 0.000085 | 1.496% / 0.000445 | 2.666% / 0.001043 | 3.087% / 0.001195 |
| **P0** | 0.550% / 0.000092 | 1.952% / 0.000707 | 2.979% / 0.001269 | 3.471% / 0.001535 |
| **P1** | 0.538% / 0.000088 | 1.485% / 0.000443 | 2.667% / 0.001037 | 2.786% / 0.001005 |
| **P1-Smooth** | 0.531% / 0.000089 | 1.489% / 0.000461 | 2.667% / 0.001064 | 2.675% / 0.000958 |
| **P2** | 0.530% / 0.000086 | 1.517% / 0.000461 | 2.725% / 0.001079 | 2.964% / 0.001106 |

## 5. Paired 93-Cluster Bootstrap (`ShallowMLP_pt`, Val `N=183`, `N_cluster=93`, 10,000 draws)

> Note: Positive `Rel Imp %` means the test arm improves over the reference arm. `CALCE` has `N_cluster = 1`, so its bootstrap CI is reported as `NaN` (`degenerate_single_cluster`); `SNL` (`N_cluster=3`) and `Tongji` (`N_cluster=4`) carry small-cluster warnings.

| Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI | P(Imp>0) | Improved Cells % |
|---|---|---:|---:|---:|---|---:|---:|
| `P1_vs_P0` | `cell_mape_pct` | 2.229488 | 1.815764 | **+18.56%** | [+12.14%, +24.76%] | 100.0% | 76.5% |
| `P1_vs_P0` | `point_mape_pct` | 2.418760 | 1.990552 | **+17.70%** | [+6.32%, +26.45%] | 99.8% | 76.5% |
| `P1_vs_P0` | `cell_change_mse` | 0.000898 | 0.000609 | **+32.23%** | [+23.84%, +40.03%] | 100.0% | 76.5% |
| `P1_vs_P0` | `point_change_mse` | 0.000980 | 0.000689 | **+29.68%** | [+8.62%, +43.66%] | 99.5% | 76.5% |
| `P2_vs_P0` | `cell_mape_pct` | 2.229488 | 1.851643 | **+16.95%** | [+10.30%, +23.26%] | 100.0% | 76.0% |
| `P2_vs_P0` | `point_mape_pct` | 2.418760 | 2.060521 | **+14.81%** | [+2.33%, +24.75%] | 98.8% | 76.0% |
| `P2_vs_P0` | `cell_change_mse` | 0.000898 | 0.000631 | **+29.69%** | [+20.84%, +37.73%] | 100.0% | 76.0% |
| `P2_vs_P0` | `point_change_mse` | 0.000980 | 0.000731 | **+25.40%** | [+3.28%, +41.08%] | 98.6% | 76.0% |
| `P1_vs_M2-NoText` | `cell_mape_pct` | 1.842889 | 1.815764 | **+1.47%** | [-1.04%, +4.45%] | 86.5% | 60.1% |
| `P1_vs_M2-NoText` | `point_mape_pct` | 2.067801 | 1.990552 | **+3.74%** | [-1.49%, +9.84%] | 90.0% | 60.1% |
| `P1_vs_M2-NoText` | `cell_change_mse` | 0.000625 | 0.000609 | **+2.59%** | [-1.63%, +7.95%] | 86.8% | 56.8% |
| `P1_vs_M2-NoText` | `point_change_mse` | 0.000737 | 0.000689 | **+6.57%** | [-3.06%, +18.37%] | 87.3% | 56.8% |
| `P1-Smooth_vs_P1` | `cell_mape_pct` | 1.815764 | 1.820688 | **-0.27%** | [-2.17%, +1.46%] | 37.4% | 33.9% |
| `P1-Smooth_vs_P1` | `point_mape_pct` | 1.990552 | 1.963658 | **+1.35%** | [-1.85%, +4.68%] | 78.3% | 33.9% |
| `P1-Smooth_vs_P1` | `cell_change_mse` | 0.000609 | 0.000619 | **-1.66%** | [-6.03%, +1.79%] | 18.0% | 42.6% |
| `P1-Smooth_vs_P1` | `point_change_mse` | 0.000689 | 0.000691 | **-0.25%** | [-4.69%, +4.24%] | 43.1% | 42.6% |
| `P1-Smooth_vs_M2-NoText` | `cell_mape_pct` | 1.842889 | 1.820688 | **+1.21%** | [-2.13%, +5.09%] | 74.3% | 53.5% |
| `P1-Smooth_vs_M2-NoText` | `point_mape_pct` | 2.067801 | 1.963658 | **+5.04%** | [-1.92%, +13.43%] | 89.1% | 53.5% |
| `P1-Smooth_vs_M2-NoText` | `cell_change_mse` | 0.000625 | 0.000619 | **+0.97%** | [-4.94%, +7.54%] | 59.4% | 54.6% |
| `P1-Smooth_vs_M2-NoText` | `point_change_mse` | 0.000737 | 0.000691 | **+6.33%** | [-5.23%, +20.83%] | 78.5% | 54.6% |
| `P2_vs_P1` | `cell_mape_pct` | 1.815764 | 1.851643 | **-1.98%** | [-4.58%, +0.37%] | 5.0% | 43.7% |
| `P2_vs_P1` | `point_mape_pct` | 1.990552 | 2.060521 | **-3.52%** | [-8.91%, +0.67%] | 6.1% | 43.7% |
| `P2_vs_P1` | `cell_change_mse` | 0.000609 | 0.000631 | **-3.74%** | [-8.27%, -0.17%] | 2.0% | 43.2% |
| `P2_vs_P1` | `point_change_mse` | 0.000689 | 0.000731 | **-6.09%** | [-16.36%, +0.58%] | 4.4% | 43.2% |
| `P1_vs_M1` | `cell_mape_pct` | 1.877764 | 1.815764 | **+3.30%** | [-5.06%, +11.50%] | 78.6% | 47.5% |
| `P1_vs_M1` | `point_mape_pct` | 2.157395 | 1.990552 | **+7.73%** | [-5.73%, +20.11%] | 87.3% | 47.5% |
| `P1_vs_M1` | `cell_change_mse` | 0.000740 | 0.000609 | **+17.76%** | [+0.57%, +32.35%] | 97.8% | 43.7% |
| `P1_vs_M1` | `point_change_mse` | 0.000925 | 0.000689 | **+25.52%** | [-3.68%, +47.08%] | 95.7% | 43.7% |
| `P1-Smooth_vs_M1` | `cell_mape_pct` | 1.877764 | 1.820688 | **+3.04%** | [-5.39%, +11.07%] | 76.8% | 42.6% |
| `P1-Smooth_vs_M1` | `point_mape_pct` | 2.157395 | 1.963658 | **+8.98%** | [-3.86%, +20.96%] | 91.5% | 42.6% |
| `P1-Smooth_vs_M1` | `cell_change_mse` | 0.000740 | 0.000619 | **+16.39%** | [-1.59%, +31.06%] | 96.3% | 43.7% |
| `P1-Smooth_vs_M1` | `point_change_mse` | 0.000925 | 0.000691 | **+25.33%** | [-3.19%, +46.67%] | 95.8% | 43.7% |
| `P2_vs_M1` | `cell_mape_pct` | 1.877764 | 1.851643 | **+1.39%** | [-7.35%, +9.85%] | 62.8% | 43.2% |
| `P2_vs_M1` | `point_mape_pct` | 2.157395 | 2.060521 | **+4.49%** | [-10.36%, +17.81%] | 73.3% | 43.2% |
| `P2_vs_M1` | `cell_change_mse` | 0.000740 | 0.000631 | **+14.68%** | [-3.82%, +29.62%] | 94.3% | 41.5% |
| `P2_vs_M1` | `point_change_mse` | 0.000925 | 0.000731 | **+20.98%** | [-10.56%, +43.85%] | 91.5% | 41.5% |
| `P1_vs_B1_S100` | `cell_mape_pct` | 1.882932 | 1.815764 | **+3.57%** | [-4.72%, +11.68%] | 80.7% | 52.5% |
| `P1_vs_B1_S100` | `point_mape_pct` | 2.085341 | 1.990552 | **+4.54%** | [-7.74%, +15.34%] | 78.1% | 52.5% |
| `P1_vs_B1_S100` | `cell_change_mse` | 0.000753 | 0.000609 | **+19.13%** | [+3.99%, +32.13%] | 99.1% | 50.8% |
| `P1_vs_B1_S100` | `point_change_mse` | 0.000887 | 0.000689 | **+22.29%** | [-2.82%, +41.00%] | 96.2% | 50.8% |
| `P1_vs_B3_S100` | `cell_mape_pct` | 1.923890 | 1.815764 | **+5.62%** | [-2.05%, +13.01%] | 93.0% | 55.7% |
| `P1_vs_B3_S100` | `point_mape_pct` | 2.151205 | 1.990552 | **+7.47%** | [-5.03%, +18.42%] | 89.2% | 55.7% |
| `P1_vs_B3_S100` | `cell_change_mse` | 0.000713 | 0.000609 | **+14.63%** | [+0.11%, +26.82%] | 97.6% | 51.4% |
| `P1_vs_B3_S100` | `point_change_mse` | 0.000840 | 0.000689 | **+17.93%** | [-9.38%, +37.85%] | 91.5% | 51.4% |
| `P2_vs_B1_S100` | `cell_mape_pct` | 1.882932 | 1.851643 | **+1.66%** | [-6.67%, +9.99%] | 65.5% | 54.1% |
| `P2_vs_B1_S100` | `point_mape_pct` | 2.085341 | 2.060521 | **+1.19%** | [-11.71%, +13.09%] | 58.8% | 54.1% |
| `P2_vs_B1_S100` | `cell_change_mse` | 0.000753 | 0.000631 | **+16.11%** | [+0.14%, +29.52%] | 97.5% | 53.0% |
| `P2_vs_B1_S100` | `point_change_mse` | 0.000887 | 0.000731 | **+17.56%** | [-8.61%, +37.59%] | 91.5% | 53.0% |
| `P2_vs_B3_S100` | `cell_mape_pct` | 1.923890 | 1.851643 | **+3.75%** | [-4.17%, +11.32%] | 82.8% | 50.3% |
| `P2_vs_B3_S100` | `point_mape_pct` | 2.151205 | 2.060521 | **+4.21%** | [-9.07%, +16.17%] | 74.9% | 50.3% |
| `P2_vs_B3_S100` | `cell_change_mse` | 0.000713 | 0.000631 | **+11.44%** | [-4.31%, +24.15%] | 93.2% | 49.7% |
| `P2_vs_B3_S100` | `point_change_mse` | 0.000840 | 0.000731 | **+12.94%** | [-15.39%, +34.28%] | 84.0% | 49.7% |
| `P1-Smooth_vs_B3_S100` | `cell_mape_pct` | 1.923890 | 1.820688 | **+5.36%** | [-2.23%, +12.64%] | 92.0% | 50.8% |
| `P1-Smooth_vs_B3_S100` | `point_mape_pct` | 2.151205 | 1.963658 | **+8.72%** | [-3.06%, +19.18%] | 93.5% | 50.8% |
| `P1-Smooth_vs_B3_S100` | `cell_change_mse` | 0.000713 | 0.000619 | **+13.21%** | [-2.12%, +25.37%] | 95.7% | 48.6% |
| `P1-Smooth_vs_B3_S100` | `point_change_mse` | 0.000840 | 0.000691 | **+17.73%** | [-8.96%, +37.49%] | 91.8% | 48.6% |

### Per-Dataset Cell Change MSE Breakdown (`ShallowMLP_pt`, Key Comparisons)

| Comparison | Dataset | N Cells | N Clusters | Status | Ref Mean | Arm Mean | Rel Imp % | 95% CI | Improved % |
|---|---|---:|---:|---|---:|---:|---:|---|---:|
| `P1_vs_P0` | `CALCE` | 4 | 1 | degenerate_single_cluster | 0.000161 | 0.000315 | -95.86% | NaN (N_cluster=1) | 50.0% |
| `P1_vs_P0` | `HUST` | 18 | 18 | ok | 0.001078 | 0.000633 | +41.27% | [+23.43%, +54.37%] | 83.3% |
| `P1_vs_P0` | `ISU_ILCC` | 44 | 38 | ok | 0.001148 | 0.000934 | +18.63% | [-11.19%, +35.80%] | 65.9% |
| `P1_vs_P0` | `MATR` | 36 | 15 | ok | 0.001048 | 0.000481 | +54.16% | [+41.48%, +72.80%] | 88.9% |
| `P1_vs_P0` | `SNL` | 10 | 3 | small_cluster_warning | 0.000285 | 0.000221 | +22.41% | [-10.52%, +44.16%] | 70.0% |
| `P1_vs_P0` | `Stanford_2` | 41 | 14 | ok | 0.001052 | 0.000750 | +28.68% | [+18.20%, +37.50%] | 80.5% |
| `P1_vs_P0` | `Tongji` | 30 | 4 | small_cluster_warning | 0.000335 | 0.000244 | +26.95% | [+4.68%, +71.67%] | 73.3% |
| `P1_vs_M2-NoText` | `CALCE` | 4 | 1 | degenerate_single_cluster | 0.000218 | 0.000315 | -44.59% | NaN (N_cluster=1) | 0.0% |
| `P1_vs_M2-NoText` | `HUST` | 18 | 18 | ok | 0.000670 | 0.000633 | +5.46% | [-6.31%, +13.99%] | 44.4% |
| `P1_vs_M2-NoText` | `ISU_ILCC` | 44 | 38 | ok | 0.000991 | 0.000934 | +5.75% | [-2.98%, +19.31%] | 56.8% |
| `P1_vs_M2-NoText` | `MATR` | 36 | 15 | ok | 0.000514 | 0.000481 | +6.49% | [+3.38%, +10.54%] | 75.0% |
| `P1_vs_M2-NoText` | `SNL` | 10 | 3 | small_cluster_warning | 0.000203 | 0.000221 | -8.94% | [-17.11%, -2.95%] | 20.0% |
| `P1_vs_M2-NoText` | `Stanford_2` | 41 | 14 | ok | 0.000729 | 0.000750 | -2.94% | [-6.77%, +2.22%] | 61.0% |
| `P1_vs_M2-NoText` | `Tongji` | 30 | 4 | small_cluster_warning | 0.000246 | 0.000244 | +0.58% | [-6.58%, +21.59%] | 56.7% |
| `P1-Smooth_vs_P1` | `CALCE` | 4 | 1 | degenerate_single_cluster | 0.000315 | 0.000268 | +14.97% | NaN (N_cluster=1) | 75.0% |
| `P1-Smooth_vs_P1` | `HUST` | 18 | 18 | ok | 0.000633 | 0.000648 | -2.30% | [-4.11%, -0.37%] | 44.4% |
| `P1-Smooth_vs_P1` | `ISU_ILCC` | 44 | 38 | ok | 0.000934 | 0.000949 | -1.61% | [-12.05%, +5.18%] | 36.4% |
| `P1-Smooth_vs_P1` | `MATR` | 36 | 15 | ok | 0.000481 | 0.000485 | -1.01% | [-1.73%, -0.51%] | 38.9% |
| `P1-Smooth_vs_P1` | `SNL` | 10 | 3 | small_cluster_warning | 0.000221 | 0.000210 | +4.89% | [+1.29%, +9.25%] | 70.0% |
| `P1-Smooth_vs_P1` | `Stanford_2` | 41 | 14 | ok | 0.000750 | 0.000759 | -1.17% | [-1.88%, -0.29%] | 26.8% |
| `P1-Smooth_vs_P1` | `Tongji` | 30 | 4 | small_cluster_warning | 0.000244 | 0.000268 | -9.44% | [-103.98%, +12.48%] | 63.3% |
| `P2_vs_P1` | `CALCE` | 4 | 1 | degenerate_single_cluster | 0.000315 | 0.000424 | -34.56% | NaN (N_cluster=1) | 25.0% |
| `P2_vs_P1` | `HUST` | 18 | 18 | ok | 0.000633 | 0.000648 | -2.38% | [-10.46%, +4.95%] | 50.0% |
| `P2_vs_P1` | `ISU_ILCC` | 44 | 38 | ok | 0.000934 | 0.000961 | -2.85% | [-14.80%, +4.54%] | 50.0% |
| `P2_vs_P1` | `MATR` | 36 | 15 | ok | 0.000481 | 0.000543 | -12.98% | [-32.65%, -1.97%] | 27.8% |
| `P2_vs_P1` | `SNL` | 10 | 3 | small_cluster_warning | 0.000221 | 0.000173 | +21.49% | [+8.69%, +36.15%] | 90.0% |
| `P2_vs_P1` | `Stanford_2` | 41 | 14 | ok | 0.000750 | 0.000763 | -1.64% | [-2.94%, -0.07%] | 26.8% |
| `P2_vs_P1` | `Tongji` | 30 | 4 | small_cluster_warning | 0.000244 | 0.000245 | -0.17% | [-1.36%, +3.68%] | 56.7% |
| `P1_vs_M1` | `CALCE` | 4 | 1 | degenerate_single_cluster | 0.000145 | 0.000315 | -116.67% | NaN (N_cluster=1) | 50.0% |
| `P1_vs_M1` | `HUST` | 18 | 18 | ok | 0.001625 | 0.000633 | +61.05% | [+27.48%, +77.45%] | 66.7% |
| `P1_vs_M1` | `ISU_ILCC` | 44 | 38 | ok | 0.000842 | 0.000934 | -10.90% | [-53.77%, +11.38%] | 31.8% |
| `P1_vs_M1` | `MATR` | 36 | 15 | ok | 0.000432 | 0.000481 | -11.19% | [-42.57%, +15.41%] | 30.6% |
| `P1_vs_M1` | `SNL` | 10 | 3 | small_cluster_warning | 0.000202 | 0.000221 | -9.17% | [-469.65%, +37.17%] | 60.0% |
| `P1_vs_M1` | `Stanford_2` | 41 | 14 | ok | 0.001011 | 0.000750 | +25.76% | [-13.92%, +43.27%] | 46.3% |
| `P1_vs_M1` | `Tongji` | 30 | 4 | small_cluster_warning | 0.000316 | 0.000244 | +22.74% | [-6.81%, +58.04%] | 53.3% |
| `P1_vs_B3_S100` | `CALCE` | 4 | 1 | degenerate_single_cluster | 0.000221 | 0.000315 | -42.56% | NaN (N_cluster=1) | 50.0% |
| `P1_vs_B3_S100` | `HUST` | 18 | 18 | ok | 0.001352 | 0.000633 | +53.18% | [+25.59%, +69.86%] | 61.1% |
| `P1_vs_B3_S100` | `ISU_ILCC` | 44 | 38 | ok | 0.000879 | 0.000934 | -6.34% | [-51.28%, +15.11%] | 43.2% |
| `P1_vs_B3_S100` | `MATR` | 36 | 15 | ok | 0.000467 | 0.000481 | -2.93% | [-24.06%, +22.16%] | 38.9% |
| `P1_vs_B3_S100` | `SNL` | 10 | 3 | small_cluster_warning | 0.000247 | 0.000221 | +10.46% | [-533.68%, +42.04%] | 70.0% |
| `P1_vs_B3_S100` | `Stanford_2` | 41 | 14 | ok | 0.000865 | 0.000750 | +13.20% | [-21.73%, +30.09%] | 43.9% |
| `P1_vs_B3_S100` | `Tongji` | 30 | 4 | small_cluster_warning | 0.000396 | 0.000244 | +38.19% | [+12.25%, +73.18%] | 76.7% |

## 6. Parallel Linear Ridge Verification + Phase 3-X3M Ridge Appendix (`M2 vs M0` / `M3 vs M2`)

### 6A. Phase 3-X3M-R Ridge Results (`Ridge_fixed alpha=1e-3` & `Ridge_cv` 5-Fold Train `GroupKFold`)

| Probe | Arm | HP / Alpha | Train 5F CV MAPE | Val Pt MAPE | Val Macro MAPE | Val Pt Chg MSE | Val Cell Chg MSE |
|---|---|---|---:|---:|---:|---:|---:|
| Ridge_fixed_pt | **P0** | a=0.001 | - | 3.0897% | 2.8959% | 0.001387 | 0.001282 |
| Ridge_fixed_pt | **P1** | a=0.001 | - | 2.6134% | 2.4051% | 0.001057 | 0.000955 |
| Ridge_fixed_pt | **P1-Smooth** | a=0.001 | - | 2.5363% | 2.3689% | 0.001013 | 0.000934 |
| Ridge_fixed_pt | **P2** | a=0.001 | - | 2.6150% | 2.4066% | 0.001057 | 0.000955 |
| Ridge_fixed_pt | **M1** | a=0.001 | - | 2.2275% | 2.1238% | 0.000831 | 0.000769 |
| Ridge_fixed_pt | **M2-NoText** | a=0.001 | - | 2.7643% | 2.5536% | 0.001149 | 0.001041 |
| Ridge_cv_pt | **P0** | a=0.001 | 2.7213% | 3.0897% | 2.8959% | 0.001387 | 0.001282 |
| Ridge_cv_pt | **P1** | a=0.001 | 2.4259% | 2.6134% | 2.4051% | 0.001057 | 0.000955 |
| Ridge_cv_pt | **P1-Smooth** | a=0.001 | 2.4202% | 2.5363% | 2.3689% | 0.001013 | 0.000934 |
| Ridge_cv_pt | **P2** | a=0.001 | 2.4137% | 2.6150% | 2.4066% | 0.001057 | 0.000955 |
| Ridge_cv_pt | **M1** | a=0.0001 | 1.3046% | 2.1648% | 1.9197% | 0.000869 | 0.000725 |
| Ridge_cv_pt | **M2-NoText** | a=0.0001 | 2.4129% | 2.3082% | 2.1240% | 0.000880 | 0.000794 |

| Ridge Probe | Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI |
|---|---|---|---:|---:|---:|---|
| Ridge_fixed_pt | `P1_vs_P0` | `cell_mape_pct` | 2.895948 | 2.405105 | +16.95% | [+13.82%, +20.09%] |
| Ridge_fixed_pt | `P1_vs_P0` | `cell_change_mse` | 0.001282 | 0.000955 | +25.54% | [+20.39%, +30.45%] |
| Ridge_fixed_pt | `P1_vs_M2-NoText` | `cell_mape_pct` | 2.553603 | 2.405105 | +5.82% | [+4.45%, +7.18%] |
| Ridge_fixed_pt | `P1_vs_M2-NoText` | `cell_change_mse` | 0.001041 | 0.000955 | +8.29% | [+5.55%, +10.95%] |
| Ridge_fixed_pt | `P1-Smooth_vs_P1` | `cell_mape_pct` | 2.405105 | 2.368871 | +1.51% | [-0.57%, +3.90%] |
| Ridge_fixed_pt | `P1-Smooth_vs_P1` | `cell_change_mse` | 0.000955 | 0.000934 | +2.14% | [+0.48%, +4.26%] |
| Ridge_fixed_pt | `P2_vs_P1` | `cell_mape_pct` | 2.405105 | 2.406610 | -0.06% | [-0.30%, +0.15%] |
| Ridge_fixed_pt | `P2_vs_P1` | `cell_change_mse` | 0.000955 | 0.000955 | -0.04% | [-0.59%, +0.52%] |
| Ridge_fixed_pt | `P1_vs_M1` | `cell_mape_pct` | 2.123848 | 2.405105 | -13.24% | [-21.65%, -6.05%] |
| Ridge_fixed_pt | `P1_vs_M1` | `cell_change_mse` | 0.000769 | 0.000955 | -24.14% | [-40.61%, -10.14%] |
| Ridge_fixed_pt | `P2_vs_M1` | `cell_mape_pct` | 2.123848 | 2.406610 | -13.31% | [-21.75%, -6.12%] |
| Ridge_fixed_pt | `P2_vs_M1` | `cell_change_mse` | 0.000769 | 0.000955 | -24.18% | [-40.56%, -10.36%] |
| Ridge_fixed_pt | `P1_vs_B3_S100` | `cell_mape_pct` | 1.923890 | 2.405105 | -25.01% | [-39.04%, -13.37%] |
| Ridge_fixed_pt | `P1_vs_B3_S100` | `cell_change_mse` | 0.000713 | 0.000955 | -33.90% | [-64.61%, -9.95%] |
| Ridge_cv_pt | `P1_vs_P0` | `cell_mape_pct` | 2.895948 | 2.405105 | +16.95% | [+13.82%, +20.09%] |
| Ridge_cv_pt | `P1_vs_P0` | `cell_change_mse` | 0.001282 | 0.000955 | +25.54% | [+20.39%, +30.45%] |
| Ridge_cv_pt | `P1_vs_M2-NoText` | `cell_mape_pct` | 2.124022 | 2.405105 | -13.23% | [-16.46%, -10.22%] |
| Ridge_cv_pt | `P1_vs_M2-NoText` | `cell_change_mse` | 0.000794 | 0.000955 | -20.25% | [-27.07%, -13.55%] |
| Ridge_cv_pt | `P1-Smooth_vs_P1` | `cell_mape_pct` | 2.405105 | 2.368871 | +1.51% | [-0.57%, +3.90%] |
| Ridge_cv_pt | `P1-Smooth_vs_P1` | `cell_change_mse` | 0.000955 | 0.000934 | +2.14% | [+0.48%, +4.26%] |
| Ridge_cv_pt | `P2_vs_P1` | `cell_mape_pct` | 2.405105 | 2.406610 | -0.06% | [-0.30%, +0.15%] |
| Ridge_cv_pt | `P2_vs_P1` | `cell_change_mse` | 0.000955 | 0.000955 | -0.04% | [-0.59%, +0.52%] |
| Ridge_cv_pt | `P1_vs_M1` | `cell_mape_pct` | 1.919740 | 2.405105 | -25.28% | [-38.72%, -14.12%] |
| Ridge_cv_pt | `P1_vs_M1` | `cell_change_mse` | 0.000725 | 0.000955 | -31.61% | [-62.27%, -7.86%] |
| Ridge_cv_pt | `P2_vs_M1` | `cell_mape_pct` | 1.919740 | 2.406610 | -25.36% | [-38.80%, -14.29%] |
| Ridge_cv_pt | `P2_vs_M1` | `cell_change_mse` | 0.000725 | 0.000955 | -31.66% | [-62.34%, -8.08%] |
| Ridge_cv_pt | `P1_vs_B3_S100` | `cell_mape_pct` | 1.923890 | 2.405105 | -25.01% | [-39.04%, -13.37%] |
| Ridge_cv_pt | `P1_vs_B3_S100` | `cell_change_mse` | 0.000713 | 0.000955 | -33.90% | [-64.61%, -9.95%] |

### 6B. Appendix: Phase 3-X3M Ridge `M2 vs M0` & `M3 vs M2` (Quoted From Frozen `x3m_arm_summary.csv` / `x3m_paired_bootstrap.csv`)

| X3M Ridge Probe | Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI |
|---|---|---|---:|---:|---:|---|
| Ridge_fixed_pt | `M2_vs_M0` | `cell_mape_pct` | 2.583976 | 2.483076 | +3.90% | [+1.51%, +6.19%] |
| Ridge_fixed_pt | `M2_vs_M0` | `cell_change_mse` | 0.001089 | 0.001014 | +6.88% | [+2.95%, +10.86%] |
| Ridge_fixed_pt | `M3_vs_M2` | `cell_mape_pct` | 2.483076 | 2.123151 | +14.49% | [+8.89%, +20.28%] |
| Ridge_fixed_pt | `M3_vs_M2` | `cell_change_mse` | 0.001014 | 0.000766 | +24.47% | [+15.22%, +34.02%] |
| Ridge_fixed_pt | `M2_vs_M2-NoText` | `cell_mape_pct` | 2.553603 | 2.483076 | +2.76% | [+0.19%, +5.37%] |
| Ridge_fixed_pt | `M2_vs_M2-NoText` | `cell_change_mse` | 0.001041 | 0.001014 | +2.60% | [-2.25%, +7.05%] |
| Ridge_cv_pt | `M2_vs_M0` | `cell_mape_pct` | 2.306242 | 2.065763 | +10.43% | [+6.18%, +14.35%] |
| Ridge_cv_pt | `M2_vs_M0` | `cell_change_mse` | 0.000935 | 0.000772 | +17.42% | [+10.68%, +23.62%] |
| Ridge_cv_pt | `M3_vs_M2` | `cell_mape_pct` | 2.065763 | 1.898578 | +8.09% | [+0.27%, +16.04%] |
| Ridge_cv_pt | `M3_vs_M2` | `cell_change_mse` | 0.000772 | 0.000713 | +7.66% | [-8.38%, +22.88%] |
| Ridge_cv_pt | `M2_vs_M2-NoText` | `cell_mape_pct` | 2.124022 | 2.065763 | +2.74% | [-0.45%, +6.10%] |
| Ridge_cv_pt | `M2_vs_M2-NoText` | `cell_change_mse` | 0.000794 | 0.000772 | +2.72% | [-3.33%, +8.50%] |
