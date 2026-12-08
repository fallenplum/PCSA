# Phase 6B-1 — CE Calibration & Evolution Decoupling Report (`CE0` vs `CE3`)

> [!IMPORTANT]
> - **Hardware Lock**: `hostname = polaris`, `device = cuda:0` (`NVIDIA GeForce RTX 4060 Laptop GPU`, `UUID = GPU-9294df8c-6223-701f-3429-4614156ed99d`).
> - **Certified Bundle (`test_accessed = False`)**: `scheme = scheme_b_causal_obs_open`, `data_hash = d1861cdd698e...`, `prep_hash = bbcbd857aaed...`, `train_id_sha = 56de1292da05...`, `val_id_sha = 6f6ecfdbcb83...`.
> - **Shared Frozen Calibration**: Single `compute_oof_calibration_predictions` per `(fold, seed)` shared cleanly by `CE0` (11052 params) and slim `CE3` (17709 params, `EVO_WD=0.05`).

## 1. Gate 0 Verification Summary

- **OOF Isolation (`+1000` corrupt inner val)**: max diff = `0.0e+00`
- **Future Perturbation Invariance (`S in {10,25,50}`)**: max diff = `0.0e+00`
- **Zero-Init Step-0 Check**: `max|CE3_init - CE0| = 0.0e+00`, `step0_grad_abs_max = 8.144e-02`
- **Fold 0 (`CALCE`) Smoke Run**: completed on `cuda:0` in `18.29s` (all finite).

## 2. Main LODO (`578`) & `VAL_183` (`183`) Results (Dual-Seed `42 / 2024`, `ALL_S`)

| Split | Arm | Seed | PtMAPE (%) | CellMAPE (%) | DS-Macro MAPE | PtChgMSE | CellChgMSE | DS-Macro ChgMSE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LODO_578 | *Ref: C2-EndpointRepeat* | mean | 4.07831 | 3.50516 | - | 0.0026185 | 0.0018448 | - |
| LODO_578 | *Ref: C2-GPU* | mean | 3.98900 | 3.44100 | - | 0.0025220 | 0.0017990 | - |
| LODO_578 | `CE0` | 42 | 3.99670 | 3.41505 | 3.18774 | 0.0025261 | 0.0017714 | 0.0015369 |
| LODO_578 | `CE0` | 2024 | 4.16163 | 3.59670 | 3.39788 | 0.0027118 | 0.0019187 | 0.0016717 |
| LODO_578 | `CE0` | mean | 4.07917 | 3.50587 | 3.29281 | 0.0026189 | 0.0018451 | 0.0016043 |
| LODO_578 | `CE3` | 42 | 4.32745 | 3.95647 | 3.78056 | 0.0025913 | 0.0021579 | 0.0019134 |
| LODO_578 | `CE3` | 2024 | 4.60282 | 4.02236 | 3.79097 | 0.0030681 | 0.0022396 | 0.0020167 |
| LODO_578 | `CE3` | mean | 4.46514 | 3.98942 | 3.78576 | 0.0028297 | 0.0021987 | 0.0019651 |
| VAL_183 | `CE0` | 42 | 2.22670 | 2.04063 | 1.88374 | 0.0008855 | 0.0008228 | 0.0006822 |
| VAL_183 | `CE0` | 2024 | 2.22954 | 2.04064 | 1.91295 | 0.0009217 | 0.0008277 | 0.0007011 |
| VAL_183 | `CE0` | mean | 2.22812 | 2.04063 | 1.89834 | 0.0009036 | 0.0008253 | 0.0006916 |
| VAL_183 | `CE3` | 42 | 2.27699 | 2.06790 | 2.01578 | 0.0009189 | 0.0008398 | 0.0007446 |
| VAL_183 | `CE3` | 2024 | 2.30794 | 2.07560 | 1.94105 | 0.0009567 | 0.0008441 | 0.0007172 |
| VAL_183 | `CE3` | mean | 2.29247 | 2.07175 | 1.97842 | 0.0009378 | 0.0008420 | 0.0007309 |

## 3. Residual Decomposition $\Delta\text{MSE} = 2\mathbb{E}[e_0 r] + \mathbb{E}[r^2]$ (`CE3 - CE0`, 2-Seed Mean)

| Scope | Group | `S` | Horizon | Pt `ΔMSE` | `2E[e0 r]` (Pt) | `E[r^2]` (Pt) | Cell `ΔMSE` | `2E[e0 r]` (Cell) | `E[r^2]` (Cell) | `r` RMS |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LODO_578 | ALL | ALL_S | ALL_FUTURE | +0.0002107 | -0.0004711 | 0.0006818 | +0.0003537 | -0.0000787 | 0.0004324 | 0.02518 |
| LODO_578 | ALL | 10 | ALL_FUTURE | +0.0004528 | -0.0002696 | 0.0007224 | +0.0004230 | -0.0000290 | 0.0004520 | 0.02580 |
| LODO_578 | ALL | 25 | ALL_FUTURE | +0.0003318 | -0.0003652 | 0.0006970 | +0.0004229 | -0.0000166 | 0.0004394 | 0.02562 |
| LODO_578 | ALL | 50 | ALL_FUTURE | +0.0001549 | -0.0004131 | 0.0005680 | +0.0003293 | -0.0000327 | 0.0003620 | 0.02313 |
| LODO_578 | ALL | 100 | ALL_FUTURE | -0.0001331 | -0.0008739 | 0.0007408 | +0.0002468 | -0.0002295 | 0.0004763 | 0.02602 |
| VAL_183 | ALL | ALL_S | ALL_FUTURE | +0.0000342 | -0.0000286 | 0.0000628 | +0.0000167 | -0.0000303 | 0.0000470 | 0.00780 |
| VAL_183 | ALL | 10 | ALL_FUTURE | +0.0000109 | -0.0000831 | 0.0000940 | +0.0000031 | -0.0000684 | 0.0000716 | 0.00945 |
| VAL_183 | ALL | 25 | ALL_FUTURE | +0.0000388 | -0.0000254 | 0.0000641 | +0.0000216 | -0.0000293 | 0.0000509 | 0.00796 |
| VAL_183 | ALL | 50 | ALL_FUTURE | +0.0000566 | +0.0000074 | 0.0000492 | +0.0000342 | +0.0000039 | 0.0000303 | 0.00692 |
| VAL_183 | ALL | 100 | ALL_FUTURE | +0.0000316 | -0.0000091 | 0.0000407 | +0.0000151 | -0.0000100 | 0.0000250 | 0.00629 |

## 4. `h=500, S=100` Between-Domain Bias & Within-Domain Spearman Rank (`LODO_578`)

| Arm | Seed Convention | Total MSE | Between Bias MSE (`%`) | Within Demeaned MSE | Spearman Macro | Spearman Pooled |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `CE0` | mean | 0.003277 | 0.001416 (43.2%) | 0.001861 | 0.1216 | 0.0737 |
| `CE3` | mean | 0.003781 | 0.001765 (46.7%) | 0.002016 | 0.2099 | 0.0958 |
| `CE0` | ens_mean | 0.003218 | 0.001368 (42.5%) | 0.001851 | 0.1160 | 0.0754 |
| `CE3` | ens_mean | 0.003462 | 0.001478 (42.7%) | 0.001985 | 0.2386 | 0.0991 |

## 5. Paired Cluster Bootstrap (`CE3 vs CE0`, `2,000` Resamples by `aging_condition_id`, `ALL_S`)

| Scope | Metric | `CE0` | `CE3` | Rel Imp (%) | 95% CI (%) | Prob+ (%) | Improved Cells (%) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| LODO_578 | `cell_mape_pct` | 3.505874 | 3.989416 | -13.79% | [-18.80%, -9.07%] | 0.0% | 22.3% |
| LODO_578 | `point_mape_pct` | 4.079166 | 4.465137 | -9.46% | [-14.47%, -4.64%] | 0.0% | 22.3% |
| LODO_578 | `cell_change_mse` | 0.001845 | 0.002199 | -19.17% | [-29.38%, -10.29%] | 0.0% | 31.0% |
| LODO_578 | `point_change_mse` | 0.002619 | 0.002830 | -8.05% | [-18.78%, +0.69%] | 4.1% | 30.4% |
| VAL_183 | `cell_mape_pct` | 2.040633 | 2.071747 | -1.52% | [-3.79%, +0.54%] | 6.5% | 48.1% |
| VAL_183 | `point_mape_pct` | 2.228122 | 2.292467 | -2.89% | [-6.43%, +0.19%] | 3.1% | 48.1% |
| VAL_183 | `cell_change_mse` | 0.000825 | 0.000842 | -2.02% | [-5.11%, +1.15%] | 8.8% | 47.0% |
| VAL_183 | `point_change_mse` | 0.000904 | 0.000938 | -3.78% | [-8.83%, +1.26%] | 6.2% | 47.5% |

## 6. Mandatory Phase 6B-1 Gate Adjudication

| Gate | Requirement | Observed | Verdict |
| --- | --- | --- | --- |
| **Gate 1** | `CE0` recovers historical `C2-EndpointRepeat` 2-seed mean (`<=1%` rel diff) | LODO CellChg `0.0018451` (`0.01%`), PtChg `0.0026189` (`0.02%`), VAL CellChg `0.0008253` (`0.00%`) | **`PASS`** |
| **Gate 2** | `CE3 vs CE0` LODO CellChgMSE `>=5%`, both seeds `< CE0`, `< C2-GPU (0.001799)` | `-19.17%` (`s42:0.002158<0.001771`=`False`, `s2024:0.002240<0.001919`=`False`), `CE3=0.0021987` | **`FAIL`** |
| **Gate 3** | `h=500, S=100` Between Bias `<= CE0` & Within Spearman `>= 0.40` | Bias `0.001765` vs `CE0=0.001416` (`False`); Macro/Pooled `0.2099/0.0958` (ens `0.2386/0.0991`) | **`FAIL`** |
| **Gate 4** | `VAL_183` `CE3 - CE0`: PtMAPE `<= +0.10 pp`, CellChgMSE `<= +5%` | `PtMAPE +0.0643 pp`, `CellChgMSE +2.02%` | **`PASS`** |