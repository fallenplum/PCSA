# Phase 5-0 Stage 2 Report — Controlled Temporal Sequence Modeling

> [!IMPORTANT]
> - **Device & Implementation Scope**: Phase A CPU controls ran on single-thread CPU (`638.6s`); Phase B GPU arms ran on **`NVIDIA GeForce RTX 4060 Laptop GPU`** (PyTorch `2.4.1+cu121`, strict FP32 with TF32 disabled, `655.1s`). `DenseMamba2` is an `O(L^2)` dense causal PyTorch SSD implementation (unmodified internal `Δ/A/B/C`), **NOT** an official fused CUDA kernel.
> - **Sealed Test Set**: V10 fixed split `578 train / 183 val / 171 test (test_accessed = False)`, 4-prefix protocol `S in {10, 25, 50, 100}`, `36`-knot decoder.
> - **Mandatory Scientific Disclaimers**: All `ica_pk_h/pk_v/entropy` features use a relative-SOC (0..1) proxy, NOT strict physical `Ah`-based ICA. `EXCL_STANFORD2_RWTH` and `EXCL_HUST_ISU_ILCC` are sensitivity checks only.

## 1. Phase A — CPU Capacity & Endpoint-Repeat Controls (Pre-GPU Gate)

**CPU Pre-GPU Gate Verdict**: **`PASS`**

| CPU Arm (`Params`) | `ALL_578` PtMAPE / CellMAPE / PtChgMSE / CellChgMSE | `MACRO_10_DS` PtMAPE / CellChgMSE | `EXCL_STANFORD2_RWTH` CellChgMSE | `EXCL_HUST_ISU_ILCC` CellChgMSE | `VAL_183` PtMAPE / CellChgMSE |
|---|---:|---:|---:|---:|---:|
| `C2` (`11052`) | 3.991% / 3.444% / 0.002525 / 0.001802 | 3.344% / 0.001522 | 0.001882 | 0.001270 | 2.327% / 0.000873 |
| `C2-EndpointRepeat` (`11052`) | 4.078% / 3.505% / 0.002619 / 0.001845 | 3.443% / 0.001604 | 0.001941 | 0.001271 | 2.228% / 0.000825 |
| `C1-Wide` (`11076`) | 4.920% / 3.900% / 0.003986 / 0.002465 | 3.848% / 0.002074 | 0.002732 | 0.001415 | 2.350% / 0.000852 |

- **`C2 vs C2-EndpointRepeat`** (`LODO ALL_578`): Cell ChgMSE `+2.30%` (`[+0.58%, +4.31%]`, p+=99.7%); PtMAPE `+2.13%` (`[+1.08%, +3.27%]`, p+=100.0%); `EXCL_STANFORD2_RWTH` `+3.01%` (`[+2.07%, +3.99%]`, p+=100.0%); `EXCL_HUST_ISU_ILCC` `+0.13%` (`[-3.78%, +4.29%]`, p+=48.5%).
- **`C2 vs C1-Wide`** (`LODO ALL_578`): Cell ChgMSE `+26.87%` (`[+22.10%, +31.38%]`, p+=100.0%); PtMAPE `+18.87%` (`[+15.47%, +22.16%]`, p+=100.0%); `EXCL_STANFORD2_RWTH` `+31.11%` (`[+25.98%, +35.86%]`, p+=100.0%); `EXCL_HUST_ISU_ILCC` `+10.27%` (`[+1.60%, +18.48%]`, p+=99.0%).

---

## 2. Mandatory Section 3 Preflight Audit (All 6 Checks PASSED)

1. **Future Data Tamper Invariance (`t > S` corrupted)**: `C2-GPU` max diff = `0.0`, `C3` max diff = `0.0`.
2. **Initial (`v_3`) & Latest (`v_S`) Extractor Parity**: Exact bit-for-bit match vs Phase 4-3 operators = `True`.
3. **Valid Token Rate & Missing Mask Isolation**: Train `(cell, t)` valid rate = `100.00%`; masked garbage perturbation max diff = `0.0`.
4. **`C4` Permutation Reproducibility & Endpoint Locking**: Verified `True` (zero cycle-index leakage).
5. **`C2` CPU vs GPU Parity (`VAL_183`, 400 steps, seed 42, TF32 off)**: `C2-CPU` `2.2885% / 0.000850` (`10.938s`) vs `C2-GPU` `2.2881% / 0.000850` (`2.213s`), max knot diff = `0.001212`.
6. **Params, MACs, Representation Scale & Measured GPU Memory**: `C2` params=`11052` (MACs/sample=`478612`, peak VRAM=`106.14 MB`) vs `C3/C4` params=`11024` (MACs/sample=`1269472`, peak VRAM=`618.69 MB`, actual 400-step GPU run=`12.438s` = `31.1 ms/step`).

---

## 3. Section 4 Pre-Registered Gate & GPU Formal Comparison (`C2-GPU` vs `C3` vs `C4`)

**Pre-Registered `C3 vs C2-GPU` 5-Point Gate Verdict**: **`FAIL`**

| Pre-Registered Gate Criterion | Threshold | Observed Value | Status |
|---|---|---|---|
| 1. LODO PtMAPE improvement (`C3` vs `C2-GPU`) | `>= +0.10 pp` | `-1.1593 pp` (`3.989% -> 5.148%`) | `FAIL` |
| 2. LODO Cell ChgMSE improvement (`C3` vs `C2-GPU`) | `>= +5.0%` | `-50.53%` (`0.001799 -> 0.002709`) | `FAIL` |
| 3. Dual-seed direction consistency (`42` & `2024`) | Both improve on PtMAPE & CellChgMSE | `seed42=False`, `seed2024=False` | `FAIL` |
| 4. `MACRO_10_DS` Cell ChgMSE non-deterioration | `C3 <= C2-GPU` | `0.002070` vs `0.001521` | `FAIL` |
| 5. `VAL_183` main metrics non-degradation | `ΔPtMAPE <= +0.10pp` & `ΔChgMSE <= +5%` | `-0.0490 pp`, `-9.28%` | `PASS` |

- **Direct Paired `C3 vs C2-GPU` (`LODO ALL_578`, `ALL_S`)**: Cell ChgMSE `-50.53%` (`[-61.64%, -39.61%]`, p+=0.0%); PtMAPE `-29.07%` (`[-39.52%, -20.80%]`, p+=0.0%).
- **Direct Paired `C3 vs C4` (Temporal Order Contribution)**: Cell ChgMSE `-1.17%` (`[-2.24%, +0.09%]`, p+=3.3%); PtMAPE `+0.07%` (`[-0.95%, +1.28%]`, p+=51.9%).
- **Direct Paired `C4 vs C2-GPU` (Architecture w/o Order vs Pooling)**: Cell ChgMSE `-48.79%` (`[-60.22%, -38.01%]`, p+=0.0%).

| GPU Arm (`Params`) | `ALL_578` PtMAPE / CellMAPE / PtChgMSE / CellChgMSE | `MACRO_10` PtMAPE / CellChgMSE | `EXCL_STANFORD2_RWTH` PtMAPE / CellChgMSE | `EXCL_HUST_ISU_ILCC` PtMAPE / CellChgMSE | `VAL_183` PtMAPE / CellChgMSE |
|---|---|---:|---:|---:|---:|
| `C2-GPU` (`11052`) | 3.989% / 3.441% / 0.002522 / 0.001799 | 3.342% / 0.001521 | 4.097% / 0.001882 | 3.055% / 0.001265 | 2.327% / 0.000873 |
| `C3` (`11024`) | 5.148% / 4.266% / 0.003967 / 0.002709 | 3.960% / 0.002070 | 5.170% / 0.002536 | 4.202% / 0.002035 | 2.278% / 0.000792 |
| `C4` (`11024`) | 5.152% / 4.235% / 0.003971 / 0.002677 | 3.977% / 0.002070 | 5.216% / 0.002554 | 4.221% / 0.001994 | 2.298% / 0.000808 |

### Sensitivity Bootstraps & Per-Prefix `C3 vs C2-GPU` / `C3 vs C4` (`LODO`)

| Scope / `S` | `C2-GPU` CellChgMSE | `C3` CellChgMSE | `C4` CellChgMSE | `C3 vs C2-GPU` CellChgMSE | `C3 vs C4` CellChgMSE | `C3 vs C4` PtMAPE |
|---|---:|---:|---:|---:|---:|---:|
| ALL_578 (S=ALL) | 0.001799 | 0.002709 | 0.002677 | `-50.53%` (`[-61.64%, -39.61%]`, p+=0.0%) | `-1.17%` (`[-2.24%, +0.09%]`, p+=3.3%) | `+0.07%` (`[-0.95%, +1.28%]`, p+=51.9%) |
| ALL_578 (S=10) | 0.001886 | 0.002884 | 0.002837 | `-52.92%` (`[-64.68%, -41.87%]`, p+=0.0%) | `-1.67%` (`[-2.75%, -0.40%]`, p+=0.5%) | `-0.18%` (`[-1.31%, +1.12%]`, p+=37.1%) |
| ALL_578 (S=25) | 0.001841 | 0.002849 | 0.002818 | `-54.72%` (`[-65.89%, -44.09%]`, p+=0.0%) | `-1.10%` (`[-2.15%, +0.15%]`, p+=4.0%) | `+0.03%` (`[-0.99%, +1.26%]`, p+=48.5%) |
| ALL_578 (S=50) | 0.001747 | 0.002665 | 0.002641 | `-52.58%` (`[-65.03%, -40.79%]`, p+=0.0%) | `-0.90%` (`[-1.98%, +0.43%]`, p+=8.5%) | `+0.20%` (`[-0.84%, +1.42%]`, p+=60.8%) |
| ALL_578 (S=100) | 0.001721 | 0.002435 | 0.002412 | `-41.52%` (`[-55.02%, -28.89%]`, p+=0.0%) | `-0.97%` (`[-2.14%, +0.42%]`, p+=8.2%) | `+0.26%` (`[-0.79%, +1.46%]`, p+=64.5%) |
| EXCL_STANFORD2_RWTH | 0.001882 | 0.002536 | 0.002554 | `-34.79%` (`[-46.74%, -24.18%]`, p+=0.0%) | `+0.69%` (`[-0.56%, +2.07%]`, p+=82.9%) | `+0.88%` (`[-0.31%, +2.18%]`, p+=90.1%) |
| EXCL_HUST_ISU_ILCC | 0.001265 | 0.002035 | 0.001994 | `-60.84%` (`[-77.25%, -44.36%]`, p+=0.0%) | `-2.06%` (`[-4.01%, +0.36%]`, p+=4.3%) | `+0.46%` (`[-1.95%, +2.93%]`, p+=60.2%) |

### Per-Dataset GPU Comparison (`ALL_S`, `LODO_578`)

| Dataset (`N`) | `C2-GPU` | `C3` (Mamba2) | `C4` (Shuffled) | `C3 vs C2-GPU` (95% CI) | `C3 vs C4` (95% CI) |
|---|---:|---:|---:|---:|---:|
| CALCE (`5`) | 0.002491 | 0.001127 | 0.001155 | `+54.77%` (`[-1.47%, +60.78%]`, p+=75.2%) | `+2.43%` (`[-0.89%, +3.31%]`, p+=75.2%) |
| HUST (`44`) | 0.002629 | 0.004999 | 0.005115 | `-90.18%` (`[-116.60%, -67.19%]`, p+=0.0%) | `+2.26%` (`[+1.61%, +2.98%]`, p+=100.0%) |
| ISU_ILCC (`142`) | 0.003017 | 0.003858 | 0.003808 | `-27.89%` (`[-41.87%, -15.35%]`, p+=0.0%) | `-1.31%` (`[-2.19%, -0.41%]`, p+=0.2%) |
| MATR (`103`) | 0.001356 | 0.001591 | 0.001643 | `-17.37%` (`[-38.64%, +4.71%]`, p+=7.1%) | `+3.15%` (`[-2.14%, +6.72%]`, p+=87.6%) |
| MICH (`30`) | 0.000888 | 0.000928 | 0.000934 | `-4.48%` (`[-6.49%, -2.31%]`, p+=0.0%) | `+0.70%` (`[+0.61%, +0.79%]`, p+=100.0%) |
| RWTH (`48`) | 0.000960 | 0.001634 | 0.001553 | `-70.28%` (`N_clust=1, NaN CI`) | `-5.22%` (`N_clust=1, NaN CI`) |
| SNL (`34`) | 0.001030 | 0.001344 | 0.001494 | `-30.42%` (`[-212.52%, +44.44%]`, p+=35.5%) | `+10.05%` (`[-2.75%, +15.65%]`, p+=81.2%) |
| Stanford_2 (`101`) | 0.001849 | 0.003952 | 0.003736 | `-113.71%` (`[-126.96%, -99.22%]`, p+=0.0%) | `-5.77%` (`[-6.23%, -5.26%]`, p+=0.0%) |
| Tongji (`69`) | 0.000708 | 0.001114 | 0.001097 | `-57.34%` (`[-87.20%, -26.51%]`, p+=0.0%) | `-1.56%` (`[-2.13%, -1.18%]`, p+=0.0%) |
| UL_PUR (`2`) | 0.000280 | 0.000158 | 0.000160 | `+43.49%` (`N_clust=1, NaN CI`) | `+1.26%` (`N_clust=1, NaN CI`) |

### Dual-Seed Consistency & Measured GPU Compute Cost

| Arm | Device | Params | MACs/4-Prefix | 20-Run LODO Train (s) | Per-Run (s) | Infer (ms) | Peak VRAM (MB) | `seed42` / `seed2024` `ALL_578` CellChgMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C2-GPU` | `cuda` | 11052 | 478612 | 56.97 | 2.849 | 0.122 | 105.5 | 0.001717 / 0.001882 |
| `C3` | `cuda` | 11024 | 1269472 | 242.64 | 12.132 | 0.1655 | 618.51 | 0.002439 / 0.002978 |
| `C4` | `cuda` | 11024 | 1269472 | 237.42 | 11.871 | 0.2355 | 618.51 | 0.002387 / 0.002968 |

### Fixed-Horizon Decomposition (`S=10` & `S=100`, `ALL_VALID_DS`)

| `S` | Horizon (`N`) | Arm | Total ChgMSE | Between Bias MSE (`%`) | Within Demeaned MSE | Within Spearman $\rho$ Macro |
|---:|---|---|---:|---:|---:|---:|
| `10` | `h=100` (`578`) | `C2-GPU` | 0.000753 | 0.000505 (67.0%) | 0.000248 | 0.2638 |
| `10` | `h=100` (`578`) | `C3` | 0.000657 | 0.000416 (63.3%) | 0.000241 | 0.1725 |
| `10` | `h=100` (`578`) | `C4` | 0.000647 | 0.000405 (62.7%) | 0.000241 | 0.1645 |
| `10` | `h=500` (`397`) | `C2-GPU` | 0.003220 | 0.001079 (33.5%) | 0.002141 | 0.1675 |
| `10` | `h=500` (`397`) | `C3` | 0.005489 | 0.003683 (67.1%) | 0.001806 | 0.3085 |
| `10` | `h=500` (`397`) | `C4` | 0.005314 | 0.003495 (65.8%) | 0.001819 | 0.3144 |
| `10` | `h=1000` (`117`) | `C2-GPU` | 0.004431 | 0.001890 (42.6%) | 0.002541 | 0.2086 |
| `10` | `h=1000` (`117`) | `C3` | 0.004567 | 0.001811 (39.7%) | 0.002756 | 0.2042 |
| `10` | `h=1000` (`117`) | `C4` | 0.004881 | 0.002023 (41.5%) | 0.002858 | 0.1545 |
| `10` | `ALL_FUTURE` (`578`) | `C2-GPU` | 0.000738 | 0.000249 (33.7%) | 0.000489 | 0.3735 |
| `10` | `ALL_FUTURE` (`578`) | `C3` | 0.001321 | 0.000920 (69.7%) | 0.000401 | 0.3318 |
| `10` | `ALL_FUTURE` (`578`) | `C4` | 0.001287 | 0.000863 (67.1%) | 0.000424 | 0.3302 |
| `100` | `h=100` (`566`) | `C2-GPU` | 0.000454 | 0.000202 (44.4%) | 0.000252 | 0.2077 |
| `100` | `h=100` (`566`) | `C3` | 0.000396 | 0.000132 (33.2%) | 0.000265 | 0.1563 |
| `100` | `h=100` (`566`) | `C4` | 0.000392 | 0.000129 (32.9%) | 0.000263 | 0.1294 |
| `100` | `h=500` (`337`) | `C2-GPU` | 0.003145 | 0.001314 (41.8%) | 0.001830 | 0.1510 |
| `100` | `h=500` (`337`) | `C3` | 0.004803 | 0.003056 (63.6%) | 0.001747 | 0.4073 |
| `100` | `h=500` (`337`) | `C4` | 0.004728 | 0.002975 (62.9%) | 0.001753 | 0.3887 |
| `100` | `h=1000` (`101`) | `C2-GPU` | 0.007640 | 0.005446 (71.3%) | 0.002193 | 0.3664 |
| `100` | `h=1000` (`101`) | `C3` | 0.006727 | 0.004304 (64.0%) | 0.002423 | 0.4067 |
| `100` | `h=1000` (`101`) | `C4` | 0.006888 | 0.004466 (64.8%) | 0.002423 | 0.4035 |
| `100` | `ALL_FUTURE` (`578`) | `C2-GPU` | 0.000657 | 0.000079 (12.0%) | 0.000578 | 0.5353 |
| `100` | `ALL_FUTURE` (`578`) | `C3` | 0.001027 | 0.000506 (49.3%) | 0.000521 | 0.4955 |
| `100` | `ALL_FUTURE` (`578`) | `C4` | 0.001014 | 0.000480 (47.4%) | 0.000534 | 0.4936 |

