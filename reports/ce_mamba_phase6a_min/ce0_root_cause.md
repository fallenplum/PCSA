# Phase 6A-Min — CE0 Pure-CPU Root-Cause Reproduction & Local Data Integrity Audit

> [!IMPORTANT]
> - **Locked Baseline**: Commit `a4ee6d6` (`a4ee6d60`), zero tracked files modified.
> - **Execution Mode**: Pure CPU ONLY (`CUDA_VISIBLE_DEVICES=""`, `device="cpu"`, `OMP_NUM_THREADS=1`, single seed `42`). No GPU runs, no Evolution Stream, no external baselines.
> - **Sealed Test Set**: `test_accessed = False` verified across Phase 1 cache, raw meta cache, Phase 6 bundle, and `.pkl` coverage scanner (`578 train + 183 val = 761` cells; `171` test cells untouched).

## 1. Cache Identity & `raw_r3` Feature Integrity Audit

| Check Item | Train (`N=578`) | Val (`N=183`) | Classification |
| --- | --- | --- | --- |
| `file_name` exact row order (`p2b` vs `phase6_bundle`) | `True` | `True` | `EXACT_MATCH` |
| `dataset` exact row order (`p2b` vs `phase6_bundle`) | `True` | `True` | `EXACT_MATCH` |
| `file_name` exact set & `dataset` vs `split_manifest.csv` (`eligible_for_phase1=True`) | elig=578/614, set=`True`, order=`True`, ds=`True` | elig=183/191, set=`True`, order=`True`, ds=`True` | `EXACT_MATCH` (manifest sorted alphabetically & includes excluded rows; eligible cell mapping exact) |
| `aging_condition_id` (`raw_meta` vs `phase6_bundle`) | `True` | `True` | `EXACT_MATCH` |
| `soh_label_valid` non-zero past `eol_cycle_number` | `0` pts | `0` pts | `EXACT_MATCH` (`soh_label_valid` already truncated at EOL) |
| Core cached tensors (`soh_target`, `R/E`, `b0_*`, `V_seq_v3_100`) max abs diff | max `7.42e-06` across both splits | (pooled check) | `EXACT_MATCH` |
| `raw_r3` recomputed (`extract_multiprefix_raw_blocks` + `attach_unified_3cyc_blocks`) vs `phase6_bundle` | max `0.00e+00` (`float64` vs `float32`) | (pooled check) | `EXACT_MATCH` |

### Missing / Omitted Certified Fields Analysis (`ONLY_MISSING_CERTIFIED_FIELDS`)
- `phase5_0_seq_v3_100.npz` contains only `['V_seq_tr', 'V_seq_va', 'V_val_tr', 'V_val_va']` and omits explicit identity arrays (`['file_name', 'dataset', 'split']`), relying on positional alignment — verified bit-identical (`max_abs_diff = 0.0`) to `phase6_bundle_notest.pt`.
- `phase6_bundle_notest.pt` `raw_r3_tr/va[S]` omits `['S', 'anchor_age_frac', 'anchor_valid', 'curve_eff', 'ir', 'ir_available']` relative to Phase 4-0/4-3 full raw dicts because CE0 (`R3`) uses `78d` (`common_anchor`, `static`, `soh_dyn`, `init_3cyc`, `latest_3cyc`) plus `a_S` — zero feature corruption or misalignment.
- `phase6_bundle_notest.pt` split dicts omit `['qwen3_emb', 'ref_ok_table', 'v_ref_table']` from Phase 1 cache (`test_accessed = False` strictly preserved).

## 2. `Stanford_2` LODO Fold (`seed=42`) Item-by-Item Equivalence Audit

| Component | Comparison (`Phase 5 C2-EndpointRepeat` vs `Phase 6 CE0`) | Max Abs Diff / Mismatch | Verdict |
| --- | --- | --- | --- |
| Standardized `X_r3_tr` (`[477, 4, 78]`) | Phase 5 `assemble_78d_arm` (`fp64`) vs Phase 6 `prepare_fold_calibration_tensors` (`fp32`) | `4.691e-07` | `NUMERICAL_PRECISION_DIFF_ONLY` |
| Standardized `X_r3_ev` (`[101, 4, 78]`) | Same | `2.976e-08` | `NUMERICAL_PRECISION_DIFF_ONLY` |
| Standardized `X_seq_tr` / `m_seq_tr` | Phase 5 `fit_transform_seq_v3_100` vs Phase 6 local | `2.116e-07` / `0` | `NUMERICAL_PRECISION_DIFF_ONLY` |
| Physical anchor `a_tr` / `a_ev` | `raw_p5[S]['a_S']` vs `bundle['raw_r3_tr'][S]['a_S']` | `0.000e+00` / `0.000e+00` | `NUMERICAL_PRECISION_DIFF_ONLY` |
| Gram targets `total_pts` | Phase 5 `lv_all[i, :eol_i]` vs Phase 6 `soh_valid[:, S:]` | `1629299` vs `1629299` | `EXACT_MATCH` |
| Gram matrices `G` / linear `r` | Phase 5 FP64→FP32 vs Phase 6 direct FP32 | `2.116e-04` / `3.403e-05` | `NUMERICAL_PRECISION_DIFF_ONLY` |
| Init `state_dict` weights | `C2SeqPoolNet` (`seed=42`) vs `CalibrationStream().core` (`seed=42`) | `0.0e+00` | `EXACT_MATCH` |
| Predicted knots (`opt=0.003, WD=1.0`) | P5 `fit_predict_c2_endpoint_repeat_bmm` vs P6 `scalarOnly` | `2.708e-04` | `NUMERICAL_PRECISION_DIFF_ONLY` |
| Stage B (`vrcss_prop_head`) isolation | P6 `scalarOnly` vs P6 `full` (`opt=0.003, WD=1.0`) | `0.000e+00` | `EXACT_MATCH` (`0.0`, detached head has zero effect on scalar head) |

### `Stanford_2` (`seed=42`, `ALL_S`, `N=101`) Quantitative Metric Parity

| Variant | PtMAPE (%) | CellMAPE (%) | PtChgMSE | CellChgMSE |
| --- | ---: | ---: | ---: | ---: |
| `P5_C2_EndpointRepeat_P5Eval` | 3.38406 | 3.30183 | 0.0014661 | 0.0014012 |
| `P5_C2_EndpointRepeat_P6Eval` | 3.38406 | 3.30183 | 0.0014661 | 0.0014012 |
| `P6_CE0_scalarOnly_optP5` | 3.38471 | 3.30272 | 0.0014665 | 0.0014018 |
| `P6_CE0_full_optP5` | 3.38471 | 3.30272 | 0.0014665 | 0.0014018 |
| `P6_CE0_full_optP6_CPU` | 4.02618 | 3.79251 | 0.0021408 | 0.0019085 |
| `P6_CE0_a4ee6d6_GPU_saved` | 4.02680 | 3.79298 | 0.0021416 | 0.0019092 |

## 3. Full 10-Fold LODO (`578`) & `VAL_183` Controlled Optimizer Reproduction (`seed=42`, Pure CPU)

Holding data (`phase6_bundle_notest.pt`), architecture (`CalibrationStream`), initialization (`seed=42`), and step budget (`400`) strictly identical:

| Arm / Optimizer | Split | PtMAPE (%) | CellMAPE (%) | DS-Macro MAPE | PtChgMSE | CellChgMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| *Ref: Phase 5-0 `C2-EndpointRepeat` (`seed=42`, lr=0.003, WD=1.0)* | LODO_578 | 3.99616 | 3.41460 | - | 0.0025251 | 0.0017709 |
| *Ref: Phase 5-0 `C2-EndpointRepeat` (`2-seed mean`)* | LODO_578 | 4.07831 | 3.50516 | - | 0.0026185 | 0.0018448 |
| `CE0_opt_P5_CPU (lr=0.003, WD=1.0)` | LODO_578 | 3.99738 | 3.41635 | 3.18797 | 0.0025261 | 0.0017724 |
| `CE0_opt_P6_CPU (lr=0.002, WD=0.0001)` | LODO_578 | 4.06517 | 3.48811 | 3.18377 | 0.0026473 | 0.0018766 |
| `CE0_a4ee6d6_GPU_saved (lr=0.002, WD=0.0001)` | LODO_578 | 4.06463 | 3.48745 | 3.18364 | 0.0026472 | 0.0018764 |
| *Ref: Phase 5-0 `C2-EndpointRepeat` (`seed=42`, lr=0.003, WD=1.0)* | VAL_183 | 2.22631 | 2.04055 | - | 0.0008853 | 0.0008228 |
| *Ref: Phase 5-0 `C2-EndpointRepeat` (`2-seed mean`)* | VAL_183 | 2.22827 | 2.04093 | - | 0.0009034 | 0.0008253 |
| `CE0_opt_P5_CPU (lr=0.003, WD=1.0)` | VAL_183 | 2.22685 | 2.04067 | 1.88385 | 0.0008856 | 0.0008229 |
| `CE0_opt_P6_CPU (lr=0.002, WD=0.0001)` | VAL_183 | 2.21212 | 2.04188 | 1.90095 | 0.0008714 | 0.0008191 |
| `CE0_a4ee6d6_GPU_saved (lr=0.002, WD=0.0001)` | VAL_183 | 2.21332 | 2.04210 | 1.90130 | 0.0008722 | 0.0008192 |

### Root-Cause Conclusion
1. **Zero Data / Code Bug**: Cache ordering, `file_name`, `aging_condition_id`, `raw_r3` (`max_abs_diff=0.00e+00`), `X_seq`, `a_S`, Gram `total_pts`, and `C2SeqPoolNet` initialization (`max_abs_diff = 0.0e+00`) are 100% consistent between Phase 5 and Phase 6 (only expected FP64 vs FP32 rounding in fold standardization `4.69e-07` and Gram accumulation `2.12e-04`).
2. **Exact Optimizer Root Cause Confirmed**: Phase 6 replaced Phase 5-0's AdamW `(lr=0.003, weight_decay=1.0)` with `(CAL_LR=0.002, CAL_WD=0.0001)` (a **10,000x reduction in decoupled weight decay**). Restoring `(lr=0.003, WD=1.0)` on identical `CE0` tensors moves `seed=42` LODO `ALL_S` `CellChgMSE` from `0.0018766` (`PtChgMSE=0.0026473`) directly back to **`0.0017724`** (`PtChgMSE=0.0025261`), matching Phase 5-0 `C2-EndpointRepeat` (`seed=42`: `0.0017709` / `0.0025251`) to ~`1.5e-6`.
3. **Why Strong Weight Decay Matters Out-of-Domain vs In-Domain**: Under-regularized `WD=1e-4` overfits source-domain nuances slightly improving in-domain `VAL_183` `CellChgMSE` (`seed=42`: `0.0008191` vs `0.0008229`; 2-seed Phase 6 report `0.0008061` vs `0.0008253`) at the direct cost of `+0.0001042` worse LODO `CellChgMSE` on `seed=42` (and `0.0020154` vs `0.0018448` on 2-seed mean).

## 4. `partial_flag` Two-Condition Split & Legal VRCSS Coverage Audit (`578 train + 183 val`)

Splitting original `vrcss_preflight.py` `partial_flag` (`(ref_q > 0.05 and s_q < 0.85 * ref_q) or v_span_ratio < 0.45`) and cross-tabulating against cell `DoD` (`< 0.90` = legal partial-DoD cycling):

| Split | Dataset | `N` | DoD Mean (Min..Max) | `OrigPartial%` | `q_drop_only%` | `v_span_only%` | `both%` | `LegalPartialDoD%` | `TrueAbnTrunc%` | Future Cov Raw -> Legal (`ExclOrig`) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| train | CALCE | 5 | 1.000 (1.000..1.000) | 0.42% | 0.42% | 0.00% | 0.00% | 0.00% | 0.42% | 100.00% -> 100.00% (100.00%) |
| train | HUST | 44 | 1.000 (1.000..1.000) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% -> 100.00% (100.00%) |
| train | ISU_ILCC | 142 | 0.689 (0.184..1.000) | 64.46% | 4.97% | 57.52% | 1.97% | 57.52% | 6.94% | 99.97% -> 99.97% (31.95%) |
| train | MATR | 103 | 1.000 (1.000..1.000) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 99.99% -> 99.99% (99.99%) |
| train | MICH | 30 | 1.000 (1.000..1.000) | 2.89% | 2.89% | 0.00% | 0.00% | 0.00% | 2.89% | 100.00% -> 100.00% (100.00%) |
| train | RWTH | 48 | 0.600 (0.600..0.600) | 0.95% | 0.15% | 0.80% | 0.00% | 0.80% | 0.15% | 99.99% -> 99.99% (99.99%) |
| train | SNL | 34 | 0.977 (0.600..1.000) | 3.89% | 0.01% | 3.58% | 0.30% | 0.00% | 3.89% | 99.96% -> 99.63% (99.63%) |
| train | Stanford_2 | 101 | 1.000 (1.000..1.000) | 1.26% | 1.24% | 0.00% | 0.01% | 0.00% | 1.26% | 100.00% -> 100.00% (100.00%) |
| train | Tongji | 69 | 1.000 (1.000..1.000) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 99.99% -> 99.99% (99.99%) |
| train | UL_PUR | 2 | 1.000 (1.000..1.000) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% -> 100.00% (100.00%) |
| train | ALL | 578 | 0.889 (0.184..1.000) | 30.78% | 2.54% | 27.30% | 0.94% | 27.11% | 3.67% | 99.99% -> 99.96% (78.14%) |
| val | CALCE | 4 | 1.000 (1.000..1.000) | 0.05% | 0.05% | 0.00% | 0.00% | 0.00% | 0.05% | 100.00% -> 100.00% (100.00%) |
| val | HUST | 18 | 1.000 (1.000..1.000) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% -> 100.00% (100.00%) |
| val | ISU_ILCC | 44 | 0.628 (0.232..1.000) | 78.81% | 2.89% | 74.03% | 1.89% | 74.03% | 4.78% | 99.98% -> 99.98% (21.96%) |
| val | MATR | 36 | 1.000 (1.000..1.000) | 0.01% | 0.00% | 0.00% | 0.00% | 0.00% | 0.01% | 99.99% -> 99.98% (99.98%) |
| val | SNL | 10 | 1.000 (1.000..1.000) | 3.16% | 0.17% | 2.91% | 0.08% | 0.00% | 3.16% | 99.92% -> 99.92% (99.92%) |
| val | Stanford_2 | 41 | 1.000 (1.000..1.000) | 0.14% | 0.11% | 0.00% | 0.03% | 0.00% | 0.14% | 99.99% -> 99.99% (99.99%) |
| val | Tongji | 30 | 1.000 (1.000..1.000) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% -> 100.00% (100.00%) |
| val | ALL | 183 | 0.910 (0.232..1.000) | 42.36% | 1.57% | 39.77% | 1.02% | 39.71% | 2.65% | 99.99% -> 99.99% (74.11%) |