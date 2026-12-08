# Phase 6A-Final — Data, Calibration Stream & Evolution Stream Closure Audit

> [!IMPORTANT]
> - **Mode**: Pure CPU ONLY (`CUDA_VISIBLE_DEVICES=""`, zero GPU training, zero CE3/CE4/baseline training runs).
> - **Sealed Test Set**: `test_accessed = False`; all raw V10 `.pkl` reads resolved strictly from the `train`/`val` `eligible_for_phase1=True` whitelist (`578 + 183 = 761` cells; `171` test cells untouched).

## 1. Provenance Hashes & Config-Bound Certification

- **Data Version Hash (`split_manifest.csv` train/val eligible SHA256)**: `d1861cdd698ec12b5121370ec44436e08498bc290746244b1300936f03410a05`
- **Preprocess Version Hash (`v10_causal_pipeline` + `causal_seq_models` + `vrcss_preflight` + `common`)**: `bbcbd857aaedcf13f8ee1e69c96071118a38b04d84d7a76f67495c2eb858b6f5`
- **Train Ordered ID SHA256 (`N=578`)**: `56de1292da05029f2c7b6a36ca66324f92fb2cd3dc06a947438e6c211eeca0f1`
- **Val Ordered ID SHA256 (`N=183`)**: `6f6ecfdbcb83bb528bcc161f303e5ed83e17eaa4a1418a8e6e82c90096b90946`
- **Certified Sequence Archive**: `phase6a_final_seq_v3_100_certified.npz` (includes `file_name`, `ordered_id_sha256`, `data_version_hash`, `preprocess_version_hash`).
- **Prediction Cache Hardening**: `save_verified_prediction_npz` & `validate_cached_prediction_npz` enforce exact `config_hash`, `ordered_id_sha256`, and `covered_folds == [0..9]` completeness; partial `--folds` runs write to `*_partial_*.npz` and never overwrite canonical caches.
- **Strict JSON & GPU Enforcement**: `write_strict_json` (`allow_nan=False`, non-finite -> `null`); `--require-gpu` / `--expected-gpu` raises `RuntimeError` immediately if CUDA is missing or device name mismatches.

## 2. Task 1 — Calibration Stream (`CE0`) Closure

- Restored `CAL_LR = 0.003`, `CAL_WD = 1.0`, `CAL_STEPS = 400` for `net.core` (Stage B `vrcss_prop_head` isolated with `CAL_PROP_LR=2e-3, CAL_PROP_WD=1e-4`).
- Fixed inner `GroupKFold` OOF standardization in `compute_oof_calibration_predictions`: `fit_transform_r_base_local` and `fit_transform_seq_v3_100_local` are now fit **strictly on each inner training fold `tr_k`** before transforming `va_k` (zero inner-fold quantile/mean/std leakage).

## 3. Task 2 — Independent 24d Causal Sequence Verification

| Split | Cells | ID Order Match | Valid Mask Mismatches (Hist / Bundle) | Max Abs Diff vs Hist (`fp64`) | Max Abs Diff vs Bundle (`fp32`) |
| --- | ---: | --- | --- | ---: | ---: |
| `train` | 578 | `True` | `0 / 0` | `0.000e+00` | `0.000e+00` |
| `val` | 183 | `True` | `0 / 0` | `0.000e+00` | `0.000e+00` |

## 4. Task 3 — VRCSS Scheme A vs Scheme B Comparison (By Chemistry Family & Overall)

- **Selected Winning Scheme**: **`scheme_b_causal_obs_open`** (`train/val` mean empty-bin rate `1.46%` vs alternate `19.69%`).
- **Legal Partial-DoD Preservation**: Old `partial_flag` is NEVER used to drop cycles; `vrcss_future_valid` preserves all legal narrow-DoD cycles (`DoD < 0.90` without `q_drop`), filtering only `true_abnormal_trunc_flag` (`q_drop` or `v_span_ratio < 0.45` on full-DoD cells).
- **`x_target` Label Consistency Patch**: `_build_supervision_masks` scales `q_future` proportions cleanly by `soh_target` (`|sum_k tgt_q - tgt_soh| < 1e-6`), while raw unrescaled bin capacities remain preserved in `q_future_fp16`.

| Split | Chemistry | Scheme | `N` | Empty Bin (%) | Active Bins | Sum-vs-Raw MAE | Legal Partial DoD (%) | Legal Future Avail (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | LCO | `scheme_a_spec_open` | 5 | 0.00% | 8.00 | 0.000000 | 0.00% | 100.00% |
| train | LFP | `scheme_a_spec_open` | 154 | 7.13% | 7.43 | 0.000000 | 0.00% | 99.99% |
| train | NCA | `scheme_a_spec_open` | 47 | 10.05% | 7.20 | 0.000000 | 0.00% | 99.26% |
| train | NMC | `scheme_a_spec_open` | 372 | 30.18% | 5.59 | 0.000000 | 36.21% | 99.98% |
| train | ALL | `scheme_a_spec_open` | 578 | 20.79% | 6.34 | 0.000000 | 27.11% | 99.96% |
| train | LCO | `scheme_b_causal_obs_open` | 5 | 0.00% | 8.00 | 0.000000 | 0.00% | 100.00% |
| train | LFP | `scheme_b_causal_obs_open` | 154 | 5.20% | 7.58 | 0.000000 | 0.00% | 99.99% |
| train | NCA | `scheme_b_causal_obs_open` | 47 | 2.92% | 7.77 | 0.000000 | 0.00% | 99.95% |
| train | NMC | `scheme_b_causal_obs_open` | 372 | 0.68% | 7.95 | 0.000000 | 0.01% | 99.98% |
| train | ALL | `scheme_b_causal_obs_open` | 578 | 2.43% | 7.81 | 0.000000 | 0.01% | 99.98% |
| val | LCO | `scheme_a_spec_open` | 4 | 4.08% | 7.67 | 0.000000 | 0.00% | 100.00% |
| val | LFP | `scheme_a_spec_open` | 54 | 3.02% | 7.76 | 0.000000 | 0.00% | 99.99% |
| val | NCA | `scheme_a_spec_open` | 36 | 8.78% | 7.30 | 0.000000 | 0.00% | 99.97% |
| val | NMC | `scheme_a_spec_open` | 89 | 31.50% | 5.48 | 0.000000 | 56.82% | 99.98% |
| val | ALL | `scheme_a_spec_open` | 183 | 18.59% | 6.51 | 0.000000 | 39.71% | 99.99% |
| val | LCO | `scheme_b_causal_obs_open` | 4 | 0.00% | 8.00 | 0.000000 | 0.00% | 100.00% |
| val | LFP | `scheme_b_causal_obs_open` | 54 | 0.11% | 7.99 | 0.000000 | 0.00% | 99.99% |
| val | NCA | `scheme_b_causal_obs_open` | 36 | 3.33% | 7.73 | 0.000000 | 0.00% | 99.97% |
| val | NMC | `scheme_b_causal_obs_open` | 89 | 0.50% | 7.96 | 0.000000 | 0.00% | 99.98% |
| val | ALL | `scheme_b_causal_obs_open` | 183 | 0.49% | 7.96 | 0.000000 | 0.00% | 99.99% |

## 5. Slim Evolution Stream (`15k–25k`) & Structural Fixes

| Arm | Total Params | Budget Check (`15k–25k`) | Key Closure Property |
| --- | ---: | --- | --- |
| `CE0` (`core`) | 11052 | Frozen Baseline | `CAL_LR=0.003, CAL_WD=1.0, steps=400` |
| `CE1` | 17709 | `True` | Unmodified Mamba2 (`d_model=24`), `EVO_WD=0.05` |
| `CE2` | 17709 | `True` | Per-step `t` `L_zm` (no cross-horizon sign cancellation) |
| `CE3` | 17709 | `True` | Zero-init head (`init_diff=0.0e+00`, `grad=4.224e-06`) |
| `CE4` | 22641 | `True` | Zero-init + L1 bound `<= 0.25` (`init_diff=0.0e+00`, `grad=4.658e-06`) |
| `CE4-Pool` | 22683 | `True` | `+0.19%` vs `CE4`; perm diff = `0.0e+00` |
| `CE4-NoPhysics` | 22611 | `True` | `-0.13%` vs `CE4` |

- **`L_zm` Cross-Horizon Test** (`h=500` `+0.1`, `h=1000` `-0.1`): `L_zm = 0.010000` (expected `0.010000`, strictly `> 0`).