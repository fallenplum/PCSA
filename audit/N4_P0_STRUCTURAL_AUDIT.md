# N4 P0 Structural Audit

Status: **PASS**

- Input contract: RAW curves + coordinate + observed SOH; CE/EE zeroed.
- History contract: locked four-layer H0 Transformer output H.
- Candidate contract: only `[B,128]` readout changes; all adapters are zero-initialized.
- Outer test accessed: **False**.

- cycles_1_to_100_shape: PASS
- physical_shape: PASS
- physical_ce_ee_zero: PASS
- baseline_core_hash_identical: PASS
- N4-R0_MEAN_initial_readout_equivalence: PASS
- N4-R0_MEAN_initial_prediction_equivalence: PASS
- N4-R0_MEAN_adapter_zero: PASS
- N4-R1_GLOBAL_CTRL_initial_readout_equivalence: PASS
- N4-R1_GLOBAL_CTRL_initial_prediction_equivalence: PASS
- N4-R1_GLOBAL_CTRL_adapter_zero: PASS
- N4-R2_RECENT_SUMMARY_initial_readout_equivalence: PASS
- N4-R2_RECENT_SUMMARY_initial_prediction_equivalence: PASS
- N4-R2_RECENT_SUMMARY_adapter_zero: PASS
- N4-R3_RECENT_GLOBAL_CONTRAST_initial_readout_equivalence: PASS
- N4-R3_RECENT_GLOBAL_CONTRAST_initial_prediction_equivalence: PASS
- N4-R3_RECENT_GLOBAL_CONTRAST_adapter_zero: PASS
- history_shape: PASS
- readout_shape: PASS
- trajectory_anchor_shape: PASS
- deterministic_fp32: PASS
- finite_fp32: PASS
- finite_amp: PASS
