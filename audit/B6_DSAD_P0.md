# B6 DSAD P0 Audit

Status: **PASS**

| Check | Result | Evidence |
|---|---|---|
| b0_source_present | PASS | `"D:\\develop\\patchtst\\battery_ai\\pcsa_metric_fix_push_worktree\\src\\models\\pcsa_minimality_r4\\model.py"` |
| b5_source_present | PASS | `"D:\\develop\\patchtst\\battery_ai\\pcsa_metric_fix_push_worktree\\src\\models\\b5_pafsd\\model.py"` |
| b5_prior_p2_present | PASS | `"D:\\develop\\patchtst\\battery_ai\\pcsa_metric_fix_push_worktree\\results\\B5_FINAL_SUMMARY.json"` |
| same_K_100_locked | PASS | `"prompt lock"` |
| residual_mix_helpers_exist | PASS | `"oracle_mixture"` |
| gate_features_prefix_only_api | PASS | `"(b0_prefix: 'np.ndarray', b5_coefficients: 'np.ndarray', b0_prediction: 'np.ndarray', b5_prediction: 'np.ndarray') -> 'np.ndarray'"` |
| gate_input_144 | PASS | `{"parameters": 4961, "input_dim": 144}` |
| formal_metric_locked | PASS | `"3.430013%"` |
| outer_test_not_materialized | PASS | `[]` |
| strict_deterministic_entrypoint | PASS | `"P1 entrypoint"` |
| dataset_id_not_gate_feature | PASS | `"gate_features.py"` |

Outer test: **sealed_not_evaluated**.
