# B4 Target Geometry P0 Audit

- status: **PASS**
- protocol: `B4_TARGET_GEOMETRY_V1_P0`
- prompt SHA-256: `a0d950f6e477463404a605b7312fa945c556a796a3dadf917cb8d9e7d8031012`

- PASS `prompt_present`: "D:\\develop\\patchtst\\battery_ai\\pcsa_metric_fix_push_worktree\\reports\\b4_target_geometry\\B4_Target_Geometry_LRFD_Experiment_Prompt.md"
- PASS `prompt_hash_recorded`: "a0d950f6e477463404a605b7312fa945c556a796a3dadf917cb8d9e7d8031012"
- PASS `future_residual_matrix_and_mask`: {"HUST": {"path": "D:\\develop\\patchtst\\battery_ai\\battery-tsfm-bdtf-paper\\artifacts\\no_lora\\seed42\\HUST\\features\\moirai_features.npz", "present": true, "sha256": "2dbe01e326b0133d2307e126058c443e328726539f939a286853ad8f972ddb98", "train_count": 480, "validation_count": 52, "future_first_valid_min": 100, "future_first_valid_max": 100, "anchor_residual_max_abs_error": 0.0}, "ISU_ILCC": {"path": "D:\\develop\\patchtst\\battery_ai\\battery-tsfm-bdtf-paper\\artifacts\\no_lora\\seed42\\ISU_ILCC\\features\\moirai_features.npz", "present": true, "sha256": "63fddb796eb62c0446a844c0a12b6f12851ea9c38d6c465e3e44c31d43a15f51", "train_count": 392, "validation_count": 42, "future_first_valid_min": 100, "future_first_valid_max": 100, "anchor_residual_max_abs_error": 0.0}, "RWTH": {"path": "D:\\develop\\patchtst\\battery_ai\\battery-tsfm-bdtf-paper\\artifacts\\no_lora\\seed42\\RWTH\\features\\moirai_features.npz", "present": true, "sha256": "ee08d36ffece6f9bbdbd4a9a66ab472d8d4c8166f6d92f5e2648308a3c46a856", "train_count": 477, "validation_count": 51, "future_first_valid_min": 100, "future_first_valid_max": 100, "anchor_residual_max_abs_error": 0.0}, "MATR": {"path": "D:\\develop\\patchtst\\battery_ai\\battery-tsfm-bdtf-paper\\artifacts\\no_lora\\seed42\\MATR\\features\\moirai_features.npz", "present": true, "sha256": "463182516ba96e751b9d0afb40a2cb34ad75ce421466edc3924178ff28bcd92b", "train_count": 427, "validation_count": 46, "future_first_valid_min": 100, "future_first_valid_max": 100, "anchor_residual_max_abs_error": 0.0}}
- PASS `matched_b0_development_and_test_sealed`: {"HUST": {"summary_present": true, "seed": 2024, "selection_metric": "context_100_mape_percent", "test_status": "sealed_not_evaluated", "outer_test": "sealed", "fingerprint_seed": 2024, "strict_deterministic": true}, "ISU_ILCC": {"summary_present": true, "seed": 2024, "selection_metric": "context_100_mape_percent", "test_status": "sealed_not_evaluated", "outer_test": "sealed", "fingerprint_seed": 2024, "strict_deterministic": true}, "RWTH": {"summary_present": true, "seed": 2024, "selection_metric": "context_100_mape_percent", "test_status": "sealed_not_evaluated", "outer_test": "sealed", "fingerprint_seed": 2024, "strict_deterministic": true}, "MATR": {"summary_present": true, "seed": 2024, "selection_metric": "context_100_mape_percent", "test_status": "sealed_not_evaluated", "outer_test": "sealed", "fingerprint_seed": 2024, "strict_deterministic": true}}
- PASS `b4_encoder_matches_b0`: {"max_abs_error": 0.0}
- PASS `b4_masked_mean_pooling_matches_b0`: {"max_abs_error": 0.0}
- PASS `b4_output_shape`: {"shape": [2, 5000]}
- PASS `basis_buffers_frozen`: {"basis_requires_grad": false, "mean_requires_grad": false}
- PASS `coefficient_head_exact_rank8`: {"out_features": 8}
- PASS `no_future_or_metadata_forward_inputs`: {"parameters": ["self", "moirai_features", "cycle_mask", "trajectory_baseline"]}
- PASS `basis_fit_called_with_train_only`: true
- PASS `validation_oracle_label_scope_explicit`: true
- PASS `normalized_life_true_eol_scope_explicit`: true
- PASS `no_test_split_in_p1_runner`: true
- PASS `absolute_basis_does_not_use_eol_coordinate`: true
- PASS `fixed_rank_set_present`: true
- PASS `formal_metric_locked`: true
