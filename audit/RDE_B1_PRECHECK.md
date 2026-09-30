# RDE B1 P0 structural precheck

- status: **PASS**
- protocol: `B1_RDE_MOIRAI_ANCHOR_V1_P0`
- trainable parameters: `592768`
- outer test: not evaluated by this audit or by the development runner when `--skip-test` is set

## Checks

| Check | Status | Evidence |
|---|---|---|
| `inputs_only_frozen_tokens_mask_anchor` | PASS | `["self","moirai_features","cycle_mask","trajectory_baseline"]` |
| `no_forbidden_model_imports` | PASS | `[]` |
| `prefix_normalization_visible_only` | PASS | `"float32 masked sums over cycle_mask"` |
| `future_tokens_do_not_change_prefix_output` | PASS | `{"output_hash":"90c9de0d7c3c547fdaab6642018732b9445c78f3d2c261378e06d8cabbaa2ee7","perturbed_future_hash":"90c9de0d7c3c547fdaab6642018732b9445c78f3d2c261378e06d8cabbaa2ee7"}` |
| `delta_scale_uses_exact_t_minus_s` | PASS | `{"valid_counts":[19,15,0]}` |
| `invalid_scales_excluded_from_softmax` | PASS | `{"context1_alpha":[0.0,0.0,0.0],"context20_s20_alpha":0.0}` |
| `context_one_zero_dynamics_no_nan` | PASS | `{"context1_dynamics_norm":0.0}` |
| `masked_tokens_inert` | PASS | `{"output_hash":"90c9de0d7c3c547fdaab6642018732b9445c78f3d2c261378e06d8cabbaa2ee7","masked_zero_hash":"90c9de0d7c3c547fdaab6642018732b9445c78f3d2c261378e06d8cabbaa2ee7"}` |
| `output_shape_5000` | PASS | `[2,5000]` |
| `anchor_is_last_visible_soh` | PASS | `{"min_delta":0.12499994039535522,"max_delta":0.12500011920928955}` |
| `parameter_budget` | PASS | `592768` |
| `strict_deterministic_repeat` | PASS | `{"state_hash_a":"11bf35c86050204d2e7f3e43a9c909e7c05e70f26947a4e7cc844ec479ec1ecc","state_hash_b":"11bf35c86050204d2e7f3e43a9c909e7c05e70f26947a4e7cc844ec479ec1ecc","output_hash":"90c9de0d7c3c547fdaab6642018732b9445c78f3d2c261378e06d8cabbaa2ee7"}` |
| `float32_amp_masked_loss_denominator` | PASS | `"masked_mse casts mask and denominator to float32"` |
| `development_test_split_sealed` | PASS | `"--skip-test controls test evaluation"` |
| `diagnostics_export_keys` | PASS | `["dynamics_norm","dynamics_to_state_norm_ratio","gate_std","mean_alpha_s1","mean_alpha_s20","mean_alpha_s5","mean_gate","state_norm","valid_scale_count_s1","valid_scale_count_s20","valid_scale_count_s5","visible_count"]` |
