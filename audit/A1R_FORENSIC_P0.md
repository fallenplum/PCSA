# A1R Forensic P0

- status: **PASS**
- outer test: **sealed / not evaluated**

| check | status | evidence |
|---|---|---|
| time_axis_synthetic | PASS | `{"tau1": {"abs_error": 4.6730041614040374e-08, "expected": 1.001, "value": 1.0010000467300415}, "tau100": {"abs_error": 2.293227570060452e-07, "expected": 1.1, "value": 1.099999770677243}, "tau50": {"abs_error": 8.990215172310911e-08, "expected": 1.05, "value": 1.0499999100978483}}` |
| physical_cycle_units | PASS | `{}` |
| future_axis_4900 | PASS | `{"future_shape": "[B,4900]"}` |
| dynamic_state_exactly_q_chi | PASS | `{}` |
| z_static_context | PASS | `{}` |
| m2_observed_assimilation | PASS | `{}` |
| no_hard_output_anchor | PASS | `{}` |
| rate_scales_source_train_only | PASS | `{}` |
| battery_equal_loss | PASS | `{}` |
| ee_masked_sentinel | PASS | `{}` |
| leakage_no_eol_or_test | PASS | `{}` |
| fixed_max_step | PASS | `{}` |
| output_shapes | PASS | `{"M0": [2, 4900], "M1": [2, 4900], "M2": [2, 4900]}` |
| m2_initial_observed_exact | PASS | `{"max_abs_error": 0.0}` |
| small_parameter_budget | PASS | `{"M0": 69626, "M1": 55037, "M2": 55037}` |
