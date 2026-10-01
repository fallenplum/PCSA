# A1 Minimal State Dynamics P0

- status: **PASS**
- outer test: **sealed / not evaluated**

| check | status | evidence |
|---|---|---|
| a0_state_schema_sha | PASS | `{"actual": "94ecf461ea2389f47c36ede0ec72e52e4492b1944bfb697cadc32be5bca5c4e0", "schema": "94ecf461ea2389f47c36ede0ec72e52e4492b1944bfb697cadc32be5bca5c4e0"}` |
| chi_formula_x1_first5 | PASS | `{}` |
| ee_sentinel_mask | PASS | `{}` |
| q_not_centered_or_anchored | PASS | `{}` |
| future_initial_state_is_predicted | PASS | `{}` |
| no_hard_anchor_skip | PASS | `{}` |
| future_query_independent_of_eol | PASS | `{}` |
| causal_gru | PASS | `{}` |
| autonomous_dynamics | PASS | `{}` |
| fixed_rk4_step | PASS | `{"hmax": 5000, "max_step_cycles": 10}` |
| interpolation_shape_contract | PASS | `{"anchors": 128, "output": "[B,5000]"}` |
| outer_test_not_loaded | PASS | `{"loader": "train,val only"}` |
| no_forbidden_backbone | PASS | `{}` |
| runtime_future_init_q | PASS | `{"max_abs_error": 0.0}` |
| strict_repeat | PASS | `{"max_abs_error": 0.0}` |
| output_shape | PASS | `{"a1": [2, 5000], "direct": [2, 5000]}` |
| causality_prefix | PASS | `{"max_abs_prefix_error": 0.0}` |
| rk4_numeric | PASS | `{"expected": 1.1051709180756477, "value": 1.1051708459854126}` |
| parameter_budget | PASS | `{"a1": 59717, "direct": 76538}` |
