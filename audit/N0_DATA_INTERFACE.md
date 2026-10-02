# N0 Data Interface

Canonical corpus shape: `[701, 100, 4, 300]`; Li-ion rows: `576`; K=`100`.

| Channel | Index | Contract |
|---|---:|---|
| voltage | 0 | raw cycle curve channel |
| current | 1 | raw cycle curve channel |
| capacity | 2 | raw cycle curve channel |
| normalized_coordinate | 3 | fixed within-cycle coordinate |

Legal observed history is `cycle_curve_data`, `soh_input`, and `cycle_features` over the first K cycles. `soh_trajectory` and `trajectory_mask` are future labels/masks. `eol_index` is used to define the valid target interval and is not a model input for N1.

The canonical evaluator maps encoded SOH to the reported scale with `0.8 + 0.2 * encoded_soh`. Fold normalization must be fitted on source-train batteries only. The corpus manifest confirms that raw curves after cycle 100 are not retained.

A0 `chi` is treated as an electrochemical curve-deformation coordinate only when used as a semantic probe; the audit does not assign it a mechanism such as resistance or SEI state.

Forbidden shortcuts for N1: hard output anchoring, copying q_K to the future, EOL/lifetime-scaled future time, and target-test statistics.
