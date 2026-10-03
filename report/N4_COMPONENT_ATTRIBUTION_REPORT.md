# N4 R3 Component Attribution

The following is inference-only masking of the trained R3 adapter. Positive values mean the masked model has higher MAPE than full R3. These deltas are descriptive and are not used to redesign windows or select a model.

| Fold | ZERO_D50 | ZERO_D25 | ZERO_DK | ZERO_ALL_CONTRAST |
|---|---:|---:|---:|---:|
| HUST | 0.000132 | 0.000041 | 0.000013 | 0.001444 |
| ISU_ILCC | 0.000052 | 0.000027 | 0.000003 | 0.000082 |
| RWTH | -0.000027 | -0.000052 | -0.000065 | -0.000143 |
| MATR | -0.000469 | -0.000905 | -0.001029 | -0.002197 |

No component has a stable cross-fold advantage; the all-contrast mask changes sign across folds.
