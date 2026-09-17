# Claims and evidence

| Claim | Required evidence | Current status |
|---|---|---|
| K=100 future-SOH task is leakage safe | corpus/split audit, train-only normalization, no post-100 raw input | SUPPORTED |
| Full PCSA improves Li dataset-macro K=100 over A0-PM | complete 10-dataset × 3-seed matrix and hierarchical bootstrap | SUPPORTED |
| Full PCSA improves every Li dataset | positive dataset-level effects everywhere | NOT SUPPORTED: MICH, RWTH, Stanford_2 are non-positive |
| Na-ion zero-shot gain is robust | Li-only adaptation, 3 seeds, paired interval above zero | SUPPORTED |
| Zn-ion zero-shot gain is robust | paired interval above zero | NOT CONFIRMED: interval crosses zero |
| Gain is only stronger feature engineering | A0-PM vs A0-FM vs Full ablation | NOT SUPPORTED on Li/Na; structured effect is larger |
| Pattern branch is the universal mechanism | stable NoPattern effect across domains/seeds | NOT SUPPORTED |
| Support distance can safely route PCSA | validation-only gate repairs negative transfer | NOT SUPPORTED |
| GRU residual is the final model | cross-domain benefit justifies added component | RETIRED; Full PCSA is selected |
| Formal baselines are complete | 108/108 strict selected-baseline cells plus aggregation audit | IN PROGRESS |

The machine-readable sources of truth are the JSON files under `results/`. Historical evidence under `history/` is explicitly non-current.
