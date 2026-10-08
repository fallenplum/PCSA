# Li-ion Prefix Operating Feature Extraction

- Scope: 576 Li-ion batteries in the locked canonical corpus.
- Boundary: only the first 100 raw cycles were reduced; no future SOH, EOL, trajectory mask or post-100 cycle value was copied.
- Storage: a 486 kB feature-only NPZ plus provenance; no raw arrays or model states.

## Full-corpus checks

| Check | Result |
|---|---|
| battery_count_576 | PASS |
| unique_file_names | PASS |
| prefix_shape_576x100 | PASS |
| all_duration_valid | PASS |
| all_duration_finite | PASS |
| all_duration_positive | PASS |
| all_time_nondecreasing | PASS |
| all_current_valid | PASS |
| manifest_feature_hash_matches | PASS |

## Duration distribution by domain

| Domain | Batteries | Median duration (s) | P10 (s) | P90 (s) | Temperature finite-cycle % |
|---|---:|---:|---:|---:|---:|
| CALCE | 5 | 14895.46 | 14112.60 | 15556.86 | 0.0 |
| HUST | 44 | 3563.00 | 3104.00 | 4016.00 | 0.0 |
| ISU_ILCC | 142 | 5681.50 | 2855.90 | 11864.00 | 0.0 |
| MATR | 103 | 3062.50 | 2617.56 | 3601.79 | 100.0 |
| MICH | 30 | 9437.23 | 9140.73 | 9896.18 | 0.0 |
| RWTH | 48 | 3600.07 | 3600.03 | 3600.11 | 0.0 |
| SNL | 32 | 9455.15 | 8142.30 | 13906.29 | 100.0 |
| Stanford_2 | 101 | 9496.96 | 9373.90 | 9622.12 | 0.0 |
| Tongji | 69 | 14541.83 | 14233.42 | 14963.57 | 0.0 |
| UL_PUR | 2 | 18325.93 | 17669.04 | 18640.19 | 100.0 |

## Gate interpretation

1. Positive duration and monotone raw timestamps pass the semantic extraction gate for a duration experiment.
2. Temperature is not a universal candidate: only the MATR, SNL and UL_PUR samples have finite nonconstant temperature, and the full Li-ion package remains sparse.
3. Duration has a large domain-level scale component. A next model cell must therefore compare absolute duration with a battery-relative normalization and must retain a same-parameter H0 control; it must not be presented as a domain-invariant mechanism without that comparison.
4. This package is an input-provenance artifact, not forecasting evidence. Promotion requires a separate source-only, parameter-matched experiment.
