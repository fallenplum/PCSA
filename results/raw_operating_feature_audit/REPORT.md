# Raw Operating Feature Availability Audit

- Protocol: `RAW_OPERATING_FEATURE_AUDIT_V1`
- Sample: 35 batteries, three deterministic points per canonical domain
- Boundary: only `cycle_data[:100]` was summarized; no future SOH/trajectory label was read as an input.

## Domain-level screen

| Domain | n | Temperature finite-cycle % (median) | Temperature nonconstant-cycle % (median) | Positive duration % (median) | Current finite-cycle % (median) |
|---|---:|---:|---:|---:|---:|
| CALCE | 3 | 0.0 | 0.0 | 100.0 | 100.0 |
| HUST | 3 | 0.0 | 0.0 | 100.0 | 100.0 |
| ISU_ILCC | 3 | 0.0 | 0.0 | 100.0 | 100.0 |
| MATR | 3 | 100.0 | 100.0 | 100.0 | 100.0 |
| MICH | 3 | 0.0 | 0.0 | 100.0 | 100.0 |
| Na-ion | 3 | 0.0 | 0.0 | 100.0 | 100.0 |
| RWTH | 3 | 0.0 | 0.0 | 100.0 | 100.0 |
| SNL | 3 | 100.0 | 100.0 | 100.0 | 100.0 |
| Stanford_2 | 3 | 0.0 | 0.0 | 100.0 | 100.0 |
| Tongji | 3 | 0.0 | 0.0 | 100.0 | 100.0 |
| UL_PUR | 2 | 100.0 | 100.0 | 100.0 | 100.0 |
| Zn-ion | 3 | 0.0 | 0.0 | 100.0 | 100.0 |

## Interpretation gate

- Temperature is eligible for a learned input only if it is finite and non-placeholder across the locked domain sample; a field key existing in the pickle is not sufficient.
- Duration is eligible only when positive-duration coverage is high and its seconds unit is consistent with the raw `time_in_s` contract.
- Current is already an observed curve channel and C-rate is derived from the raw nominal capacity; a cycle summary alone is not treated as an architectural innovation.
- This audit does not establish forecasting gain. Any next training cell must be separately preregistered with a matched generic capacity control and source-only normalization.

## Evidence boundary

The sample is a field-availability screen rather than a claim that all 701 canonical batteries have identical raw-field semantics. A full-corpus feature experiment requires an explicit, fail-closed missingness policy after this screen.
