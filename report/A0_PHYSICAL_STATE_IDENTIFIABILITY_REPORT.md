# A0 Physical State Identifiability Audit

- final status: **STATE_SCHEMA_READY**
- seed: `20261001`; K: `100`
- configurations: `HUST, ISU_ILCC, RWTH, MATR`; only source-train/source-validation used
- held-out split: excluded from all analysis outputs

## First-principles conclusion

The audit asks which prefix observables have direct lineage, stable measurement behavior and incremental diagnostic evidence for future degradation dynamics. q is retained because it is the materialized capacity-health coordinate. CE, EE and the pre-registered curve-deformation candidates are accepted only through the explicit availability, stability, future-information and dynamics gates recorded in the machine-readable lock.

## State decision

- `A1_STATE_VECTOR = ['q', 'chi']`
- `A1_OBSERVATION_INPUTS = ['q', 'X1_voltage_L1']`
- `A1_CONTEXT_INPUTS = ['eta_E']`
- `A1_REJECTED_OBSERVABLES = ['eta_C', 'X2_voltage_gradient', 'X3_capacity_L1', 'X4_charge_discharge_hysteresis', 'normalized_coordinate', 'nominal_capacity']`
- `RECOVERY_BRANCH_RECOMMENDED = YES`

## Risks and limitations

- q_model is the loader coordinate `(SOH-0.8)/0.2`; the selected Li-ion dataset IDs follow the loader's 0.8 threshold rule, so q_physical is interpreted as `0.8+0.2*q_model`.
- CE/EE availability depends on loader sentinel handling and may differ by dataset.
- chi is a data-derived deformation coordinate. It is not called polarization, internal resistance or kinetic loss.
- Future probes are diagnostic-only. Rank-8 coefficients for validation are oracle analysis labels and never model inputs.
- Dataset identity separability is a risk diagnostic, not an automatic failure gate.

## Required artifacts

- lineage and quality audits: `audit/A0_DATA_LINEAGE.*`, `audit/A0_OBSERVABLE_QUALITY.*`
- machine-readable probes: `results/a0_state_identifiability/*.csv`
- final schema: `report/A0_PHYSICAL_STATE_SCHEMA.md`, `configs/A0_STATE_SCHEMA_LOCK.json`
- figures: `report/figures/a0_state_identifiability/`
