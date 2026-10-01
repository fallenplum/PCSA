# A0 physical state schema

**Final status: `STATE_SCHEMA_READY`**

## Allowed A1 conclusions

- `A1_STATE_VECTOR = ['q', 'chi']`
- `A1_OBSERVATION_INPUTS = ['q', 'X1_voltage_L1']`
- `A1_CONTEXT_INPUTS = ['eta_E']`
- `A1_REJECTED_OBSERVABLES = ['eta_C', 'X2_voltage_gradient', 'X3_capacity_L1', 'X4_charge_discharge_hysteresis', 'normalized_coordinate', 'nominal_capacity']`
- `RECOVERY_BRANCH_RECOMMENDED = YES`

## Observable semantics

| observable | semantic / source | role | evidence |
|---|---|---|---|
| q_t | `q_model=(SOH-0.8)/0.2` from `soh_input`; `q_physical=0.8+0.2*q_model` for selected Li-ion datasets | MANDATORY_STATE | q is finite and present in the K=100 prefix |
| eta_C_t | coulombic efficiency; zero sentinel excluded by `ce_valid_mask` | REJECT | availability, future probe and dynamics probe recorded in CSV |
| eta_E_t | energy efficiency; zero sentinel excluded by `ee_valid_mask` | AUXILIARY_CONTEXT | availability, future probe and dynamics probe recorded in CSV |
| chi_t | electrochemical curve-deformation coordinate; formula `X1_voltage_L1`; reference `median_first5`; X4 disabled | MANDATORY_STATE | pre-registered X1-X4 quality and incremental gates |
| z_t | unresolved degradation state; no direct supervision; dimension not decided in A0 | NEXT_STAGE_LATENT | A0 does not assign physical semantics or dimension |

## Leakage and scope

- Only K=100 prefix observables enter features.
- Test rows, future raw curves, future EOL normalization and future statistics as features are excluded.
- Future labels are used only for diagnostic probes and recovery audit.
- Ridge alpha is selected by source-train battery-level 3-fold CV; source-validation is evaluated once.
- No A1/A2 network, ODE solver, Moirai/LoRA or battery adapter is implemented in A0.
