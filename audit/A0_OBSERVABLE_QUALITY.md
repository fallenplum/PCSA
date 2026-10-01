# A0 observable quality audit

- protocol: `A0_PHYSICAL_STATE_IDENTIFIABILITY_AUDIT`
- CE/EE zero sentinels excluded: `zero is invalid and excluded from CE/EE valid masks`

## Variable rules

| variable | valid definition | unit/semantic |
|---|---|---|
| voltage | finite curve points under cycle mask | V |
| current | finite curve points under cycle mask | nominal-capacity-normalized current |
| capacity | finite curve points under cycle mask | loader capacity curve units |
| normalized coordinate | finite curve points under cycle mask | dimensionless ξ |
| q | finite SOH prefix under cycle mask | EOL-normalized SOH coordinate |
| eta_C | finite and nonzero CE under cycle mask | coulombic efficiency |
| eta_E | finite and nonzero EE under cycle mask | energy efficiency |
| nominal capacity | finite battery scalar | Ah |

## Gate summaries

- **chi_quality**: `{'X1_voltage_L1': {'per_fold': [{'fold': 'HUST', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.896406243535864, 'direction_consistency': 0.8984962406015038}, {'fold': 'ISU_ILCC', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.9118916673948112, 'direction_consistency': 0.9055299539170507}, {'fold': 'RWTH', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.8512214356020058, 'direction_consistency': 0.8920454545454546}, {'fold': 'MATR', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.9051668640652913, 'direction_consistency': 0.9238900634249472}], 'coverage_gate': True, 'nondegenerate_gate': True, 'association_gate': True}, 'X2_voltage_gradient': {'per_fold': [{'fold': 'HUST', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.7016517357222845, 'direction_consistency': 0.8609022556390977}, {'fold': 'ISU_ILCC', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.7983972564389699, 'direction_consistency': 0.8894009216589862}, {'fold': 'RWTH', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.692543910423682, 'direction_consistency': 0.8352272727272727}, {'fold': 'MATR', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.7164758868593022, 'direction_consistency': 0.86892177589852}], 'coverage_gate': True, 'nondegenerate_gate': True, 'association_gate': True}, 'X3_capacity_L1': {'per_fold': [{'fold': 'HUST', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.9894876819708847, 'direction_consistency': 0.8195488721804511}, {'fold': 'ISU_ILCC', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.9900734741040953, 'direction_consistency': 0.7396313364055299}, {'fold': 'RWTH', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.987828947368421, 'direction_consistency': 0.7784090909090909}, {'fold': 'MATR', 'coverage_battery_fraction': 1.0, 'near_constant_fraction': 0.0, 'median_abs_rho': 0.9924375776998781, 'direction_consistency': 0.945031712473573}], 'coverage_gate': True, 'nondegenerate_gate': True, 'association_gate': True}, 'X4_charge_discharge_hysteresis': {'per_fold': [{'fold': 'HUST', 'coverage_battery_fraction': 0.0, 'near_constant_fraction': 1.0, 'median_abs_rho': nan, 'direction_consistency': nan}, {'fold': 'ISU_ILCC', 'coverage_battery_fraction': 0.0, 'near_constant_fraction': 1.0, 'median_abs_rho': nan, 'direction_consistency': nan}, {'fold': 'RWTH', 'coverage_battery_fraction': 0.0, 'near_constant_fraction': 1.0, 'median_abs_rho': nan, 'direction_consistency': nan}, {'fold': 'MATR', 'coverage_battery_fraction': 0.0, 'near_constant_fraction': 1.0, 'median_abs_rho': nan, 'direction_consistency': nan}], 'coverage_gate': False, 'nondegenerate_gate': False, 'association_gate': False}}`
