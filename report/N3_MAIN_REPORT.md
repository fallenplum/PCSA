# N3 History Backbone Screening Report

## Protocol

This is the locked single-seed development screen (`seed=2024`) on HUST, ISU_ILCC, RWTH, and MATR. It uses the N1A-V4/S0 input contract, the same direct trajectory decoder, masked future trajectory MSE, and source validation only. Multi-seed confirmation and formal outer-test evaluation remain deferred.

## Results

| Variant | Mean dataset-macro MAPE (%) | Positive folds versus H0 | Active parameters | Status |
|---|---:|---:|---:|---|
| N3-H0_TRANSFORMER | 1.827311 | reference | 690,784 | retained baseline |
| N3-H1_MAMBA2 residual | 1.925552 | 1/4 | 618,640 | repaired, gate failed |
| N3-H2_MULTISCALE | 1.924753 | 1/4 | 279,139 | gate failed |
| N3R-H2R_CAPACITY_MATCHED | 1.952272 | 1/4 | 660,192 | capacity repair, gate failed |

The previous bare-mixer H1 result is superseded by the corrected residual implementation and is not used for the final decision.

## Decision

The retained development backbone remains H0 Transformer. Correct residual H1 is valid but does not beat H0 on the mean. Its reverse diagnostic improves slightly while shuffle degrades slightly, which is insufficient for the proposed ordered-degradation state-space signature. Multi-seed and outer-test claims remain open.

The implementation and evidence details are in [N3R_RESIDUAL_MAMBA2_REPAIR_REPORT.md](N3R_RESIDUAL_MAMBA2_REPAIR_REPORT.md).
