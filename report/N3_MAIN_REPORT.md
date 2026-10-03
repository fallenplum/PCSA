# N3 History Backbone Screening Report

## Protocol

This is the locked single-seed development screen (`seed=2024`) on HUST, ISU_ILCC, RWTH, and MATR. It uses the N1A-V4/S0 input contract, zeroed CE/EE, the same direct trajectory decoder, masked future trajectory MSE, and source validation only. Multi-seed confirmation and formal outer-test evaluation remain deferred.

## Results

| Variant | Mean dataset-macro MAPE (%) | Positive folds versus H0 | Active parameters | Status |
|---|---:|---:|---:|---|
| N3-H0_TRANSFORMER | 1.827311 | reference | 690,784 | retained baseline |
| N3-H1_MAMBA2 | 1.965823 | 0/4 | 604,816 | formal, gate failed |
| N3-H2_MULTISCALE | 1.924753 | 1/4 | 279,139 | gate failed |
| N3R-H2R_CAPACITY_MATCHED | 1.952272 | 1/4 | 660,192 | capacity repair, gate failed |

H1 and H2R both fail to beat H0 on the mean development gate. H1 is now a valid actual Mamba2 run rather than a dependency-failure placeholder. H2R fixes the prior capacity mismatch but does not recover accuracy.

## Decision

The retained development backbone is H0 Transformer. The formal H1 order test does not show degradation under reverse or shuffle, and the full-history window is only marginally better than late windows. The current evidence supports retaining the Transformer baseline while leaving multi-seed and outer-test claims open.

The complete repair evidence is in [N3R_SUPPLEMENTARY_REPAIR_REPORT.md](N3R_SUPPLEMENTARY_REPAIR_REPORT.md).
