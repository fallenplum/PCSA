# N6 Protocol Audit

- Status: **PASS**
- Protocol: N6_BASELINE_PRESERVING_LIFETIME_SHAPE_DECODER
- Folds: HUST, ISU_ILCC, RWTH, MATR
- Seed: 2024 (single seed; multi-seed deferred)
- Input contract: N1A-V4_SOH_RAW
- Direct and factorized branches use matched data order, optimizer, epoch budget, and source-validation checkpoint selection.
- Factorized inference receives history only; true lifetime and oracle future shape are excluded.
- Fusion path is scalar 	anh gate initialized at zero.
- Outer test was not accessed.
