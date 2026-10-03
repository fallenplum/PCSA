# N5R Data Separation Audit

All geometry objects are fitted from source-train rows. Source-validation rows are used for oracle projection/latent solve and reconstruction scoring only. Outer-test rows are never indexed for target extraction.

| Fold | Train | Validation | Outer test | Fit stage |
|---|---:|---:|---:|---|
| HUST | 480 | 52 | 44 | source_train_only |
| ISU_ILCC | 392 | 42 | 142 | source_train_only |
| RWTH | 477 | 51 | 48 | source_train_only |
| MATR | 427 | 46 | 103 | source_train_only |
