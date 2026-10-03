# N5P Data Separation Audit

H0 is frozen. PCA, target standardization, Ridge alpha selection, and MLP epoch selection use source-train rows only. Source-validation is used for final probe evaluation and diagnostic decompositions. Outer-test targets are not accessed.

| Fold | Train | Validation | Outer test |
|---|---:|---:|---:|
| HUST | 480 | 52 | 44 |
| ISU_ILCC | 392 | 42 | 142 |
| RWTH | 477 | 51 | 48 |
| MATR | 427 | 46 | 103 |
