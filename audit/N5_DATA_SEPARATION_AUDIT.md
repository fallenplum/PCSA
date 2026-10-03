# N5 Data Separation Audit

Status: **PASS**

- Geometry fitting rows: source-train complete-anchor targets only.
- Validation targets: not used for fitting; only coverage was inspected.
- Outer test: not accessed.

Because the complete-anchor set is empty in every fold, no fitted geometry object is created.
