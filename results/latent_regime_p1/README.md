# B2 latent degradation regime audit

This directory contains the four-fold P1 screening audit defined by the B2
prompt. It uses only source-train/source-validation batteries from the HUST,
ISU_ILCC, RWTH, and MATR outer folds. Outer-test rows remain sealed.

The fixed decision is recorded in `FINAL_SUMMARY.json` and the two reports in
`report/`. P1 passed only the cross-dataset retrieval gate. The geometry and
kNN predictive-value gates failed, so P2 and any prototype/expert/routing
network were not opened.

`per_battery_embedding.csv` and the diagnostic plots are analysis artifacts;
they do not constitute a formal outer evaluation or a paper metric.
