# SAED3 — Electrochemical Degradation Dynamics Audit

## Scope

This audit tested one predeclared architecture on the four development folds
with seed 2024. The outer LODO test rows were not read.

`R0` reuses the completed T1 true-anchor baseline. `R1` is a new end-to-end
model with:

1. within-cycle V/I/Q/coordinate curve-region tokens;
2. separate thermodynamic-oriented and kinetic-oriented cross-cycle streams;
3. a shared future latent transition operator that predicts a nonnegative
   encoded-SOH degradation rate and integrates it from `SOH_K`.

The stream names are representation labels. They do not establish microscopic
SEI, LLI, LAM, or plating identification.

## Results

| Fold | R0 dataset-macro MAPE (%) | R1 dataset-macro MAPE (%) | R1 - R0 (pp) |
|---|---:|---:|---:|
| HUST | 1.687503 | 2.136192 | +0.448690 |
| ISU_ILCC | 1.700294 | 2.079924 | +0.379629 |
| RWTH | 1.973152 | 2.350354 | +0.377203 |
| MATR | 1.670496 | 1.959434 | +0.288937 |
| **Mean** | **1.757861** | **2.131476** | **+0.373615** |

R1 had 905,251 parameters versus R0's 807,652. Its anchor boundary was exact
at the first query, all outputs were finite, and the mechanism router did not
collapse (`mean kinetic mass` ranged from 0.33 to 0.67 by fold). These checks
do not offset the prediction failure.

## Decision

The preregistered screen required at least 0.03 pp mean improvement, at least
3/4 positive folds, and no fold regression over 0.10 pp. It failed all three:

- mean gain: **-0.373615 pp**;
- positive folds: **0/4**;
- worst regression: **-0.448690 pp**.

The seed-2024 screen therefore stops the multi-seed confirmation. This result
does not show that raw electrochemical history lacks information. It shows that
this particular from-scratch rate/integration operator, under the locked
optimizer and strict nonnegative-rate constraint, did not extract it as well as
the established direct anchored readout.

## Main risk exposed

The operator imposes a strictly nonnegative degradation rate and discards the
strong direct trajectory readout. The canonical validation trajectories can
contain local recovery or non-monotone behavior, so the constraint can create
an optimization and representation bottleneck. A future repair would need to
be a separately locked experiment, for example a baseline-preserving direct
path with a zero-initialized dynamics refinement gate or a signed
irreversible-minus-recovery rate decomposition. No such repair was included in
this result.

## Artifact locations

- protocol lock: `configs/SAED3_ELECTROCHEMICAL_DYNAMICS_LOCK.json`
- runner: `scripts/run_saed3_electrochemical_dynamics.py`
- model: `src/models/saed3_electrochemical_dynamics/`
- structural audit: `audit/SAED3_STRUCTURAL_AUDIT.json`
- screen gate: `results/saed3_electrochemical_dynamics/SAED3_SCREEN_GATE.json`
- completion: `results/saed3_electrochemical_dynamics/SAED3_COMPLETION.json`
- fold metrics: `results/saed3_electrochemical_dynamics/summary_per_cell_fold_seed.csv`
