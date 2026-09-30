# B6 DSAD P1 Complementarity Report

## Scope

This report uses only the four locked development validation folds (HUST,
ISU_ILCC, RWTH, MATR), seed 2024, K=100. Outer test remains sealed.

## Harmonized development metric

The primary metric is per-battery future MAPE, averaged within fold and then
equally across the four folds. The recomputed macro values are B0 **1.608389%**,
B4 **1.656864%**, and B5 **1.605091%**.

## Complementarity and post-hoc headroom

| Quantity | Macro value |
|---|---:|
| B0 | 1.608389% |
| B5 ensemble | 1.605091% |
| Oracle-Hard | 1.360556% |
| Oracle-Convex-MAPE | 1.314307% |
| Oracle-Hard gain vs B0 | +0.247833 pp |
| Oracle-Convex-MAPE gain vs B0 | +0.294082 pp |

B5 wins 97 of 191 validation batteries overall. Its fold win fractions are
HUST 0.5385, ISU_ILCC 0.5000, RWTH 0.6275, and MATR 0.3478. Gates A and B
therefore pass: the branches are complementary in this validation audit and
the post-hoc oracle has sufficient headroom.

## Stop boundary

Gate C requires a global scalar mixture selected from valid source-train
cross-fitted branch predictions. The available cross-fit attempt was
invalidated because inner B5 basis fitting and checkpoint selection were not
strictly held out from inner-heldout batteries. Its files are archived under
outputs/b6_invalid_pre_audit and excluded from formal evidence.

Therefore Gate C is **not evaluated**, P1 is **INCONCLUSIVE**, and the prompt
does not authorize P2 gate training, P2B confirmation, or P3 outer testing.

## Strengths and risks

**Strengths:** metric harmonization is explicit; P1 uses complete fixed-horizon
predictions; oracle diagnostics show real per-battery complementarity; all
outer-test artifacts remain sealed.

**Risks:** the adaptive routing mechanism has not been demonstrated; oracle
headroom is post-hoc and not deployable; the invalidated cross-fit cannot be
used to estimate gate predictability.

## Confidence

Confidence is **high** for the reported P1 validation numbers and their stop
boundary, and **low** for any claim that B6 adaptive routing is deployable.
