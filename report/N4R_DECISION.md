# N4R Decision

Final status: N4R_MIXED_OR_INCONCLUSIVE

- Strong optimization effect: supported, C0 to C1 = 0.142197 pp, 4/4.
- Frozen adapter local effect: weakly supported, C0 to C2 = 0.043422 pp, 3/4.
- Adapter marginal effect beyond matched fine-tuning: not supported, C1 to C3 = -0.000413 pp, 2/4.
- From-scratch architecture effect: weak positive but not strong, F0 to F1 = 0.032553 pp, 3/4, below 0.05 pp.

The N4 0.1418 pp result is attributed primarily to second-stage restart fine-tuning under source-validation selection. Retain the adapter as provisional only; do not make an architectural promotion or open the outer test from this result.
