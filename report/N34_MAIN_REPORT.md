# N34 information dynamics batch report

## Final status

The repaired N34 protocol completed P0 and all 24 P1 cells (96 manifest rows)
on four source-internal nested tasks. The final decision is
`NO_MECHANISM_PROMOTED`; P2 was not opened because candidates with apparent
baseline gains failed preregistered necessary controls.

Authoritative artifacts are `report/N34_REPAIRED_PROTOCOL_AUDIT.md`,
`report/N34_REPAIRED_DECISION.md`, and `results/n34_batch/V4_REPAIRED_PROTOCOL/`.

## Main evidence

- P0 passed the data/observability contract with the frozen H0 latent probe
  blocked because no valid checkpoint artifact was present.
- Repaired H1 ODE correction: +0.1862 pp vs S0, but −0.0710 pp vs H0 spline and
  only +0.0110 pp vs H2 time-only correction.
- Repaired S3 capacity-matched spline: +0.2323 pp vs S0, but its matched direct
  control did not satisfy the 3/4 task gate.
- D3 state-dependent node and monotone/signed variants were negative or
  unstable. D7 is assessment-only and is not a deployable model.

## Limitation

These are source-internal nested holdout results, not a new outer LODO test.
No universal unseen-domain improvement claim is made.
