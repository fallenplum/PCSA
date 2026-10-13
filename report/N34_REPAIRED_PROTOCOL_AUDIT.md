# N34 repaired protocol audit

## Scope

The first N34 P1/P2 implementation was invalidated after a code review found
that the H2 time-only and D6 discrete controls did not match their registered
definitions, D7 had been treated as a D3 alias, and fit initialization was not
recorded as a paired seed contract. Those artifacts remain under
`results/n34_batch/P1_v3_matched_controls` and `P2_confirmation` with an
`INVALID_PRE_REPAIR` marker and are excluded below.

The repaired lock is `configs/N34_INFO_DYNAMICS_REPAIR_LOCK.json`. The repaired
run is `results/n34_batch/V4_REPAIRED_PROTOCOL`.

## Contract checks

- Four source-internal nested tasks only; no outer target was opened.
- K=100, 5,000-cycle physical horizon, 128 fixed queries, SOH100 anchor,
  future-only masks, and real-SOH metric decoding were retained.
- Every fit records the source/validation/inner battery split audit, initial
  base hash, initial encoder hash, selected-state hash, and source loader order
  hash.
- H2 uses a correction that does not feed the evolving latent state back into
  its field. D6 uses fixed-step discrete Euler updates. D7 is assessment-only:
  it uses the selected D3 state and a same-dataset grouped cyclic derangement;
  it performs no D7 optimization step.
- P1 completed 96/96 manifest rows with 0 failed fits. No checkpoint or raw
  corpus was written to Git.

## Decision

P1 is complete, but no mechanism is promoted. H1 ODE correction improves the
  SADT baseline by 0.1862 pp on average and is positive on 3/4 tasks, yet it is
  worse than the H0 spline control by 0.0710 pp and worse than the H2 time-only
  control by only 0.0110 pp. It therefore fails the preregistered necessary
  control gate. S3 is positive against SADT but fails its matched direct control
  gate. The repaired status is `NO_MECHANISM_PROMOTED`; P2 is correctly closed.

The full paired values are in `V4_REPAIRED_PROTOCOL/P1_NECESSITY_COMPARISONS.csv`
and `V4_REPAIRED_PROTOCOL/ALL_P1_CELLS_4TASKS.csv`.
