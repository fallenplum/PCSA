# N34 decision

## Result

`NO_MECHANISM_PROMOTED` under the repaired, matched protocol.

P0 completed with `PASS_WITH_BLOCKED_H0_LATENT`: the required source-only
diagnostics passed, but no valid frozen H0 checkpoint artifact existed for the
latent probe. P1 then completed all 24 registered cells over four nested
source-internal tasks at seed 2024 (96 manifest rows).

## Candidate audit

| Candidate | Mean gain vs S0 (pp) | Positive tasks | Worst task (pp) | Necessary-control result |
|---|---:|---:|---:|---|
| H1 direct + ODE | +0.1862 | 3/4 | −0.0472 | **FAIL**: H1 vs H0 −0.0710 pp; H1 vs H2 +0.0110 pp |
| S3 capacity-matched spline | +0.2323 | 4/4 | +0.0124 | **FAIL**: vs S1 +0.0729 pp but only 2/4 positive |
| F2 full raw SADT | 0.0000 | 0/4 | 0.0000 | **FAIL**: no stable gain over input controls |
| D3 nonautonomous state node | −0.5063 | 2/4 | −3.9828 | **FAIL** |

The H1 number is a screening signal, not an ODE mechanism claim. Since the
matched H0 and H2 controls explain the observed P1 difference, no P2
multi-seed confirmation was opened. `P2_MULTI_SEED_MATCHED.csv` records
`NOT_OPEN_P1_GATE_FAIL`.

## Scientific interpretation

Under this source-internal protocol, the data do not support the claim that a
state-dependent continuous ODE correction provides an independent gain beyond
an equally trained smooth or time-only correction. The correct result is a
negative mechanism audit, retaining SADT as the defensible baseline.

The result does not show that electrochemical information is physically absent;
it shows that these registered deployable representations and mechanisms did
not pass their controls on these four source-internal tasks.
