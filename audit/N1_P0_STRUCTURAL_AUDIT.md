# N1 P0 Structural Audit

Status: **PASS**.

The four candidates share the same cycle encoder, history input, global query grid, evaluator, and masked absolute trajectory loss. The outer test is not read.

| Candidate | Parameters | Shape | Deterministic | AMP finite |
|---|---:|---|---|---|
| N1-C0_DIRECT | 807652 | True | True | True |
| N1-C1_FQD | 807652 | True | True | True |
| N1-C2_DSFQD | 807652 | True | True | True |
| N1-C3_MOE_DSFQD | 1600756 | True | True | True |

Query positions are global physical cycle offsets from 100 to 4999. No EOL, lifetime, target-domain statistics, q_K skip, or residual output anchor is passed to the model.
