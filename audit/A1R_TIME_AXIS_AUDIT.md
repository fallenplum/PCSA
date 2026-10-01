# A1R Time Axis Audit

- status: **PASS**
- contract: `tau=1..4900 -> full_q[:,100:5000]`
- dynamics unit: `physical cycles`

| query | value | expected | abs error |
|---|---:|---:|---:|
| tau1 | 1.0010000467 | 1.0010000000 | 4.673e-08 |
| tau50 | 1.0499999101 | 1.0500000000 | 8.990e-08 |
| tau100 | 1.0999997707 | 1.1000000000 | 2.293e-07 |

Legacy A1 was inspected as a historical negative implementation: its rollout exposed a tau=0 state at the full-output index zero while the first supervised target begins at absolute index K. A1R uses a separate future tensor of length 4900 and writes it to absolute indices K:5000.
