# N0 Formal Baseline Acceptance

Status: **PASS**; accepted cells: **90/90**.

The formal matrix is the current locked Li-ion LODO protocol: 10 datasets × 3 selected models × 3 seeds, K=100. Every cell is checked against its DONE marker, corpus/split/config hashes, primary artifact hash, validation lock, and test interval.

| Model | Cells | Passed |
|---|---:|---:|
| BatteryMFormer | 30 | 30 |
| CPTransformer | 30 | 30 |
| iTransformer | 30 | 30 |

The formal test artifact is checked after validation checkpoint selection. The audit does not recompute predictions and does not modify formal outputs.

Boundary: BatteryMFormer's lifetime label is used only by its training auxiliary loss; it is not supplied as an inference input. This is recorded as a protocol caveat rather than silently treated as absent.
