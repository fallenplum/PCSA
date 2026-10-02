# N1A P0 Masking Audit

Status: **PASS**.

The five variants instantiate the same `N1-C0_DIRECT` graph with 807,652 total parameters and 690,784 parameters on the active C0 forward path. The only variant change is zero masking after source-train normalization.

| Check | Result |
|---|---|
| RAW channels are voltage/current/capacity only | PASS |
| COORD channel remains available in all variants | PASS |
| SOH and CE/EE dimensions remain present in all variants | PASS |
| Removed standardized modalities are set to zero | PASS |
| Tensor shapes stay `[B,100,4,300]` and `[B,100,3]` | PASS |
| C0 direct decoder is used for every variant | PASS |
| No hard SOH anchor or residual shortcut | PASS |
| No EOL/lifetime input or EOL-scaled query grid | PASS |
| Source-train-only normalization | PASS |
| Outer-test rows materialized | **FALSE** |

Variant masks:

| Variant | RAW | COORD | Q | CF |
|---|---:|---:|---:|---:|
| `N1A-V0_FULL` | keep | keep | keep | keep |
| `N1A-V1_SOH_ONLY` | zero | keep | keep | zero |
| `N1A-V2_RAW_ONLY` | keep | keep | zero | zero |
| `N1A-V3_SOH_CF` | zero | keep | keep | keep |
| `N1A-V4_SOH_RAW` | keep | keep | keep | zero |

The formal outer-test count is recorded in each run manifest for provenance, but no outer-test row is passed to a dataset or evaluator.
