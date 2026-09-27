# Server-reference baseline 108-cell final report

## Completion audit

The remote server-reference matrix completed **108/108 cells** before shutdown:

- models: PatchTST, CPMLP, DLinear;
- stages: 90 Li LODO cells plus 18 cross-chemistry cells;
- seeds: 42, 2024, 3407;
- pending: 0;
- running: none;
- failures: 0;
- every cell was marked done, test-opened, and manifest-present in the final remote status snapshot.

The final remote status was updated at `2026-09-26T22:46:04.599407Z` and re-verified at `2026-09-27T01:11:11.984907Z`. The AutoDL instance was then shut down manually after the completion gate was validated.

## Evidence boundary

After the user rebooted the instance, the compact **K=100** per-cell and per-battery metric summaries were retrieved and checked locally. The authoritative primary copies are:

- `results/SERVER_REFERENCE_BASELINES_108_SUMMARY.json`
- `results/SERVER_REFERENCE_BASELINES_108_SUMMARY.csv`
- `results/SERVER_REFERENCE_BASELINES_108_K100_PER_BATTERY.csv`

The summary contains 108/108 cells, 108/108 completed statuses, zero missing K=100 metric rows, and confirms that every test was opened once after best-validation-checkpoint selection. Raw remote prediction directories and checkpoints were not copied into the repository.

The previous `test_predictions/metrics.json` aggregation was retained under `results/SERVER_REFERENCE_BASELINES_108_ALL_CONTEXTS_SUMMARY.{json,csv}` for audit only. It pools contexts K=1–100 and is explicitly **not** the paper primary endpoint.

## Compact metric aggregation

The primary endpoint is battery MAPE after observing the first 100 cycles, over the future SOH trajectory `[100:eol)`. Values below are equal-dataset macro estimates after seed averaging per battery; intervals are the 10,000-replicate hierarchical bootstrap 95% intervals.

| stage | model | cells | K=100 MAPE (%) | bootstrap 95% CI |
|---|---|---:|---:|---:|
| li_lodo | CPMLP | 30 | 6.852788 | [6.564590, 7.142405] |
| li_lodo | PatchTST | 30 | 13.652044 | [13.244117, 14.061656] |
| li_lodo | DLinear | 30 | 31.202876 | [29.285702, 33.152998] |
| crosschem | CPMLP | 6 | 15.984849 | [15.549785, 16.439688] |
| crosschem | PatchTST | 6 | 18.229035 | [17.753339, 18.716399] |
| crosschem | DLinear | 6 | 84.946201 | [81.613099, 88.197602] |

The earlier K=1–100 pooled values must not be used in the paper tables.

The local formal baseline is a separate 90-cell protocol (BatteryMFormer, CPTransformer, iTransformer). It was paused at 78/90 for the PCSA F4 gate and has now been resumed serially after the PCSA gate passed; it is not part of this 108-cell server-reference completion count.
