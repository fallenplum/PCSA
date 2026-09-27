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

After the user rebooted the instance, the compact per-cell metric summary was retrieved and checked locally. The authoritative compact copies are:

- `results/SERVER_REFERENCE_BASELINES_108_SUMMARY.json`
- `results/SERVER_REFERENCE_BASELINES_108_SUMMARY.csv`

The summary contains 108/108 cells, 108/108 completed statuses, zero missing metric rows, and confirms that every test was opened once after best-validation-checkpoint selection. Raw remote prediction directories and checkpoints were not copied into the repository.

## Compact metric aggregation

The following are unweighted means over the completed cells in each stage/model group. Each group has the same number of seeds per dataset, so the Li LODO rows also equal the dataset-equal macro mean.

| stage | model | cells | mean MAPE (%) | mean RMSE | mean MAE |
|---|---|---:|---:|---:|---:|
| li_lodo | CPMLP | 30 | 7.057415 | 0.074676 | 0.064954 |
| li_lodo | PatchTST | 30 | 11.932353 | 0.118663 | 0.108013 |
| li_lodo | DLinear | 30 | 23.002589 | 0.296224 | 0.217080 |
| crosschem | CPMLP | 6 | 14.411342 | 0.142237 | 0.127881 |
| crosschem | PatchTST | 6 | 16.820576 | 0.168035 | 0.149980 |
| crosschem | DLinear | 6 | 59.714264 | 0.615529 | 0.542464 |

These means summarize the retrieved per-cell metrics; they do not replace the per-battery CSV artifacts on the vGPU data disk.

The local formal baseline is a separate 90-cell protocol (BatteryMFormer, CPTransformer, iTransformer). It was paused at 78/90 for the PCSA F4 gate and has now been resumed serially after the PCSA gate passed; it is not part of this 108-cell server-reference completion count.
