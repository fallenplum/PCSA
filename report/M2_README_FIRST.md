# M2 evidence handoff

Read M2_TREND_HORIZON_TRANSFER_REPORT.md and M2_PREREGISTRATION.md.

Portable verification: `python -I scripts/verify_m2_delivery.py --evidence-only`.

Full training requires the recorded CUDA/mamba runtime, external read-only canonical data and original M1 selected baseline weights. Environment and hashes are in audit/M2_PREFLIGHT.json. Compiler wrapper must point to the verified existing local toolchain. No dependency upgrades are part of this protocol.

Run preflight, then smoke, then `python scripts/supervise_m2_pipeline.py`. Use the frozen execution source record and the original source commit when reproducing training. Candidates initialize from seeds; baseline weights are used solely for source-only replay. Source validation is the sole selection/evaluation split. Outer targets and Na/Zn are not evaluated.

Checkpoints and raw data are intentionally external to the lightweight evidence ZIP. The recorded original baseline paths are local provenance, not portable dependencies for evidence-only replay.

## Recorded numerical recovery

The frozen runner fails fast on nonfinite gradients. B2/MATR/seed2024 overflowed at epoch10 with scale65536. After three failures, a separate train-only diagnostic and default factor0.5 backoff reduced scale to32768 and preserved every other checkpoint field. This was an operational amendment after failure, not an originally predeclared retry policy.

To reproduce this specific failure recovery from the saved epoch9 boundary: run `python scripts/recover_m2_amp.py`, resume the original pipeline, then run `python scripts/recover_m2_amp.py --finalize`. The script refuses to modify completed cells, uses no validation metrics to choose scale, and keeps the original checkpoint backup. Review audit/M2_AMP_NUMERICAL_RECOVERY.json and all failure logs. A different numerical failure requires its own transparent audit; do not change trend windows, losses or gates.

Current decision is M2.0 NO_GO because the total B2-vs-B0 gain is below the frozen 0.03pp margin. The incremental B2-vs-B1 comparison passed single-seed screening. M2.1 has no fits.
