# N34 repaired negative results

1. The first P1/P2 implementation was invalid because H2, D6, D7, and paired initialization did not match the locked definitions. Its artifacts are retained under `results/n34_batch/P1_v3_matched_controls` and `P2_confirmation` with `INVALID_PRE_REPAIR` markers.
2. After repair, H1's apparent baseline gain was not separable from the spline and time-only controls.
3. D3 nonautonomous state dynamics were worse than SADT on the repaired tasks.
4. S3 spline improved the baseline but failed its matched direct control gate.
5. No P2 rerun was opened after the repaired P1 gate failed; this is a protocol decision, not a resource failure.
