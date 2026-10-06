# SAED1 C0-C3 causal ablation

The four cells use the identical 1.416M-parameter model, optimizer, training budget and source-validation selection. Only phenotype/evolution stream content changes; the fixed within-cycle coordinate remains as positional input.

| Cell | mean dataset-macro MAPE (%) | mean τ50 | mean τ100 | mean τ200 |
|---|---:|---:|---:|---:|
| A0_ANCHOR_BASE | 1.757861 | 0.533333 | 0.731149 | 1.091253 |
| C0_ZERO_ZERO | 1.705444 | 0.474263 | 0.700447 | 1.021309 |
| C1_R_ZERO | 1.714658 | 0.486489 | 0.666989 | 1.008604 |
| C2_ZERO_X | 1.747714 | 0.495492 | 0.687773 | 1.055764 |
| C3_R_X | 1.690812 | 0.454945 | 0.722480 | 1.035937 |

- P0/C3 gain over A0: **0.067049 pp**.
- C0 gain over A0: **0.052417 pp**, or **78.2%** of the C3/P0 gain.
- Raw-history effect without R_i (C0 − C2): **-0.042270 pp**; positive means raw history helps. 
- Raw-history effect with R_i (C1 − C3): **0.023846 pp**.

## Answer

C0 captures most of the P0 gain; raw history is harmful without R_i and helpful only conditionally on R_i. This is an interaction, not evidence that raw electrochemical history alone has independent architectural value.

C0 is not numerically equal to A0, so the extra branch capacity and optimization dynamics are a substantial confound. C2 is worse than C0, while C3 is better than C0; therefore the evidence supports a conditional R_i × raw-history interaction, not a standalone raw electrochemical-history architectural claim.

No outer LODO batteries or confirmation seeds were used.
