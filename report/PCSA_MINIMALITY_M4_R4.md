# PCSA Minimality Attribution R4 M4

- status: **COMPLETE**
- outer test: **sealed**
- persistence target: `target[context:eol]` with one-based visible context
- anchor-main: `{'positive_folds': 10, 'n': 10, 'macro_pp': 0.2156098557878102, 'pass': True}`
- residual-package: `{'positive_folds': 6, 'n': 10, 'macro_pp': 0.010309266409330742, 'pass': False}`

## Existing decomposition

| Fold | Anchor simple | Dual | Remaining | Persistence gap |
|---|---:|---:|---:|---:|
| CALCE | 0.298205 | -0.154479 | 0.033467 | 5.449945 |
| HUST | 0.056160 | 0.235008 | -0.154446 | 4.908147 |
| ISU_ILCC | 0.048497 | 0.301838 | -0.077764 | 5.322968 |
| MATR | 0.228448 | 0.003571 | 0.016051 | 5.716055 |
| MICH | 0.188741 | 0.299855 | -0.035151 | 4.981199 |
| RWTH | 0.414200 | 0.222313 | 0.017375 | 5.032090 |
| SNL | 0.378227 | -0.049863 | 0.204399 | 5.203555 |
| Stanford_2 | 0.034218 | 0.052022 | 0.097400 | 5.553874 |
| Tongji | 0.423181 | -0.080589 | 0.029291 | 5.525112 |
| UL_PUR | 0.086221 | 0.310705 | -0.027530 | 5.104301 |

Positive effects are left MAPE minus right MAPE; outer-test labels remain sealed.

## Minimal model versus full variants

Gain is reference absolute MAPE minus MINIMAL-REL-TRUE absolute MAPE; positive values mean the minimal model wins.

| Comparison | Minimal macro MAPE | Reference macro MAPE | Gain (pp) | Minimal wins | Minimal params (total/trainable) | Reference params (total/trainable) |
|---|---:|---:|---:|---:|---:|---:|
| MINIMAL-REL-TRUE vs FM-REL-TRUE | 1.853580 | 2.039852 | 0.186272 | 8/10 | 493824/493824 | 1226785/1225097 |
| MINIMAL-REL-TRUE vs FM-DUAL-TRUE | 1.853580 | 1.925814 | 0.072234 | 8/10 | 493824/493824 | 1326241/1324553 |
| MINIMAL-REL-TRUE vs NoExplicitODS-DUAL-TRUE | 1.853580 | 1.915504 | 0.061924 | 8/10 | 493824/493824 | 1411015/1274115 |

### Per-fold absolute MAPE and parameter counts

| Fold | MINIMAL MAPE (P/T) | FM-REL MAPE (P/T) | Gain | FM-DUAL MAPE (P/T) | Gain | NoExplicitODS-DUAL MAPE (P/T) | Gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| CALCE | 1.957632 (493824/493824) | 1.879190 (1226785/1225097) | -0.078441 | 2.033669 (1326241/1324553) | 0.076037 | 2.000202 (1411015/1274115) | 0.042570 |
| HUST | 1.757773 (493824/493824) | 1.849166 (1226785/1225097) | 0.091392 | 1.614158 (1326241/1324553) | -0.143615 | 1.768604 (1411015/1274115) | 0.010831 |
| ISU_ILCC | 1.459110 (493824/493824) | 1.773726 (1226785/1225097) | 0.314616 | 1.471888 (1326241/1324553) | 0.012778 | 1.549652 (1411015/1274115) | 0.090542 |
| MATR | 2.051449 (493824/493824) | 2.014916 (1226785/1225097) | -0.036533 | 2.011345 (1326241/1324553) | -0.040104 | 1.995293 (1411015/1274115) | -0.056156 |
| MICH | 2.056785 (493824/493824) | 2.369784 (1226785/1225097) | 0.312999 | 2.069929 (1326241/1324553) | 0.013144 | 2.105080 (1411015/1274115) | 0.048295 |
| RWTH | 1.984438 (493824/493824) | 2.280470 (1226785/1225097) | 0.296033 | 2.058157 (1326241/1324553) | 0.073720 | 2.040782 (1411015/1274115) | 0.056345 |
| SNL | 1.906323 (493824/493824) | 2.102806 (1226785/1225097) | 0.196483 | 2.152670 (1326241/1324553) | 0.246347 | 1.948271 (1411015/1274115) | 0.041948 |
| Stanford_2 | 1.877520 (493824/493824) | 2.011230 (1226785/1225097) | 0.133711 | 1.959208 (1326241/1324553) | 0.081689 | 1.861808 (1411015/1274115) | -0.015711 |
| Tongji | 1.796490 (493824/493824) | 1.892394 (1226785/1225097) | 0.095904 | 1.972983 (1326241/1324553) | 0.176493 | 1.943692 (1411015/1274115) | 0.147202 |
| UL_PUR | 1.688281 (493824/493824) | 2.224833 (1226785/1225097) | 0.536553 | 1.914129 (1326241/1324553) | 0.225848 | 1.941659 (1411015/1274115) | 0.253378 |

P/T denotes total model parameters / trainable parameters. All absolute MAPE values are validation K=100 values; outer-test labels remain sealed.
