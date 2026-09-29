# PCSA Minimality Attribution R4 M4

- status: **COMPLETE**
- outer test: **sealed**
- anchor-main: `{'positive_folds': 10, 'n': 10, 'macro_pp': 0.2156098557878102, 'pass': True}`
- residual-package: `{'positive_folds': 6, 'n': 10, 'macro_pp': 0.010309266409330742, 'pass': False}`

| Fold | Anchor simple | Dual | Remaining | Persistence gap |
|---|---:|---:|---:|---:|
| CALCE | 0.298205 | -0.154479 | 0.033467 | 5.439455 |
| HUST | 0.056160 | 0.235008 | -0.154446 | 4.897477 |
| ISU_ILCC | 0.048497 | 0.301838 | -0.077764 | 5.310283 |
| MATR | 0.228448 | 0.003571 | 0.016051 | 5.705696 |
| MICH | 0.188741 | 0.299855 | -0.035151 | 4.971057 |
| RWTH | 0.414200 | 0.222313 | 0.017375 | 5.021815 |
| SNL | 0.378227 | -0.049863 | 0.204399 | 5.193336 |
| Stanford_2 | 0.034218 | 0.052022 | 0.097400 | 5.543357 |
| Tongji | 0.423181 | -0.080589 | 0.029291 | 5.515401 |
| UL_PUR | 0.086221 | 0.310705 | -0.027530 | 5.093811 |

Positive effects are left MAPE minus right MAPE; outer-test labels remain sealed.
