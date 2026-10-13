# N36 域间失败诊断

| domain | cell | MAPE_percent | gap_pp | valid_batteries |
|---|---|---|---|---|
| ISU_ILCC | A0 | 4.154381 | 2.752173 | 142 |
| MATR | A0 | 2.717895 | 1.093957 | 103 |
| Tongji | A0 | 0.818975 | -1.125439 | 69 |
| Stanford_2 | A0 | 5.088824 | 3.114448 | 101 |
| ISU_ILCC | A1 | 3.992293 | 2.099212 | 142 |
| MATR | A1 | 3.677968 | 1.729891 | 103 |
| Tongji | A1 | 0.880624 | -1.805853 | 69 |
| Stanford_2 | A1 | 3.206819 | 0.226410 | 101 |
| ISU_ILCC | A11 | 4.161987 | 2.612841 | 142 |
| MATR | A11 | 3.416724 | 1.854355 | 103 |
| Tongji | A11 | 0.640376 | -1.227892 | 69 |
| Stanford_2 | A11 | 3.656308 | 1.591507 | 101 |
| ISU_ILCC | A2 | 3.939676 | 2.502637 | 142 |
| MATR | A2 | 3.500239 | 2.089580 | 103 |
| Tongji | A2 | 0.782075 | -1.293666 | 69 |
| Stanford_2 | A2 | 2.649606 | 0.580221 | 101 |
| ISU_ILCC | A4 | 3.847222 | 2.631645 | 142 |
| MATR | A4 | 3.308605 | 1.740607 | 103 |
| Tongji | A4 | 0.701386 | -1.081327 | 69 |
| Stanford_2 | A4 | 3.998976 | 2.072731 | 101 |
| ISU_ILCC | A5 | 4.020564 | 2.596377 | 142 |
| MATR | A5 | 3.138412 | 1.539314 | 103 |
| Tongji | A5 | 0.734600 | -1.206409 | 69 |
| Stanford_2 | A5 | 3.934957 | 1.959020 | 101 |

| inner_domain | outer_exclusion | forecast_status | probe_status |
|---|---|---|---|
| ISU_ILCC | HUST | AVAILABLE | source-train grouped-domain P1 records, descriptive only; not the six-domain forecasting confirmation |
| MATR | ISU_ILCC | AVAILABLE | source-train grouped-domain P1 records, descriptive only; not the six-domain forecasting confirmation |
| Stanford_2 | RWTH | AVAILABLE | source-train grouped-domain P1 records, descriptive only; not the six-domain forecasting confirmation |
| Tongji | MATR | AVAILABLE | source-train grouped-domain P1 records, descriptive only; not the six-domain forecasting confirmation |
| HUST | MATR | NOT_TRAINED_P3_GATE_CLOSED | source-train grouped-domain P1 records, descriptive only; not the six-domain forecasting confirmation |
| CALCE | UL_PUR | NOT_TRAINED_P3_GATE_CLOSED | source-train grouped-domain P1 records, descriptive only; not the six-domain forecasting confirmation |

MATR中A2相对SADT退步，不能被其平均增益遮蔽。HUST/CALCE在P1源内留域诊断中同等展示，但本轮未训练其forecaster；六域等权forecast统计NOT_AVAILABLE。各域曲线范围、float16零差分、前后坐标相似度、label支持与source-val/inner gap只提示关联；无因果归因，不单独针对失败域改参数。
