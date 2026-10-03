# N4 Recent Summary Report

Primary contrast: **R1 → R2**.

- Mean gain: **0.000463 pp**
- Positive folds: **2/4**
- Fold gains: `{"HUST": 0.000933186676936204, "ISU_ILCC": -9.225117562139395e-05, "MATR": -0.0006330601845674355, "RWTH": 0.0016451016587970546}`

This fails Gate R because the mean gain is positive but fewer than 3/4 folds improve. R2's improvement over R0 is inherited from the extra adapter capacity already present in R1; it is not sufficient to claim recent-summary information adds predictive value.
