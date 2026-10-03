# N4R Frozen Adapter Report

C2 freezes the complete H0 core and trains only the 512 to 64 to 128 global adapter. The optimizer has 41,152 parameter elements per fold. N4R_FROZEN_CORE_AUDIT passes: every frozen-core hash is unchanged and maximum absolute frozen tensor change is zero.

Mean C0 to C2 gain is 0.043422 pp on 3/4 folds. This supports local recalibration on a fixed representation, not a standalone architecture claim.
