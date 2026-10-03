# N5R Masked Target Audit

- Target: absolute SOH from `soh_trajectory * 0.2 + 0.8`.
- Mask: existing `trajectory_mask`; missing entries remain missing.

## HUST / train

- Samples: 480; valid-anchor mean/median/min/max: 18.115/14.000/1/125
- Valid-anchor count quantiles: {'q0': 1.0, 'q25': 10.0, 'q50': 14.0, 'q75': 19.0, 'q100': 125.0}
- Interior-hole violations: 0 across 0 batteries; prefix structured: **True**

## HUST / val

- Samples: 52; valid-anchor mean/median/min/max: 16.904/14.000/3/90
- Valid-anchor count quantiles: {'q0': 3.0, 'q25': 9.0, 'q50': 14.0, 'q75': 17.0, 'q100': 90.0}
- Interior-hole violations: 0 across 0 batteries; prefix structured: **True**

## ISU_ILCC / train

- Samples: 392; valid-anchor mean/median/min/max: 18.321/14.000/2/81
- Valid-anchor count quantiles: {'q0': 2.0, 'q25': 10.0, 'q50': 14.0, 'q75': 20.0, 'q100': 81.0}
- Interior-hole violations: 0 across 0 batteries; prefix structured: **True**

## ISU_ILCC / val

- Samples: 42; valid-anchor mean/median/min/max: 15.000/13.500/3/56
- Valid-anchor count quantiles: {'q0': 3.0, 'q25': 9.0, 'q50': 13.5, 'q75': 17.75, 'q100': 56.0}
- Interior-hole violations: 0 across 0 batteries; prefix structured: **True**

## RWTH / train

- Samples: 477; valid-anchor mean/median/min/max: 20.962/14.000/1/125
- Valid-anchor count quantiles: {'q0': 1.0, 'q25': 10.0, 'q50': 14.0, 'q75': 22.0, 'q100': 125.0}
- Interior-hole violations: 0 across 0 batteries; prefix structured: **True**

## RWTH / val

- Samples: 51; valid-anchor mean/median/min/max: 18.961/15.000/3/90
- Valid-anchor count quantiles: {'q0': 3.0, 'q25': 9.0, 'q50': 15.0, 'q75': 20.0, 'q100': 90.0}
- Interior-hole violations: 0 across 0 batteries; prefix structured: **True**

## MATR / train

- Samples: 427; valid-anchor mean/median/min/max: 20.810/14.000/1/125
- Valid-anchor count quantiles: {'q0': 1.0, 'q25': 9.0, 'q50': 14.0, 'q75': 21.0, 'q100': 125.0}
- Interior-hole violations: 0 across 0 batteries; prefix structured: **True**

## MATR / val

- Samples: 46; valid-anchor mean/median/min/max: 19.848/15.000/3/90
- Valid-anchor count quantiles: {'q0': 3.0, 'q25': 9.25, 'q50': 15.0, 'q75': 20.0, 'q100': 90.0}
- Interior-hole violations: 0 across 0 batteries; prefix structured: **True**

