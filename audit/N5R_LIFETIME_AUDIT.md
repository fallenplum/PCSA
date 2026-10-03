# N5R Lifetime Audit

- Locked endpoint: `endpoint = eol_index - 1` when `eol_index == last_valid + 1`; otherwise the mask-derived last valid cycle.
- This is the canonical corpus boundary converted to its last observed target index, so tau=1 is observed and no extrapolation is used.
- Interpolation audit results:

  - HUST / train: complete normalized trajectories=480, failures=0
  - HUST / val: complete normalized trajectories=52, failures=0
  - ISU_ILCC / train: complete normalized trajectories=392, failures=0
  - ISU_ILCC / val: complete normalized trajectories=42, failures=0
  - RWTH / train: complete normalized trajectories=477, failures=0
  - RWTH / val: complete normalized trajectories=51, failures=0
  - MATR / train: complete normalized trajectories=427, failures=0
  - MATR / val: complete normalized trajectories=46, failures=0
