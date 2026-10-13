# N34 repaired reproduction and resource record

- Worktree: `_n34_info_worktree`
- Protocol lock: `configs/N34_INFO_DYNAMICS_REPAIR_LOCK.json`
- P1: 96/96 completed manifests, 0 failed; one seed (2024), four nested tasks, 24 cells with exact F2 reuse and assessment-only D7.
- P2: 0/0; closed by P1 necessary-control failure.
- Device: CUDA single process, `num_workers=0`, fixed 4 CPU threads in repaired runner.
- Solver: FP32 fixed RK4, 16 steps, global time scale 5000; D6 fixed-step Euler.
- Git policy: raw corpus, checkpoints, and dense predictions are excluded.
- Test: `pytest -q tests/test_n34_data_and_ode_contract.py` remains the synthetic/contract gate; rerun after the repaired implementation before delivery.
