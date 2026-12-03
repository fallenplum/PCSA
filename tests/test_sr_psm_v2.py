"""Unit tests for SR-PSM V2 legality, physics/SSM math, ODE stability, and C1/C2 isolation."""
from __future__ import annotations

import torch

from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.sr_psm_v2 import common as c
from scripts.sr_psm_v2.preflight import (
    run_c0_reuse_audit,
    run_g1_data_legality,
    run_g2_physical_state_math,
    run_g3_future_dynamics_math,
    run_g4_gradients_and_isolation,
)


def test_g1_data_legality_and_cutoff_isolation() -> None:
    res = run_g1_data_legality(torch.device("cpu"))
    assert res["PASS"], res


def test_g2_physics_and_associative_scan() -> None:
    res = run_g2_physical_state_math(torch.device("cpu"))
    assert res["PASS"], res


def test_g3_autonomous_dynamics_and_substep_convergence() -> None:
    res = run_g3_future_dynamics_math(torch.device("cpu"))
    assert res["PASS"], res


def test_g4_gradients_and_c1_disconnect() -> None:
    res_g3 = run_g3_future_dynamics_math(torch.device("cpu"))
    res_g4 = run_g4_gradients_and_isolation(torch.device("cpu"), int(res_g3["locked_max_substep_cycles"]))
    assert res_g4["PASS"], res_g4


def test_v2_c0_reuse_gates() -> None:
    res = run_c0_reuse_audit(torch.device("cpu"))
    assert res["PASS"], res
