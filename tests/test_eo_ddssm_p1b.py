"""Focused CPU unit tests for EO-DDSSM P1-B asymmetric feedback router invariants."""
from __future__ import annotations

import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2


def test_p1b_four_arms_exact_parameter_count_and_sharing() -> None:
    cal = obs_r2.load_fold_calibration("ISU_ILCC")
    ref = p1a_c.P1AblationModel("M10-NoVoltageLoss", cal, seed=2024)
    ref_keys = list(ref.core.state_dict().keys())
    ref_sha = p1a_c.model_state_sha256(ref.core)

    for arm in r_mod.P1B_ARM_NAMES:
        m = r_mod.P1BAsymmetricModel(arm, cal, seed=2024)
        assert m.parameter_count() == r_mod.P1B_EXPECTED_PARAMS
        assert m.use_voltage_loss is False
        assert list(m.core.state_dict().keys()) == ref_keys
        assert p1a_c.model_state_sha256(m.core) == ref_sha


def test_p1b_head_delta_at_zero_is_exact_zero() -> None:
    cal = obs_r2.load_fold_calibration("ISU_ILCC")
    m = r_mod.P1BAsymmetricModel("Route-10", cal, seed=2024)
    m.eval()
    h = torch.randn(4, 128)
    a = torch.randn(4)
    t0 = torch.zeros(1)
    with torch.no_grad():
        d0 = r_mod.head_delta_at_t(m.core.head, h, a, t0)
    assert float(d0.abs().max().item()) == 0.0


def test_p1b1_schedule_and_target_seal_gate(tmp_path, monkeypatch) -> None:
    import pytest
    from scripts.eo_ddssm_p1b import p1b1_runner as p1b1

    all_u = p1b1.scheduled_p1b1_units(include_reused=True)
    new_u = p1b1.scheduled_p1b1_units(include_reused=False)
    assert len(all_u) == 16
    assert len(new_u) == 8
    assert sum(1 for u in all_u if u["reuse_from_p1a"]) == 8
    assert {u["arm"] for u in new_u} == {"Route-10", "Route-01"}

    monkeypatch.setattr(p1b1, "LOCK_PATH", tmp_path / "missing_lock.json")
    monkeypatch.setattr(p1b1, "SEAL_PATH", tmp_path / "missing_seal.json")
    with pytest.raises(PermissionError):
        p1b1._verify_p1b1_seal()


def test_p1b2_basis_chain_rule_and_cka_invariants() -> None:
    import numpy as np
    from scripts.eo_ddssm_p1b import p1b2_diagnosis as p1b2

    cal = obs_r2.load_fold_calibration("ISU_ILCC")
    m = r_mod.P1BAsymmetricModel("Route-10", cal, seed=2024)
    m.eval()
    h = np.random.default_rng(7).normal(size=(4, 128)).astype(np.float32)
    a = np.random.default_rng(8).normal(size=(4,)).astype(np.float32)
    dyn = p1b2._compute_time_dynamics_for_views(m.core.head, h, a, (100, 200, 1000, 3187, 5000), torch.device("cpu"))
    assert dyn["chain_rule_max_err"] < 1e-6
    assert dyn["fd_d1_max_err"] < 1e-4
    assert dyn["fd_d2_max_err"] < 1e-3
    assert abs(p1b2._linear_cka(h, h) - 1.0) < 1e-12
