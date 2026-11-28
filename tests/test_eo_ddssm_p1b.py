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
