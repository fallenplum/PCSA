from __future__ import annotations

import math
from pathlib import Path
import tempfile

import pytest
import torch

from scripts.eo_ddssm_final_validation import p3_data
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2


def test_freespectrum_parameter_contract_and_fixed_checkpoint_compatibility():
    calibration = obs_r2.load_fold_calibration("ISU_ILCC")
    fixed = r_mod.P1BAsymmetricModel("Route-10", calibration, seed=2024)
    free = r_mod.P1BAsymmetricModel("Route-10", calibration, seed=2024, learnable_spectrum=True)
    assert fixed.parameter_count() == 101459
    assert free.parameter_count() == 101463
    common = set(fixed.state_dict()) & set(free.state_dict())
    assert max(torch.max(torch.abs(fixed.state_dict()[k] - free.state_dict()[k])).item() for k in common) == 0.0
    assert set(free.state_dict()) - set(fixed.state_dict()) == {
        "core.intra_encoder.observer.spectrum_delta"
    }
    mu, r = free.core.intra_encoder.observer.spectrum_mu_and_r(dtype=torch.float32, device=torch.device("cpu"))
    assert abs(float(mu[0].item()) - obs_r2.FICK_MU[0]) < 1e-6
    assert torch.all(mu[1:] > mu[:-1])
    assert abs(float(r[0].item()) - 1.0) < 1e-7
    assert torch.all(r > 0.0)


def test_freespectrum_reverse_init_and_extreme_ordering():
    calibration = obs_r2.load_fold_calibration("ISU_ILCC")
    free = r_mod.P1BAsymmetricModel("Route-10", calibration, seed=1234, learnable_spectrum=True)
    obs = free.core.intra_encoder.observer
    mu, r = obs.spectrum_mu_and_r(dtype=torch.float32, device=torch.device("cpu"))
    for i, val in enumerate(obs_r2.FICK_MU):
        assert abs(float(mu[i].item()) - val) <= 1e-5
        assert abs(float(r[i].item()) - (val / obs_r2.FICK_MU[0]) ** 2) <= 1e-5

    with torch.no_grad():
        for probe in (-40.0, 0.0, 40.0):
            obs.spectrum_delta.fill_(probe)
            pmu, pr = obs.spectrum_mu_and_r(dtype=torch.float32, device=torch.device("cpu"))
            assert torch.isfinite(pmu).all() and torch.isfinite(pr).all()
            assert torch.all(pmu[1:] > pmu[:-1])
            assert torch.all(pr > 0.0)


def test_target_role_refuses_unsealed_access():
    with tempfile.TemporaryDirectory(dir=r_mod.ROOT / ".cache") as tmp:
        fake_seal = Path(tmp) / "missing_seal.json"
        fake_lock = Path(tmp) / "missing_lock.json"
        with pytest.raises(PermissionError):
            p3_data.verify_joint_source_seal(seal_path=fake_seal, lock_path=fake_lock)
        with pytest.raises(PermissionError):
            p3_data.load_or_build_fold_role_pack("CALCE", "test", seal_path=fake_seal, lock_path=fake_lock)
