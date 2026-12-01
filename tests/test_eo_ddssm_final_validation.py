from __future__ import annotations

import torch

from scripts.eo_ddssm_p1b.router import P1BAsymmetricModel
from scripts.eo_ddssm_v1.observer_r2 import load_fold_calibration


def test_freespectrum_parameter_contract_and_fixed_checkpoint_compatibility():
    calibration = load_fold_calibration("ISU_ILCC")
    fixed = P1BAsymmetricModel("Route-10", calibration, seed=2024)
    free = P1BAsymmetricModel("Route-10", calibration, seed=2024, learnable_spectrum=True)
    assert fixed.parameter_count() == 101459
    assert free.parameter_count() == 101463
    common = set(fixed.state_dict()) & set(free.state_dict())
    assert max(torch.max(torch.abs(fixed.state_dict()[k] - free.state_dict()[k])).item() for k in common) == 0.0
    assert set(free.state_dict()) - set(fixed.state_dict()) == {
        "core.intra_encoder.observer.spectrum_delta"
    }
    assert torch.all(free.core.intra_encoder.observer.spectrum_mu_and_r(dtype=torch.float32, device=torch.device("cpu"))[0][1:] > 0)
