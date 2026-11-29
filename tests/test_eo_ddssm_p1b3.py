"""Focused CPU unit tests for EO-DDSSM P1-B3 rev2 Direct Degradation Supervision & truncation invariants."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_p1b3 import core as b3_c
from scripts.eo_ddssm_p1b3 import runner as b3_r
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2


def test_p1b3_schedule_and_param_count() -> None:
    units = b3_c.scheduled_p1b3_units()
    assert len(units) == 8
    assert {u["arm"] for u in units} == {"B3-C0", "B3-C1"}
    assert {u["lambda_delta"] for u in units} == {0.0, 1.0}

    cal = obs_r2.load_fold_calibration("ISU_ILCC")
    m = r_mod.P1BAsymmetricModel("Route-10", cal, seed=2024)
    assert m.parameter_count() == 101459


def test_p1b3_nan_safe_delta_targets_and_eval_seal_gate(tmp_path, monkeypatch) -> None:
    role_pack = {
        "query_loss_mask": np.array([[True, False], [True, True]], dtype=bool),
        "anchor_mask": np.array([[True, True, True, False], [True, True, True, True]], dtype=bool),
        "query_targets": np.array([[0.5, np.nan], [-0.2, 0.1]], dtype=np.float32),
        "anchor_targets": np.array([[0.1, 0.1, 0.1, np.nan], [0.0, 0.0, 0.0, 0.3]], dtype=np.float32),
    }
    masked_cache = {
        "voltage_loss_mask": np.zeros((2, 100, 2, 150), dtype=bool),
        "V_target": np.zeros((2, 100, 2, 150), dtype=np.float32),
    }
    den = b3_c.compute_b3_effective_batch_denominators(role_pack, masked_cache, [0, 1], 40)
    assert den["delta_den100"] == 2  # cell 0 has anchor100 False -> 0 pairs; cell 1 has 2 valid pairs
    assert den["delta_denK"] == 3    # cell 0 has anchor40 True & q0 True -> 1 pair; cell 1 -> 2 pairs

    tmb = b3_c.extract_b3_microbatch_targets(role_pack, masked_cache, [0, 1], 40, torch.device("cpu"))
    assert torch.isfinite(tmb["delta_target100"]).all()
    assert torch.isfinite(tmb["delta_targetK"]).all()
    assert float(tmb["delta_target100"][0].abs().max()) == 0.0
    assert np.allclose(tmb["delta_target100"][1].numpy(), np.array([-0.5, -0.2], dtype=np.float32))

    monkeypatch.setattr(b3_c, "LOCK_PATH", tmp_path / "missing_lock.json")
    monkeypatch.setattr(b3_c, "SEAL_PATH", tmp_path / "missing_seal.json")
    monkeypatch.setattr(b3_c, "PREFLIGHT_SUMMARY_PATH", tmp_path / "missing_pf.json")
    with pytest.raises(PermissionError):
        b3_r._verify_b3_seal()
