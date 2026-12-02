from __future__ import annotations

import math
from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

from scripts.eo_ddssm_final_validation import p3_data, p3_diagnosis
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


def test_p3_diagnosis_effective_rank_and_corr():
    rng = np.random.default_rng(2024)
    base = rng.normal(size=(200, 1))
    collinear = np.concatenate([base * (i + 1) for i in range(5)], axis=1)
    c_stats = p3_diagnosis.compute_effective_rank_and_corr(collinear)
    assert c_stats["eff_rank_entropy"] == pytest.approx(1.0, abs=1e-6)
    assert c_stats["var_pc1"] == pytest.approx(1.0, abs=1e-6)
    assert c_stats["pairs_gt_099"] == 10

    ortho = np.eye(5, dtype=np.float64)
    ortho = np.vstack([ortho, -ortho])
    o_stats = p3_diagnosis.compute_effective_rank_and_corr(ortho)
    assert o_stats["eff_rank_entropy"] == pytest.approx(5.0, abs=1e-6)
    assert o_stats["mean_abs_offdiag_corr"] == pytest.approx(0.0, abs=1e-6)


def test_p3_diagnosis_ols_slope_and_sigmoid_saturation():
    cycles = np.array([100.0, 600.0, 1100.0], dtype=np.float64)
    values = 1.0 - 0.25 * (cycles / 1000.0)
    assert p3_diagnosis.ols_slope_per_1000(cycles, values) == pytest.approx(-0.25, abs=1e-9)
    assert math.isnan(p3_diagnosis.ols_slope_per_1000(cycles[:1], values[:1]))

    lo, hi, tot = p3_diagnosis.sigmoid_saturation_rates(np.array([0.01, 0.2, 0.5, 0.99]))
    assert lo == pytest.approx(0.25)
    assert hi == pytest.approx(0.25)
    assert tot == pytest.approx(0.50)


def test_p3_diagnosis_support_count_reconciliation():
    score_mask = np.zeros((2, 5000), dtype=bool)
    # Cell 0: dense points in [3187..3196] (0-based -> 1-based 3188..3197) AND >3197 plus sparse coords
    score_mask[0, 3187:3192] = True
    score_mask[0, 3225] = True  # 1-based 3226
    # Cell 1: dense point strictly past 3197, non-query coord 3205
    score_mask[1, 3204] = True
    # Add an ignored pre-cutoff point (<100) and zero target encoded -> native=0.8 > 0.01
    score_mask[0, 50] = True
    target_encoded = np.zeros((2, 5000), dtype=np.float32)
    query_records = np.array([150, 3187, 3226, 4000], dtype=np.int64)

    res = p3_diagnosis.compute_support_count_reconciliation(
        score_mask=score_mask,
        target_encoded=target_encoded,
        query_records=query_records,
        max_supported_sparse=3187,
        max_dense_score=3197,
    )
    assert res == {
        "dense_cells_past_sparse_boundary": 2,
        "dense_points_past_sparse_boundary": 7,
        "dense_cells_past_dense_boundary": 2,
        "dense_points_past_dense_boundary": 2,
        "true_sparse_query_coords_past_boundary": 2,
        "true_sparse_cells_past_sparse_boundary": 1,
        "true_sparse_points_past_sparse_boundary": 1,
    }
