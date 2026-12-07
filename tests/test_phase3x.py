"""Unit tests for Phase 3-X Predictability Attribution Audit."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64, solve_knot_projection_multi_rhs
from scripts.phase3x.x2_prereg_check import run_x2_prereg_parity_check
from scripts.phase3x.x3_observation_probe import (
    build_masked_trajectory_gram,
    eval_knots_s100,
    extract_raw_physical_features_s100,
    fit_predict_masked_ridge,
    prepare_feature_matrix,
)
from scripts.phase3x.x4_conditional_ambiguity import X4_HORIZONS
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "reports" / "phase3x"


def test_sealed_test_set_and_caches() -> None:
    p2b = prepare_phase2b_data(device=None, include_b0=True)
    assert p2b["test_accessed"] is False
    rm = load_or_build_raw_meta_ir_cache(p2b)
    assert rm["test_accessed"] is False
    assert len(rm["train"]["file_name"]) == 578
    assert len(rm["val"]["file_name"]) == 183
    for sd in (42, 2024):
        ff = load_or_build_frozen_feats(sd, p2b)
        assert ff["test_accessed"] is False
        assert ff["val_feat"].shape == (183, 100, 131)
        assert ff["train_feat_s100"].shape == (578, 131)


def test_x1_exact_projection_identity_and_solver_match() -> None:
    M_B3 = build_b3_interp_matrix_fp64()
    assert M_B3.shape == (36, MAX_TARGET_LEN)
    rng = np.random.default_rng(7)
    true_knots = rng.normal(0.0, 0.05, size=(36, 1))
    delta = (true_knots.T @ M_B3)[0]

    # Sample arbitrary non-contiguous valid future horizon up to 1600
    h_idx = np.sort(rng.choice(1600, size=600, replace=False))
    rhs = delta[h_idx][:, None]
    _, recon = solve_knot_projection_multi_rhs(M_B3, h_idx, rhs)
    assert np.max(np.abs(recon[:, 0] - rhs[:, 0])) < 1e-10

    # Compare against direct SVD lstsq
    M_sub = M_B3[:, h_idx]
    act = M_sub.sum(axis=1) > 1e-12
    k_dir, _, _, _ = np.linalg.lstsq(M_sub[act].T, rhs, rcond=1e-12)
    recon_dir = M_sub[act].T @ k_dir
    assert np.max(np.abs(recon - recon_dir)) < 1e-10


def test_x3_strict_causality_and_zero_fake_ir() -> None:
    p2b = prepare_phase2b_data(device=None, include_b0=True)
    rm = load_or_build_raw_meta_ir_cache(p2b)
    va_orig = p2b["val"]
    base_feats = extract_raw_physical_features_s100(va_orig, rm["val"])

    # Corrupt ALL post-100 target labels and EOL flags; verify 0.0 diff in extracted S=100 features
    va_tampered = {k: (v.clone() if isinstance(v, torch.Tensor) else list(v)) for k, v in va_orig.items()}
    va_tampered["soh_target"][:, 100:] = 999.0
    va_tampered["soh_label_valid"][:, 100:] = False
    va_tampered["eol_cycle_number"] = torch.full_like(va_orig["eol_cycle_number"], 101)
    tampered_feats = extract_raw_physical_features_s100(va_tampered, rm["val"])
    np.testing.assert_allclose(base_feats["X_raw"], tampered_feats["X_raw"], equal_nan=True, rtol=0.0, atol=0.0)

    # Zero fake IR check: non-IR rows in train & val MUST be identically 0.0 on all IR non-flag cols after block norm
    tr_feats = extract_raw_physical_features_s100(p2b["train"], rm["train"])
    dummy_lat_tr = np.zeros((len(p2b["train"]["file_name"]), 4))
    dummy_lat_va = np.zeros((len(p2b["val"]["file_name"]), 4))
    _, X_raw_va_norm = prepare_feature_matrix(
        "raw_phys",
        dummy_lat_tr,
        dummy_lat_va,
        tr_feats["X_raw"],
        base_feats["X_raw"],
        tr_feats["ir_flag_index"],
        tr_feats["ir_nonflag_indices"],
    )
    no_ir_va = ~base_feats["ir_available"]
    assert np.any(no_ir_va)
    ir_sub = X_raw_va_norm[no_ir_va][:, tr_feats["ir_nonflag_indices"]]
    assert np.all(ir_sub == 0.0)


def test_x3_masked_gram_loss_and_block_balance() -> None:
    p2b = prepare_phase2b_data(device=None, include_b0=True)
    rm = load_or_build_raw_meta_ir_cache(p2b)
    ff = load_or_build_frozen_feats(42, p2b)
    M_B3 = build_b3_interp_matrix_fp64()

    sub_idx = np.arange(16)
    tr_sub = {
        "file_name": [p2b["train"]["file_name"][i] for i in sub_idx],
        "soh_target": p2b["train"]["soh_target"][sub_idx],
        "soh_label_valid": p2b["train"]["soh_label_valid"][sub_idx],
        "eol_cycle_number": p2b["train"]["eol_cycle_number"][sub_idx],
    }
    hat_sub = ff["train_hat_a_100"][sub_idx].numpy().astype(np.float64)
    gram = build_masked_trajectory_gram(tr_sub, hat_sub, M_B3)

    rng = np.random.default_rng(123)
    knots = rng.normal(0.0, 0.02, size=(16, 36))
    ev = eval_knots_s100(knots, tr_sub, hat_sub, M_B3)

    # Gram MSE identity must match explicit masked eval MSE identically
    gram_mse = float(
        (
            np.einsum("ni,nij,nj->n", knots, gram["G"], knots).sum()
            - 2.0 * (knots * gram["r"]).sum()
            + gram["c"].sum()
        )
        / gram["total_pts"]
    )
    assert abs(math.sqrt(max(gram_mse, 0.0)) - ev["overall"]["rmse"]) < 1e-10

    # Fused block scaling check: latent and raw blocks share equal unit per-feature energy / d_block
    X_raw_tr = extract_raw_physical_features_s100(p2b["train"], rm["train"])["X_raw"]
    ir_f = extract_raw_physical_features_s100(p2b["train"], rm["train"])["ir_flag_index"]
    ir_nf = extract_raw_physical_features_s100(p2b["train"], rm["train"])["ir_nonflag_indices"]
    X_lat = ff["train_feat_s100"].numpy().astype(np.float64)
    X_fus, _ = prepare_feature_matrix("fused", X_lat, X_lat[:10], X_raw_tr, X_raw_tr[:10], ir_f, ir_nf)
    d_lat = X_lat.shape[1]
    lat_energy_per_cell = float(np.mean(np.sum(X_fus[:, :d_lat] ** 2, axis=1)))
    raw_energy_per_cell = float(np.mean(np.sum(X_fus[:, d_lat:] ** 2, axis=1)))
    assert 0.8 <= lat_energy_per_cell <= 1.01
    assert 0.7 <= raw_energy_per_cell <= 1.01


def test_x2_prereg_static_anchor_and_generated_outputs() -> None:
    p2b = prepare_phase2b_data(device=None, include_b0=False)
    feats = {sd: load_or_build_frozen_feats(sd, p2b) for sd in (42, 2024)}
    res = run_x2_prereg_parity_check(p2b, feats)
    assert res["all_pass"] is True

    # Verify generated reports exist and satisfy X4 transparency + disclaimer guardrails
    required = [
        "x1_decoder_expressiveness.csv",
        "x2_prereg_parity.csv",
        "x3_ir_audit.csv",
        "x3_probe_comparison.csv",
        "x3_probe_horizons.csv",
        "x3_probe_bootstrap.csv",
        "x4_neighbor_ambiguity.csv",
        "x4_subgroup_summary.csv",
        "phase3x_attribution_audit.md",
    ]
    for fn in required:
        assert (OUT_DIR / fn).is_file(), f"Missing output artifact: {fn}"

    with (OUT_DIR / "x4_neighbor_ambiguity.csv").open("r", encoding="utf-8") as f:
        x4_rows = list(csv.DictReader(f))
    assert len(x4_rows) > 0
    pools = {r["pool"] for r in x4_rows}
    assert "train->train (same_aging_cond)" in pools
    assert "train->train (comparable_protocol)" in pools
    assert "val->train (comparable_protocol)" in pools
    for r in x4_rows:
        assert "cell_coverage_pct" in r and "n_pairs" in r
        cov = float(r["cell_coverage_pct"])
        assert 0.0 <= cov <= 100.0

    md_text = (OUT_DIR / "phase3x_attribution_audit.md").read_text(encoding="utf-8")
    assert "不得声称为严格物理不可约误差下界" in md_text
    assert "detach" in md_text
    assert "test_accessed = False" in md_text
