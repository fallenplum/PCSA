"""Unit tests for Phase 3-X3M Metadata Confounding Attribution."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
from scripts.phase3x.x3_observation_probe import extract_raw_physical_features_s100
from scripts.phase3x.x3m_meta_attribution import (
    ALL_X3M_ARMS,
    CORE_ARMS,
    DUPLICATE_STATIC_OR_ANCHOR_COLS,
    assemble_arm_features,
    build_raw_dyn_indices,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "reports" / "phase3x"


def test_x3m_feature_isolation_energy_and_zero_fake_ir() -> None:
    p2b = prepare_phase2b_data(device=None, include_b0=True)
    assert p2b["test_accessed"] is False
    rm = load_or_build_raw_meta_ir_cache(p2b)
    assert rm["test_accessed"] is False
    ff = load_or_build_frozen_feats(42, p2b)
    assert ff["test_accessed"] is False

    raw_tr = extract_raw_physical_features_s100(p2b["train"], rm["train"])
    raw_va = extract_raw_physical_features_s100(p2b["val"], rm["val"])
    dyn = build_raw_dyn_indices(raw_tr["feature_names"], raw_tr["ir_flag_index"], raw_tr["ir_nonflag_indices"])

    assert len(dyn["dyn_idx"]) == 92
    assert len(dyn["dyn_core_idx"]) == 86
    assert DUPLICATE_STATIC_OR_ANCHOR_COLS.isdisjoint(set(dyn["dyn_names"]))

    tr_lat = ff["train_feat_s100"].numpy().astype(np.float64)
    va_lat = ff["val_feat"][:, 99, :].numpy().astype(np.float64)
    blocks_tr = {
        "common": np.column_stack([p2b["train"]["static_meta"].numpy().astype(np.float64), ff["train_hat_a_100"].numpy().astype(np.float64), tr_lat[:, 128]]),
        "meta": tr_lat[:, 64:128],
        "z": tr_lat[:, 0:64],
        "raw_dyn": raw_tr["X_raw"][:, dyn["dyn_idx"]],
        "raw_dyn_noIR": raw_tr["X_raw"][:, dyn["dyn_core_idx"]],
    }
    blocks_va = {
        "common": np.column_stack([p2b["val"]["static_meta"].numpy().astype(np.float64), ff["val_hat_a_S"][:, 99].numpy().astype(np.float64), va_lat[:, 128]]),
        "meta": va_lat[:, 64:128],
        "z": va_lat[:, 0:64],
        "raw_dyn": raw_va["X_raw"][:, dyn["dyn_idx"]],
        "raw_dyn_noIR": raw_va["X_raw"][:, dyn["dyn_core_idx"]],
    }

    expected_dims = {
        "M0": 70, "M1": 134, "M2": 162, "M3": 226,
        "M2-NoText": 98, "M2_noIR": 156, "M2-NoText_noIR": 92,
    }
    for arm in ALL_X3M_ARMS:
        Xt, Xe = assemble_arm_features(arm, blocks_tr, blocks_va, dyn["dyn_ir_flag"], dyn["dyn_ir_nonflag"])
        assert Xt.shape == (578, expected_dims[arm])
        assert Xe.shape == (183, expected_dims[arm])
        mean_norm_sq = float(np.mean(np.sum(Xt * Xt, axis=1)))
        assert 0.80 <= mean_norm_sq <= 1.05

    # Verify M2-NoText strictly excludes meta_emb and zeros non-MATR IR columns
    _, Xe_nt = assemble_arm_features("M2-NoText", blocks_tr, blocks_va, dyn["dyn_ir_flag"], dyn["dyn_ir_nonflag"])
    no_ir_va = ~raw_va["ir_available"]
    assert np.any(no_ir_va)
    ir_cols_in_nt = [6 + j for j in dyn["dyn_ir_nonflag"]]
    assert np.all(Xe_nt[no_ir_va][:, ir_cols_in_nt] == 0.0)


def test_x3m_outputs_audit_and_guardrails() -> None:
    required = (
        "x3m_qwen3_prompt_audit.csv",
        "x3m_arm_summary.csv",
        "x3m_horizon_dataset.csv",
        "x3m_paired_bootstrap.csv",
        "phase3x_meta_attribution.md",
    )
    for fn in required:
        assert (OUT_DIR / fn).is_file(), f"Missing X3M deliverable: {fn}"

    with (OUT_DIR / "x3m_paired_bootstrap.csv").open("r", encoding="utf-8") as f:
        brows = list(csv.DictReader(f))
    probes = {r["probe"] for r in brows}
    assert {"ShallowMLP_pt", "Ridge_fixed_pt", "Ridge_cv_pt"}.issubset(probes)
    calce_rows = [r for r in brows if r["group"] == "CALCE"]
    assert len(calce_rows) > 0
    for r in calce_rows:
        assert r["ci_status"] == "degenerate_single_cluster"
        assert r["ci95_rel_lo"].lower() == "nan"

    md = (OUT_DIR / "phase3x_meta_attribution.md").read_text(encoding="utf-8")
    for kw in ("test_accessed = False", "RWTH", "1.85", "M2-NoText", "Ridge", "ShallowMLP", "点等权", "非独立"):
        assert kw in md, f"Missing required clause in report: {kw}"
