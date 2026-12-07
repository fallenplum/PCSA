"""Unit and anti-leakage verification suite for Phase 3-X3M-R."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import PREFIX_LEN
from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
from scripts.phase3x.x3_observation_probe import extract_raw_physical_features_s100
from scripts.phase3x.x3m_meta_attribution import build_raw_dyn_indices
from scripts.phase3x.x3mr_independent_physical_baseline import (
    OUT_DIR,
    assemble_invariant_physical_features,
    compute_causal_physical_anchors_s100,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

_DATA_CACHE = None
_RAW_META_CACHE = None


def _get_cpu_data():
    global _DATA_CACHE, _RAW_META_CACHE
    if _DATA_CACHE is None:
        _DATA_CACHE = prepare_phase2b_data(device=None, include_b0=False)
        _RAW_META_CACHE = load_or_build_raw_meta_ir_cache(_DATA_CACHE)
    return _DATA_CACHE, _RAW_META_CACHE


def test_test_split_remains_sealed() -> None:
    p2b, raw_meta = _get_cpu_data()
    assert p2b["test_accessed"] is False
    assert raw_meta["test_accessed"] is False
    for sd in (42, 2024):
        fb = load_or_build_frozen_feats(sd, p2b)
        assert fb["test_accessed"] is False


def test_causal_anchor_and_raw_features_future_tamper_invariance() -> None:
    """Tampering soh_target/soh_label_valid everywhere and all inputs at cycle > 100 yields zero diff."""
    p2b, raw_meta = _get_cpu_data()
    va = p2b["val"]
    anc_clean = compute_causal_physical_anchors_s100(va)
    raw_clean = extract_raw_physical_features_s100(va, raw_meta["val"])

    # Corrupt future observations (c > 100) AND ALL ground-truth labels
    va_tampered = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in va.items()}
    va_tampered["qd_slot"][:, PREFIX_LEN:] = 9.99
    va_tampered["R"][:, PREFIX_LEN:] = -7.77
    va_tampered["R_mask"][:, PREFIX_LEN:] = False
    va_tampered["b0_ce_ee"][:, PREFIX_LEN:] = 123.0
    va_tampered["b0_mask"][:, PREFIX_LEN:] = False
    va_tampered["soh_target"][:, :] = -999.0
    va_tampered["soh_label_valid"][:, :] = False
    va_tampered["eol_cycle_number"][:] = 101

    anc_tampered = compute_causal_physical_anchors_s100(va_tampered)
    raw_tampered = extract_raw_physical_features_s100(va_tampered, raw_meta["val"])

    assert np.array_equal(anc_clean["a_100"], anc_tampered["a_100"])
    assert np.array_equal(anc_clean["a_med5"], anc_tampered["a_med5"])
    assert np.array_equal(raw_clean["X_raw"], raw_tampered["X_raw"], equal_nan=True)
    # Also confirm 100% c=100 coverage on val (so zero anchor lag for P0/P1/P2)
    assert bool(np.all(anc_clean["last_valid_cycle"] == PREFIX_LEN))
    assert bool(np.all(anc_clean["n_valid_96_100"] == 5))


def test_invariant_shared_column_scaling_and_zero_fake_ir() -> None:
    """Adding/removing Raw_dyn or IR MUST NOT change normalization scales of shared feature columns."""
    p2b, raw_meta = _get_cpu_data()
    tr, va = p2b["train"], p2b["val"]
    anc_tr = compute_causal_physical_anchors_s100(tr)
    anc_va = compute_causal_physical_anchors_s100(va)
    raw_tr = extract_raw_physical_features_s100(tr, raw_meta["train"])
    raw_va = extract_raw_physical_features_s100(va, raw_meta["val"])
    dyn_spec = build_raw_dyn_indices(raw_tr["feature_names"], raw_tr["ir_flag_index"], raw_tr["ir_nonflag_indices"])

    ir_idx_all = [raw_tr["ir_flag_index"]] + list(raw_tr["ir_nonflag_indices"])
    X_tr, X_va = assemble_invariant_physical_features(
        tr["static_meta"].numpy().astype(np.float64),
        va["static_meta"].numpy().astype(np.float64),
        anc_tr["a_100"],
        anc_va["a_100"],
        anc_tr["a_med5"],
        anc_va["a_med5"],
        raw_tr["X_raw"][:, dyn_spec["dyn_core_idx"]],
        raw_va["X_raw"][:, dyn_spec["dyn_core_idx"]],
        raw_tr["X_raw"][:, ir_idx_all],
        raw_va["X_raw"][:, ir_idx_all],
    )

    assert X_tr["P0"].shape[1] == 5
    assert X_tr["P2"].shape[1] == 91
    assert X_tr["P1"].shape[1] == 97
    assert X_tr["P1-Smooth"].shape[1] == 97

    for ddict in (X_tr, X_va):
        assert np.array_equal(ddict["P1"][:, :5], ddict["P0"])
        assert np.array_equal(ddict["P2"], ddict["P1"][:, :91])
        assert np.array_equal(ddict["P1-Smooth"][:, 5:], ddict["P1"][:, 5:])
        assert np.array_equal(ddict["P1-Smooth"][:, :4], ddict["P1"][:, :4])

    # Zero fake IR values when ir_available == False (5 non-flag IR cols are cols 92..97 in P1)
    assert np.all(X_tr["P1"][~raw_tr["ir_available"], 92:97] == 0.0)
    assert np.all(X_va["P1"][~raw_va["ir_available"], 92:97] == 0.0)


def test_deliverables_and_report_integrity() -> None:
    """Verify generated CSV/Markdown deliverables, frozen parity, CALCE NaN guardrails, and Ridge appendix."""
    arm_csv = OUT_DIR / "x3mr_arm_summary.csv"
    hd_csv = OUT_DIR / "x3mr_horizon_dataset.csv"
    boot_csv = OUT_DIR / "x3mr_paired_bootstrap.csv"
    md_path = OUT_DIR / "phase3x_independent_physical_baseline.md"
    for p in (arm_csv, hd_csv, boot_csv, md_path):
        assert p.exists(), f"Missing deliverable {p}"

    with arm_csv.open("r", encoding="utf-8") as f:
        arm_rows = list(csv.DictReader(f))
    lookup = {(r["probe"], r["arm"], r["seed"]): r for r in arm_rows}

    for sd_lbl in ("42", "2024", "mean"):
        for arm in ("P0", "P1", "P1-Smooth", "P2", "M1", "M2-NoText"):
            row = lookup[("ShallowMLP_pt", arm, sd_lbl)]
            assert math.isfinite(float(row["val_point_mape_pct"]))
            assert math.isfinite(float(row["val_cell_chg_mse"]))
        assert float(lookup[("ShallowMLP_pt", "P0", sd_lbl)]["val_anchor_mse"]) == 0.0
        assert float(lookup[("ShallowMLP_pt", "P1", sd_lbl)]["val_anchor_mse"]) == 0.0
        assert float(lookup[("ShallowMLP_pt", "P2", sd_lbl)]["val_anchor_mse"]) == 0.0
        assert float(lookup[("ShallowMLP_pt", "P1-Smooth", sd_lbl)]["val_anchor_mse"]) > 0.0

    # Frozen reference parity against x3m_arm_summary.csv
    x3m_csv = OUT_DIR / "x3m_arm_summary.csv"
    if x3m_csv.exists():
        with x3m_csv.open("r", encoding="utf-8") as f:
            x3m_lookup = {(r["probe"], r["arm"], r["seed"]): r for r in csv.DictReader(f)}
        for ptag, arm in (("ShallowMLP_pt", "M2-NoText"), ("ShallowMLP_pt", "M1"), ("Ref_Dec", "B1_S100"), ("Ref_Dec", "B3_S100")):
            assert float(lookup[(ptag, arm, "mean")]["val_point_mape_pct"]) == pytest.approx(
                float(x3m_lookup[(ptag, arm, "mean")]["val_point_mape_pct"]), abs=1e-4
            )
            assert float(lookup[(ptag, arm, "mean")]["val_cell_chg_mse"]) == pytest.approx(
                float(x3m_lookup[(ptag, arm, "mean")]["val_cell_chg_mse"]), abs=1e-6
            )

    # CALCE single-cluster NaN handling in bootstrap
    with boot_csv.open("r", encoding="utf-8") as f:
        boot_rows = list(csv.DictReader(f))
    calce_rows = [r for r in boot_rows if r["group"] == "CALCE"]
    assert len(calce_rows) > 0
    for r in calce_rows:
        assert int(r["n_clusters"]) == 1
        assert r["ci_status"] == "degenerate_single_cluster"
        assert math.isnan(float(r["ci95_rel_lo"]))
        assert math.isnan(float(r["ci95_rel_hi"]))

    md_text = md_path.read_text(encoding="utf-8")
    for token in ("P0", "P1", "P1-Smooth", "P2", "M2-NoText", "M1", "B1_S100", "B3_S100", "Ridge_fixed_pt", "Ridge_cv_pt", "M2_vs_M0", "M3_vs_M2", "H1", "H4"):
        assert token in md_text, f"Expected section/token {token!r} missing from report markdown"
