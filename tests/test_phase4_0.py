"""Unit, anti-leakage, causal invariants, and deliverable audit suite for Phase 4-0."""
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

from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
from scripts.phase4_0.causal_multiprefix_features import (
    ALL_ARMS,
    CURVE_EFF_NAMES,
    LEARNED_ARMS,
    PREFIX_GRID,
    SOH_DYN_NAMES,
    _extract_branch_features_causal,
    _safe_quad_terms_fullrank,
    extract_multiprefix_raw_blocks,
    fit_transform_multiprefix_blocks,
    predict_linear_baseline_delta,
)
from scripts.phase4_0.run_phase4_0 import OUT_DIR
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

_DATA_CACHE = None
_RAW_META_CACHE = None


def _get_data():
    global _DATA_CACHE, _RAW_META_CACHE
    if _DATA_CACHE is None:
        _DATA_CACHE = prepare_phase2b_data(device=None, include_b0=False)
        _RAW_META_CACHE = load_or_build_raw_meta_ir_cache(_DATA_CACHE)
    return _DATA_CACHE, _RAW_META_CACHE


def test_test_split_sealed() -> None:
    p2b, raw_meta = _get_data()
    assert p2b["test_accessed"] is False
    assert raw_meta["test_accessed"] is False
    for sd in (42, 2024):
        fb = load_or_build_frozen_feats(sd, p2b)
        assert fb["test_accessed"] is False


def test_future_tamper_invariance_all_prefixes() -> None:
    """Corrupting cycles > S and overwriting soh_target/soh_label_valid/eol gives bit-identical features & Linear preds."""
    p2b, raw_meta = _get_data()
    va = p2b["val"]
    rm_va = raw_meta["val"]

    for S in PREFIX_GRID:
        clean_blk = extract_multiprefix_raw_blocks(va, rm_va, S)
        clean_lin_d, clean_lin_a = predict_linear_baseline_delta(va, S)

        va_tam = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in va.items()}
        rm_tam = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in rm_va.items()}
        va_tam["qd_slot"][:, S:] = 9.99
        va_tam["R"][:, S:] = -8.88
        va_tam["R_mask"][:, S:] = False
        va_tam["b0_ce_ee"][:, S:] = 55.0
        va_tam["b0_mask"][:, S:] = False
        rm_tam["ir_slot_100"][:, S:] = 0.99
        rm_tam["ir_valid_mask_100"][:, S:] = True
        va_tam["soh_target"][:, :] = -999.0
        va_tam["soh_label_valid"][:, :] = False
        va_tam["eol_cycle_number"][:] = S + 1

        tam_blk = extract_multiprefix_raw_blocks(va_tam, rm_tam, S)
        tam_lin_d, tam_lin_a = predict_linear_baseline_delta(va_tam, S)

        for key in ("common_anchor", "static", "soh_dyn", "curve_eff", "ir", "a_S"):
            assert np.array_equal(clean_blk[key], tam_blk[key], equal_nan=True), f"Leakage at S={S}, block={key}"
        assert np.array_equal(clean_lin_a, tam_lin_a)
        assert np.array_equal(clean_lin_d, tam_lin_d)


def test_invariant_shared_column_scaling_and_zero_fake_ir() -> None:
    """Block normalization stays bit-identical across arms and produces exact 0.0 when IR is absent (incl. MATR LODO)."""
    p2b, raw_meta = _get_data()
    raw_tr = {S: extract_multiprefix_raw_blocks(p2b["train"], raw_meta["train"], S) for S in PREFIX_GRID}
    raw_va = {S: extract_multiprefix_raw_blocks(p2b["val"], raw_meta["val"], S) for S in PREFIX_GRID}

    X_tr, X_va = fit_transform_multiprefix_blocks(raw_tr, raw_va)
    for ddict in [X_tr] + [{a: X_va[a][S] for a in LEARNED_ARMS} for S in PREFIX_GRID]:
        assert np.array_equal(ddict["P1"][:, :8], ddict["P0"])
        assert np.array_equal(ddict["P1"][:, :30], ddict["P-SOH"])
        assert np.array_equal(ddict["P1"][:, :94], ddict["P2"])
        assert np.array_equal(ddict["P2-NoStatic"][:, :4], ddict["P2"][:, :4])
        assert np.array_equal(ddict["P2-NoStatic"][:, 4:], ddict["P2"][:, 8:94])
        for arm in LEARNED_ARMS:
            assert np.all(np.isfinite(ddict[arm])), f"Non-finite values in scaled arm {arm}"

    # Non-IR val cells have exact 0.0 in the 5 non-flag IR columns
    for S in PREFIX_GRID:
        non_ir = ~raw_va[S]["ir_available"]
        assert np.all(X_va["P1"][S][non_ir, 95:100] == 0.0)

    # MATR held out in LODO -> zero IR cells in training fold -> all 6 IR cols exact 0.0
    ds_tr = np.asarray(p2b["train"]["dataset"])
    tr_idx = np.where(ds_tr != "MATR")[0]
    ev_idx = np.where(ds_tr == "MATR")[0]
    X_m_tr, X_m_ev = fit_transform_multiprefix_blocks(raw_tr, raw_tr, tr_idx=tr_idx, ev_idx=ev_idx)
    assert np.all(X_m_tr["P1"][:, 94:100] == 0.0)
    for S in PREFIX_GRID:
        assert np.all(X_m_ev["P1"][S][:, 94:100] == 0.0)
        assert np.array_equal(X_m_ev["P1"][S][:, :94], X_m_ev["P2"][S])


def test_linear_baseline_window_and_fallbacks() -> None:
    """Verify trailing-50% OLS slope, full-prefix fallback (<3 pts in tail), flat fallback (<2 pts), and EOL invariance."""
    n = 3
    S = 10
    qd = torch.full((n, 100), float("nan"), dtype=torch.float32)
    # Cell 0: full 1..10, slope changes from 0.0 in cycles 1..5 to -0.01 per cycle in cycles 6..10
    qd[0, :5] = 1.0
    for c in range(6, 11):
        qd[0, c - 1] = 1.0 - 0.01 * (c - 5)
    # Cell 1: only 2 obs in trailing 50% (cycles 6, 10) + 1 obs in cycle 1 -> falls back to all [1, 6, 10]
    qd[1, 0] = 1.0
    qd[1, 5] = 0.995
    qd[1, 9] = 0.991
    # Cell 2: only 1 valid obs total (cycle 10) -> flat prediction (slope = 0.0)
    qd[2, 9] = 0.98

    sp = {"qd_slot": qd, "eol_cycle_number": torch.tensor([200, 300, 400])}
    d1, a1 = predict_linear_baseline_delta(sp, S)
    assert a1[0] == pytest.approx(0.95, abs=1e-6)
    assert d1[0, 0] == pytest.approx(-0.01, abs=1e-6)   # trailing 50% slope ONLY!
    assert d1[0, 99] == pytest.approx(-1.00, abs=1e-5)

    # Cell 1 fallback OLS slope on (1, 6, 10) -> y = (1.0, 0.995, 0.991)
    x_c1 = np.array([1.0, 6.0, 10.0])
    y_c1 = np.array([1.0, 0.995, 0.991])
    k_c1 = float(np.dot(x_c1 - x_c1.mean(), y_c1 - y_c1.mean()) / np.dot(x_c1 - x_c1.mean(), x_c1 - x_c1.mean()))
    assert d1[1, 0] == pytest.approx(k_c1, abs=1e-7)

    # Cell 2 flat
    assert a1[2] == pytest.approx(0.98, abs=1e-6)
    assert np.all(d1[2] == 0.0)

    # Invariant to eol_cycle_number
    sp2 = {"qd_slot": qd.clone(), "eol_cycle_number": torch.tensor([11, 11, 11])}
    d2, a2 = predict_linear_baseline_delta(sp2, S)
    assert np.array_equal(d1, d2)
    assert np.array_equal(a1, a2)


def test_no_overlap_missing_nan_fullrank_quad_and_time_scale() -> None:
    """Missing early 20% window yields NaN (no overlap fallback); <5 pts or rank-deficient quad yields NaN; consistent time unit."""
    # Missing early window [0:2] at S=10 -> must give NaN for all dv_* and dqv_ica!
    v_seq = np.full((10, 101), 3.6, dtype=np.float64)
    vm_seq = np.zeros((10, 101), dtype=bool)
    vm_seq[8:10, :] = True  # ONLY late 20% present
    feats = _extract_branch_features_causal(v_seq, vm_seq, S=10)
    assert len(feats) == 28
    # Late features present (indices 0..6, 15..16), early-late shift & ICA must be NaN (indices 7..13, 17..27)
    assert np.isfinite(feats[0])
    assert all(math.isnan(feats[idx]) for idx in range(7, 14))
    assert all(math.isnan(feats[idx]) for idx in range(17, 28))

    # Quadratic rank deficiency & consistent per-100-cycle rescaling
    a1_bad, a2_bad = _safe_quad_terms_fullrank(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 0.99, 0.98, 0.97]), S=10)
    assert math.isnan(a1_bad) and math.isnan(a2_bad)
    c_10 = np.arange(1.0, 11.0)
    y_quad = 1.0 - 0.1 * ((c_10 - 10.0) / 100.0) + 0.05 * (((c_10 - 10.0) / 100.0) ** 2)
    a1_10, a2_10 = _safe_quad_terms_fullrank(c_10, y_quad, S=10)
    assert a1_10 == pytest.approx(-0.1, abs=1e-10)
    assert a2_10 == pytest.approx(0.05, abs=1e-9)


def test_deliverables_schema_na_and_lodo_guardrails() -> None:
    """Check all 6 deliverables exist, B1/B3 excluded from LODO, empty horizons stay NaN, CALCE/RWTH/UL_PUR CIs are NaN."""
    files = [
        "phase4_0_report.md",
        "phase4_0_feature_validity.csv",
        "phase4_0_lodo_summary.csv",
        "phase4_0_static_ood.csv",
        "phase4_0_dataset_prefix_horizon.csv",
        "phase4_0_paired_bootstrap.csv",
    ]
    for fn in files:
        assert (OUT_DIR / fn).exists(), f"Missing deliverable {fn}"

    with (OUT_DIR / "phase4_0_lodo_summary.csv").open("r", encoding="utf-8") as f:
        lodo_rows = list(csv.DictReader(f))
    lodo_arms = {r["arm"] for r in lodo_rows}
    assert lodo_arms == set(ALL_ARMS)
    assert "B1" not in lodo_arms and "B3" not in lodo_arms

    with (OUT_DIR / "phase4_0_dataset_prefix_horizon.csv").open("r", encoding="utf-8") as f:
        dph_rows = list(csv.DictReader(f))
    for ds_empty in ("Tongji", "SNL"):
        empty_h34 = [r for r in dph_rows if r["dataset"] == ds_empty and r["horizon"] in ("H3", "H4")]
        assert len(empty_h34) > 0
        for r in empty_h34:
            assert int(r["n_valid_cells"]) == 0
            assert math.isnan(float(r["cell_chg_mse"]))
            assert math.isnan(float(r["point_mape_pct"]))

    with (OUT_DIR / "phase4_0_paired_bootstrap.csv").open("r", encoding="utf-8") as f:
        boot_rows = list(csv.DictReader(f))
    single_cluster_targets = (("Val_183", "CALCE"), ("LODO_578", "RWTH"), ("LODO_578", "UL_PUR"))
    for scope, single_ds in single_cluster_targets:
        sub = [r for r in boot_rows if r["eval_scope"] == scope and r["group"] == single_ds]
        assert len(sub) > 0
        for r in sub:
            assert int(r["n_clusters"]) == 1
            assert r["ci_status"] == "degenerate_single_cluster"
            assert math.isnan(float(r["ci95_rel_lo"]))
            assert math.isnan(float(r["ci95_rel_hi"]))

    md_text = (OUT_DIR / "phase4_0_report.md").read_text(encoding="utf-8")
    for tok in ("COMMON_H14_EQUAL_DS", "Tongji", "HUST", "Phase 3-X3M-R", "P2_vs_P2-NoStatic", "P2-NoStatic_vs_Linear"):
        assert tok in md_text
