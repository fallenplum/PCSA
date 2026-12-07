"""Tests for Phase 4-3: Unified 3-Cycle Extractor Causality (Zero Initial-Window Coupling),
R3 vs R4 Structural Equivalence, Sealed Test Set, Horizon Algebraic Decomposition, and Deliverables.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phase3x.raw_meta_ir_cache import load_or_build_raw_meta_ir_cache
from scripts.phase4_0.causal_multiprefix_features import PREFIX_GRID, extract_multiprefix_raw_blocks
from scripts.phase4_3.state_prior_closure import (
    ALL_78D_NAMES,
    ARM_NAMES,
    assemble_78d_arm,
    attach_unified_3cyc_blocks,
    extract_initial_3cyc_24d,
    extract_latest_3cyc_24d,
    fit_transform_r_base,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

OUT_DIR = REPO_ROOT / "reports" / "phase4_3"
P42_DIR = REPO_ROOT / "reports" / "phase4_2"


def test_phase4_3_sealed_and_strict_window_causality() -> None:
    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    assert raw_meta["test_accessed"] is False

    tr_sp = p2b["train"]
    va_sp = p2b["val"]
    init_tr = extract_initial_3cyc_24d(tr_sp)
    init_va = extract_initial_3cyc_24d(va_sp)
    assert init_tr.shape == (578, 24) and init_va.shape == (183, 24)
    assert int(np.sum(np.all(~np.isfinite(init_tr), axis=1))) == 0
    assert int(np.sum(np.all(~np.isfinite(init_va), axis=1))) == 0

    # Tamper > 3 cycles and ALL labels -> Initial (1..3) must be bit-identical
    t_init = dict(tr_sp)
    R_i = tr_sp["R"].clone()
    R_i[:, 3:, ...] = 888.0
    Rm_i = tr_sp["R_mask"].clone()
    Rm_i[:, 3:, ...] = False
    t_init["R"] = R_i
    t_init["R_mask"] = Rm_i
    t_init["soh_target"] = torch.full_like(tr_sp["soh_target"], -99.0)
    t_init["soh_label_valid"] = torch.zeros_like(tr_sp["soh_label_valid"])
    t_init["eol_cycle_number"] = torch.full_like(tr_sp["eol_cycle_number"], 4)
    assert np.array_equal(init_tr, extract_initial_3cyc_24d(t_init), equal_nan=True)

    # For EVERY S in {10, 25, 50, 100}: tamper cycles < S-2 (including cycles 1..3!), > S, and ALL labels!
    # Latest (S-2..S) MUST remain bit-for-bit identical -> proves ZERO initial-window indirect coupling!
    for S in PREFIX_GRID:
        late_ref = extract_latest_3cyc_24d(tr_sp, S)
        assert late_ref.shape == (578, 24)
        assert int(np.sum(np.all(~np.isfinite(late_ref), axis=1))) == 0

        t_late = dict(tr_sp)
        R_l = tr_sp["R"].clone()
        Rm_l = tr_sp["R_mask"].clone()
        R_l[:, : S - 3, ...] = -555.0
        Rm_l[:, : S - 3, ...] = False
        R_l[:, S:, ...] = 777.0
        Rm_l[:, S:, ...] = False
        t_late["R"] = R_l
        t_late["R_mask"] = Rm_l
        t_late["soh_target"] = torch.full_like(tr_sp["soh_target"], -12.0)
        t_late["soh_label_valid"] = torch.zeros_like(tr_sp["soh_label_valid"])
        t_late["eol_cycle_number"] = torch.full_like(tr_sp["eol_cycle_number"], 2)
        assert np.array_equal(late_ref, extract_latest_3cyc_24d(t_late, S), equal_nan=True)


def test_phase4_3_r3_vs_r4_structural_and_scaling_equivalence() -> None:
    assert len(ALL_78D_NAMES) == 78
    for nm in ALL_78D_NAMES[30:]:
        for bad in ("_dpk_", "l2_shift", "_delta", "_rel_change", "dv_mean", "dv_rms", "dv_std", "v_slope"):
            assert bad not in nm

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    tr_sp, va_sp = p2b["train"], p2b["val"]
    raw_tr = attach_unified_3cyc_blocks(tr_sp, {S: extract_multiprefix_raw_blocks(tr_sp, raw_meta["train"], S) for S in PREFIX_GRID})
    raw_va = attach_unified_3cyc_blocks(va_sp, {S: extract_multiprefix_raw_blocks(va_sp, raw_meta["val"], S) for S in PREFIX_GRID})
    base_b = fit_transform_r_base(raw_tr, raw_va)

    # R0, R3, R4 identical across Fixed-Column and Equal-Energy
    mats: dict = {}
    for arm in ("R0", "R3", "R4"):
        X_fc, Xv_fc = assemble_78d_arm(base_b, "Fixed-Column", arm)
        X_ee, Xv_ee = assemble_78d_arm(base_b, "Equal-Energy", arm)
        assert np.allclose(X_fc, X_ee, atol=1e-12)
        for S in PREFIX_GRID:
            assert np.allclose(Xv_fc[S], Xv_ee[S], atol=1e-12)
        mats[arm] = X_ee

    # R4 = [30d base | Init/sqrt(48) | Init/sqrt(48)]; SlotA == SlotB and matches R3's SlotA bit-for-bit!
    assert np.allclose(mats["R4"][:, 0:54], mats["R3"][:, 0:54], atol=1e-12)
    assert np.allclose(mats["R4"][:, 54:78], mats["R4"][:, 30:54], atol=1e-12)
    assert abs(float(np.mean(np.sum(mats["R3"][:, 30:78] ** 2, axis=1))) - 1.0) < 1e-6
    assert abs(float(np.mean(np.sum(mats["R4"][:, 30:78] ** 2, axis=1))) - 1.0) < 1e-6

    # R1 & R2 scaling: Equal-Energy == sqrt(2) * Fixed-Column on active cols; 0 elsewhere
    ratio = math.sqrt(48.0 / 24.0)
    for arm, act_sl, inact_sl in (("R1", slice(30, 54), slice(54, 78)), ("R2", slice(54, 78), slice(30, 54))):
        X_fc, _ = assemble_78d_arm(base_b, "Fixed-Column", arm)
        X_ee, _ = assemble_78d_arm(base_b, "Equal-Energy", arm)
        assert np.allclose(X_fc[:, :30], X_ee[:, :30], atol=1e-12)
        assert np.allclose(X_ee[:, act_sl], ratio * X_fc[:, act_sl], atol=1e-12)
        assert float(np.max(np.abs(X_fc[:, inact_sl]))) == 0.0
        assert float(np.max(np.abs(X_ee[:, inact_sl]))) == 0.0


def test_phase4_3_deliverables_and_invariants() -> None:
    expected = (
        "phase4_3_lodo_summary.csv",
        "phase4_3_paired_bootstrap.csv",
        "phase4_3_feature_energy.csv",
        "phase4_3_horizon_decomposition.csv",
        "phase4_3_cross_source_divergence.csv",
        "phase4_3_report.md",
    )
    for fname in expected:
        fp = OUT_DIR / fname
        assert fp.exists(), f"Missing deliverable: {fp}"
        assert fp.stat().st_size > 200, f"Empty deliverable: {fp}"

    # Verify Phase 4-2 historical files remain untouched & present
    assert (P42_DIR / "phase4_2_lodo_summary.csv").exists()

    with (OUT_DIR / "phase4_3_lodo_summary.csv").open("r", encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))
    lodo_rows = [r for r in sum_rows if r["scope"].startswith("LODO_")]
    assert not any(r["arm"] in ("B1", "B3") for r in lodo_rows)
    assert {r["arm"] for r in sum_rows} == set(ARM_NAMES)
    assert {r["protocol"] for r in sum_rows} == {"Fixed-Column", "Equal-Energy"}

    # Single-cluster NaN CIs check
    with (OUT_DIR / "phase4_3_paired_bootstrap.csv").open("r", encoding="utf-8") as f:
        boot_rows = list(csv.DictReader(f))
    assert any(r["comparison"] == "R3 vs R4" and r["group"] == "EXCL_STANFORD2_RWTH" for r in boot_rows)
    for scope, grp in (("LODO_578", "RWTH"), ("LODO_578", "UL_PUR"), ("VAL_183", "CALCE")):
        sub = [r for r in boot_rows if r["eval_scope"] == scope and r["group"] == grp]
        assert sub
        for r in sub:
            assert r["ci_status"] == "degenerate_single_cluster"
            assert math.isnan(float(r["ci95_rel_lo"]))
            assert math.isnan(float(r["ci95_rel_hi"]))

    # Energy invariants: R3 == R4 == 1.000 on train; inactive == 0.0
    with (OUT_DIR / "phase4_3_feature_energy.csv").open("r", encoding="utf-8") as f:
        en_rows = list(csv.DictReader(f))
    for r in en_rows:
        assert float(r["curve_inactive_energy"]) == 0.0
        if r["scope"] == "Full_Train_578" and r["arm"] in ("R3", "R4"):
            assert abs(float(r["curve_active_energy"]) - 1.0) < 1e-4

    # Horizon decomposition exactness & survivor counts at S=100
    with (OUT_DIR / "phase4_3_horizon_decomposition.csv").open("r", encoding="utf-8") as f:
        hz_rows = list(csv.DictReader(f))
    agg_rows = [r for r in hz_rows if r["row_type"] == "AGG_HORIZON"]
    assert {"h=100", "h=500", "h=1000", "ALL_FUTURE"} <= {r["horizon"] for r in agg_rows}
    for r in agg_rows:
        tot = float(r["total_chg_mse"])
        btw = float(r["between_bias_mse"])
        wth = float(r["within_demeaned_mse"])
        assert abs((btw + wth) - tot) < 1e-5
    s100_counts = {
        r["horizon"]: int(r["n_valid_cells"])
        for r in agg_rows
        if r["subset"] == "ALL_VALID_DS" and r["S"] == "100" and r["arm"] == "R0" and r["protocol"] == "Equal-Energy"
    }
    assert s100_counts["h=100"] == 566 and s100_counts["h=500"] == 337 and s100_counts["h=1000"] == 101

    # Cross-source divergence audit completeness
    with (OUT_DIR / "phase4_3_cross_source_divergence.csv").open("r", encoding="utf-8") as f:
        div_rows = list(csv.DictReader(f))
    dom_rows = [r for r in div_rows if r["section"] == "domain_summary"]
    assert len(dom_rows) == 10
    for r in dom_rows:
        assert float(r["cross_source_std_all"]) > 0.0

    # Report mandatory disclaimers & Branch 2 adjudication
    rep = (OUT_DIR / "phase4_3_report.md").read_text(encoding="utf-8")
    assert "strict physical ICA" in rep
    assert "EXCL_STANFORD2_RWTH" in rep and "sensitivity" in rep.lower()
    assert "Binary Adjudication" in rep and "R3 vs R4" in rep
