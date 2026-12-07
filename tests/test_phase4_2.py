"""Tests for Phase 4-2: Causality of Cycles 1..3 Extraction, 78-Dim Dual-Scaling,
No Group B / Relative Diffs, Sealed Test Set, Single-Cluster CIs, and Deliverables.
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
from scripts.phase4_2.initial_vs_latest import (
    ALL_78D_NAMES,
    ARM_CURVE_MASK_IDX,
    ARM_NAMES,
    INIT_VOLT_ICA_NAMES,
    LATEST_VOLT_ICA_NAMES,
    apply_78d_mask_protocol,
    attach_initial_and_latest_blocks,
    extract_initial_volt_ica_24d,
    fit_transform_78d_base,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

OUT_DIR = Path(__file__).resolve().parents[1] / "reports" / "phase4_2"


def test_phase4_2_sealed_and_future_tamper_invariance() -> None:
    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    assert raw_meta["test_accessed"] is False

    tr_sp = p2b["train"]
    va_sp = p2b["val"]
    init_tr = extract_initial_volt_ica_24d(tr_sp)
    init_va = extract_initial_volt_ica_24d(va_sp)

    assert init_tr.shape == (578, 24)
    assert init_va.shape == (183, 24)
    # 0% all-NaN rows
    assert int(np.sum(np.all(~np.isfinite(init_tr), axis=1))) == 0
    assert int(np.sum(np.all(~np.isfinite(init_va), axis=1))) == 0

    # Tamper with ALL cycles > 3 and ALL labels on a shallow copy of tr_sp
    tampered = dict(tr_sp)
    R_t = tr_sp["R"].clone()
    R_t[:, 3:, ...] = 999.0
    Rm_t = tr_sp["R_mask"].clone()
    Rm_t[:, 3:, ...] = False
    tampered["R"] = R_t
    tampered["R_mask"] = Rm_t
    tampered["soh_target"] = torch.full_like(tr_sp["soh_target"], -77.0)
    tampered["soh_label_valid"] = torch.zeros_like(tr_sp["soh_label_valid"])
    tampered["eol_cycle_number"] = torch.full_like(tr_sp["eol_cycle_number"], 5)

    init_tampered = extract_initial_volt_ica_24d(tampered)
    assert np.array_equal(init_tr, init_tampered, equal_nan=True)


def test_phase4_2_78d_masks_and_dual_scaling_invariants() -> None:
    # Verify zero forbidden Group B or diff/ratio names in 78d schema
    assert len(ALL_78D_NAMES) == 78
    assert len(INIT_VOLT_ICA_NAMES) == 24
    assert len(LATEST_VOLT_ICA_NAMES) == 24
    for nm in INIT_VOLT_ICA_NAMES + LATEST_VOLT_ICA_NAMES:
        for bad in ("_dpk_", "l2_shift", "_delta", "_rel_change", "dv_mean", "dv_rms", "dv_std", "v_slope"):
            assert bad not in nm

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    tr_sp, va_sp = p2b["train"], p2b["val"]
    raw_tr_base = {S: extract_multiprefix_raw_blocks(tr_sp, raw_meta["train"], S) for S in PREFIX_GRID}
    raw_va_base = {S: extract_multiprefix_raw_blocks(va_sp, raw_meta["val"], S) for S in PREFIX_GRID}
    init_tr = extract_initial_volt_ica_24d(tr_sp)
    init_va = extract_initial_volt_ica_24d(va_sp)
    raw_tr_by_S = attach_initial_and_latest_blocks(raw_tr_base, init_tr)
    raw_va_by_S = attach_initial_and_latest_blocks(raw_va_base, init_va)

    # Check V1-Initial identical across S=10,25,50,100
    for S in PREFIX_GRID[1:]:
        assert np.array_equal(raw_tr_by_S[S]["init_volt_ica"], raw_tr_by_S[10]["init_volt_ica"], equal_nan=True)

    base_tr, base_va, _ = fit_transform_78d_base(raw_tr_by_S, raw_va_by_S)
    assert base_tr.shape[1] == 78

    # V0 & V3 identical across Fixed-Column and Equal-Energy
    for arm in ("V0", "V3-Initial+Latest"):
        X_fc, Xv_fc = apply_78d_mask_protocol(base_tr, base_va, "Fixed-Column", arm)
        X_ee, Xv_ee = apply_78d_mask_protocol(base_tr, base_va, "Equal-Energy", arm)
        assert np.allclose(X_fc, X_ee, atol=1e-12)
        for S in PREFIX_GRID:
            assert np.allclose(Xv_fc[S], Xv_ee[S], atol=1e-12)

    # V1-Initial & V2-Latest: Equal-Energy = sqrt(48/24) = sqrt(2) * Fixed-Column on active cols; 0 elsewhere
    ratio = math.sqrt(48.0 / 24.0)
    for arm in ("V1-Initial", "V2-Latest"):
        X_fc, _ = apply_78d_mask_protocol(base_tr, base_va, "Fixed-Column", arm)
        X_ee, _ = apply_78d_mask_protocol(base_tr, base_va, "Equal-Energy", arm)
        assert np.allclose(X_fc[:, :30], X_ee[:, :30], atol=1e-12)
        act_cols = [30 + j for j in ARM_CURVE_MASK_IDX[arm]]
        inact_cols = [30 + j for j in range(48) if j not in ARM_CURVE_MASK_IDX[arm]]
        assert np.allclose(X_ee[:, act_cols], ratio * X_fc[:, act_cols], atol=1e-12)
        assert float(np.max(np.abs(X_fc[:, inact_cols]))) == 0.0
        assert float(np.max(np.abs(X_ee[:, inact_cols]))) == 0.0


def test_phase4_2_deliverables_and_invariants() -> None:
    expected = (
        "phase4_2_lodo_summary.csv",
        "phase4_2_paired_bootstrap.csv",
        "phase4_2_feature_energy.csv",
        "phase4_2_dataset_id_probe.csv",
        "phase4_2_calce_tongji_audit.csv",
        "phase4_2_report.md",
    )
    for fname in expected:
        fp = OUT_DIR / fname
        assert fp.exists(), f"Missing deliverable: {fp}"
        assert fp.stat().st_size > 200, f"Empty deliverable: {fp}"

    with (OUT_DIR / "phase4_2_lodo_summary.csv").open("r", encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))
    lodo_rows = [r for r in sum_rows if r["scope"].startswith("LODO_")]
    assert not any(r["arm"] in ("B1", "B3") for r in lodo_rows), "B1/B3 forbidden in LODO!"
    assert {r["protocol"] for r in sum_rows} == {"Fixed-Column", "Equal-Energy"}
    assert {r["arm"] for r in sum_rows} == set(ARM_NAMES)
    assert {"ALL_578", "MACRO_10_DS", "EXCL_STANFORD2_RWTH", "MACRO_8_EXCL_STANFORD2_RWTH"} <= {
        r["target_dataset"] for r in lodo_rows
    }
    lodo_ds = {r["target_dataset"] for r in lodo_rows if r["scope"] == "LODO_DS"}
    assert len(lodo_ds) == 10
    for r in sum_rows:
        for k in ("point_mape_pct", "cell_mape_pct", "point_chg_mse", "cell_chg_mse"):
            assert math.isfinite(float(r[k])), f"Non-finite metric in {r}"

    # Single-cluster CIs must be NaN with degenerate_single_cluster
    with (OUT_DIR / "phase4_2_paired_bootstrap.csv").open("r", encoding="utf-8") as f:
        boot_rows = list(csv.DictReader(f))
    assert any(r["group"] == "EXCL_STANFORD2_RWTH" for r in boot_rows)
    for scope, grp in (("LODO_578", "RWTH"), ("LODO_578", "UL_PUR"), ("VAL_183", "CALCE")):
        sub = [r for r in boot_rows if r["eval_scope"] == scope and r["group"] == grp]
        assert sub
        for r in sub:
            assert r["ci_status"] == "degenerate_single_cluster"
            assert math.isnan(float(r["ci95_rel_lo"]))
            assert math.isnan(float(r["ci95_rel_hi"]))

    # Feature energy: inactive cols exact 0.0
    with (OUT_DIR / "phase4_2_feature_energy.csv").open("r", encoding="utf-8") as f:
        en_rows = list(csv.DictReader(f))
    for r in en_rows:
        assert float(r["curve_inactive_energy"]) == 0.0

    # CALCE & Tongji audit: all 24 features for both, plus top-5 cells & nearest domain
    with (OUT_DIR / "phase4_2_calce_tongji_audit.csv").open("r", encoding="utf-8") as f:
        aud_rows = list(csv.DictReader(f))
    for ds_t in ("CALCE", "Tongji"):
        f_v1 = {r["item_name"] for r in aud_rows if r["section"] == "feature_zscore" and r["target_dataset"] == ds_t and r["sub_label"] == "V1-Initial_Cyc1_3"}
        f_v2 = {r["item_name"] for r in aud_rows if r["section"] == "feature_zscore" and r["target_dataset"] == ds_t and r["sub_label"] == "V2-Latest_S100"}
        assert len(f_v1) == 24 and len(f_v2) == 24
        cells = [r for r in aud_rows if r["section"] == "top5_cells" and r["target_dataset"] == ds_t]
        assert len(cells) >= 5

    # Report disclaimers
    rep = (OUT_DIR / "phase4_2_report.md").read_text(encoding="utf-8")
    assert "NOT" in rep and "strict physical ICA" in rep
    assert "EXCL_STANFORD2_RWTH" in rep and "sensitivity" in rep.lower()
