"""Unit, exact-aggregation, PCGrad, and deliverable guardrail tests for Phase 4-1."""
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
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase4_0.causal_multiprefix_features import PREFIX_GRID, extract_multiprefix_raw_blocks
from scripts.phase4_1.part1_feature_attribution import (
    A_CE_EE_NAMES,
    A_VOLT_ICA_NAMES,
    CURVE_MASK_IDX,
    apply_curve_mask_protocol,
    evaluate_delta_at_S_exact,
    fit_transform_94d_base,
    measure_block_energies,
    paired_bootstrap_exact,
    pool_multiprefix_exact,
)
from scripts.phase4_1.part2_optimization_diagnosis import MultiHeadPrefixMLP, SharedHeadMLP, apply_pcgrad
from scripts.phase4_1.run_phase4_1 import OUT_DIR
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

_DATA_CACHE = None
_RAW_CACHE = None


def _get_data():
    global _DATA_CACHE, _RAW_CACHE
    if _DATA_CACHE is None:
        _DATA_CACHE = prepare_phase2b_data(device=None, include_b0=False)
        _RAW_CACHE = load_or_build_raw_meta_ir_cache(_DATA_CACHE)
    return _DATA_CACHE, _RAW_CACHE


def test_test_split_sealed() -> None:
    p2b, rm = _get_data()
    assert p2b["test_accessed"] is False
    assert rm["test_accessed"] is False
    for sd in (42, 2024):
        assert load_or_build_frozen_feats(sd, p2b)["test_accessed"] is False


def test_94d_masks_scaling_and_empirical_energy() -> None:
    assert len(A_VOLT_ICA_NAMES) == 24
    assert len(A_CE_EE_NAMES) == 4
    assert len(CURVE_MASK_IDX["A-only"]) == 28
    assert len(CURVE_MASK_IDX["B-only"]) == 36
    assert set(CURVE_MASK_IDX["A-only"]) | set(CURVE_MASK_IDX["B-only"]) == set(range(64))

    p2b, rm = _get_data()
    raw_tr = {S: extract_multiprefix_raw_blocks(p2b["train"], rm["train"], S) for S in PREFIX_GRID}
    raw_va = {S: extract_multiprefix_raw_blocks(p2b["val"], rm["val"], S) for S in PREFIX_GRID}
    raw_va_bad = {
        S: {k: (v + 999.0 if isinstance(v, np.ndarray) and v.dtype == np.float64 else v) for k, v in raw_va[S].items()}
        for S in PREFIX_GRID
    }

    b_tr_1, b_va_1, _ = fit_transform_94d_base(raw_tr, raw_va)
    b_tr_2, _, _ = fit_transform_94d_base(raw_tr, raw_va_bad)
    assert np.array_equal(b_tr_1, b_tr_2), "Val data leaked into train scaler!"

    # Base and A+B identical across protocols; inactive cols exact 0.0
    x_fc_base, _ = apply_curve_mask_protocol(b_tr_1, b_va_1, "Fixed-Column", "Base")
    x_ee_base, _ = apply_curve_mask_protocol(b_tr_1, b_va_1, "Equal-Energy", "Base")
    assert np.array_equal(x_fc_base, x_ee_base)
    assert np.all(x_fc_base[:, 30:] == 0.0)

    x_fc_apb, _ = apply_curve_mask_protocol(b_tr_1, b_va_1, "Fixed-Column", "A+B")
    x_ee_apb, _ = apply_curve_mask_protocol(b_tr_1, b_va_1, "Equal-Energy", "A+B")
    assert np.array_equal(x_fc_apb, x_ee_apb)

    x_fc_a, _ = apply_curve_mask_protocol(b_tr_1, b_va_1, "Fixed-Column", "A-only")
    x_ee_a, _ = apply_curve_mask_protocol(b_tr_1, b_va_1, "Equal-Energy", "A-only")
    assert np.allclose(x_ee_a[:, 30:], x_fc_a[:, 30:] * math.sqrt(64.0 / 28.0), atol=1e-12)
    en_ee = measure_block_energies(x_ee_a, "Equal-Energy", "A-only", scope="t", split_or_fold="t")
    assert en_ee["curve_inactive_energy"] == 0.0
    assert en_ee["curve_active_energy"] == pytest.approx(1.0, abs=1e-3)


def test_exact_multiprefix_point_equal_bootstrap_parity() -> None:
    """Verify exact cumulative numerator/denominator point-equal pooling & bootstrap parity."""
    n = 6
    max_t = 5000
    y = torch.full((n, max_t), 0.90, dtype=torch.float32)
    lv = torch.zeros((n, max_t), dtype=torch.bool)
    eol = torch.tensor([130, 160, 400, 800, 1500, 3000], dtype=torch.int64)
    for i in range(n):
        lv[i, : int(eol[i])] = True
    sp = {
        "file_name": [f"c{i}" for i in range(n)],
        "dataset": ["A", "A", "A", "B", "B", "B"],
        "soh_target": y,
        "soh_label_valid": lv,
        "eol_cycle_number": eol,
    }
    clusters = np.arange(n, dtype=np.int64)
    anc = {S: np.full((n,), 0.90, dtype=np.float64) for S in PREFIX_GRID}
    ref_d = np.full((n, max_t), 0.02, dtype=np.float64)
    arm_d = np.full((n, max_t), 0.01, dtype=np.float64)

    ref_by_S = {S: evaluate_delta_at_S_exact(ref_d, sp, anc[S], S) for S in PREFIX_GRID}
    arm_by_S = {S: evaluate_delta_at_S_exact(arm_d, sp, anc[S], S) for S in PREFIX_GRID}
    ref_pool = pool_multiprefix_exact(ref_by_S, sp)
    arm_pool = pool_multiprefix_exact(arm_by_S, sp)

    boot = paired_bootstrap_exact("SYNTH", "ALL_S", "arm_vs_ref", ref_pool, arm_pool, clusters, sp["dataset"])
    by_m = {r["metric"]: r for r in boot}
    assert by_m["point_mape_pct"]["ref_mean"] == pytest.approx(ref_pool["overall"]["point_mape_pct"], abs=1e-6)
    assert by_m["point_mape_pct"]["arm_mean"] == pytest.approx(arm_pool["overall"]["point_mape_pct"], abs=1e-6)
    assert by_m["point_change_mse"]["ref_mean"] == pytest.approx(ref_pool["overall"]["point_change_mse"], abs=1e-7)
    assert by_m["point_change_mse"]["arm_mean"] == pytest.approx(arm_pool["overall"]["point_change_mse"], abs=1e-7)


def test_t3_init_parity_pcgrad_identity_and_param_match() -> None:
    with isolated_cpu_seed(42):
        t0 = SharedHeadMLP(94, 64, 36)
    t3 = MultiHeadPrefixMLP(94, 64, 36, n_heads=4)
    t3.init_from_shared(t0)
    with isolated_cpu_seed(42):
        t4 = SharedHeadMLP(94, 118, 36)

    n_p3 = sum(p.numel() for p in t3.parameters())
    n_p4 = sum(p.numel() for p in t4.parameters())
    assert abs(n_p4 - n_p3) / n_p3 < 0.005, f"Param mismatch T3={n_p3} vs T4={n_p4}"

    x = torch.randn(5, 94)
    with torch.no_grad():
        ref = t0(x)
        for h_idx in range(4):
            assert torch.allclose(t3(x, h_idx), ref, atol=1e-7)

    # PCGrad identity when all gradients align (non-negative dot products)
    g_pos = [torch.tensor([1.0, 0.2]), torch.tensor([0.8, 0.5]), torch.tensor([0.3, 0.9]), torch.tensor([1.2, 0.1])]
    w = [0.25, 0.25, 0.25, 0.25]
    out_pos = apply_pcgrad(g_pos, w, np.random.default_rng(0))
    assert torch.allclose(out_pos, 0.25 * sum(g_pos), atol=1e-7)

    # PCGrad removes negative dot product between two opposing vectors
    g_opp = [torch.tensor([1.0, 1.0]), torch.tensor([1.0, -2.0])]
    out_opp = apply_pcgrad(g_opp, [0.5, 0.5], np.random.default_rng(1))
    # g1_pc wrt g0=[1,1] should have dot >= 0 with [1,1], and vice versa
    assert float(torch.dot(out_opp, g_opp[0])) >= 0.0
    assert float(torch.dot(out_opp, g_opp[1])) >= 0.0


def test_phase4_1_deliverables_and_guardrails() -> None:
    req = (
        "phase4_1_report.md",
        "phase4_1_feature_attribution.csv",
        "phase4_1_feature_energy.csv",
        "phase4_1_snl_outlier_audit.csv",
        "phase4_1_optimization_summary.csv",
        "phase4_1_learning_curves.csv",
        "phase4_1_gradient_projection.csv",
        "phase4_1_paired_bootstrap.csv",
    )
    for fn in req:
        assert (OUT_DIR / fn).exists(), f"Missing {fn}"

    with (OUT_DIR / "phase4_1_snl_outlier_audit.csv").open("r", encoding="utf-8") as f:
        snl = list(csv.DictReader(f))
    assert len(snl) > 0
    assert float(snl[0]["abs_z"]) > 200.0
    assert "SNL_" in snl[0]["cell_id"]

    with (OUT_DIR / "phase4_1_feature_attribution.csv").open("r", encoding="utf-8") as f:
        attr = list(csv.DictReader(f))
    lodo_masks = {r["mask"] for r in attr if r["scope"].startswith("LODO")}
    assert "B1" not in lodo_masks and "B3" not in lodo_masks

    with (OUT_DIR / "phase4_1_gradient_projection.csv").open("r", encoding="utf-8") as f:
        gp = list(csv.DictReader(f))
    t3_head_rows = [r for r in gp if r["arm"] == "T3" and r["layer_scope"] == "output_head"]
    assert len(t3_head_rows) > 0
    for r in t3_head_rows:
        assert r["note"] == "disjoint_heads_no_cross_cos"
        assert math.isnan(float(r["cos_10_100"]))
        assert math.isnan(float(r["grad_cancellation_ratio"]))
        assert math.isfinite(float(r["norm_g10"]))

    with (OUT_DIR / "phase4_1_paired_bootstrap.csv").open("r", encoding="utf-8") as f:
        boot = list(csv.DictReader(f))
    comps = {r["comparison"] for r in boot}
    for req_c in (
        "A-only_vs_Base", "A-only_vs_A+B", "A-Voltage/ICA_vs_Base", "A-CE/EE_vs_Base",
        "A-only_vs_A-Voltage/ICA", "A-only_vs_A-CE/EE",
        "T1_vs_T0", "T2_vs_T1", "T3_vs_T0", "T3_vs_T4",
    ):
        assert req_c in comps, f"Missing bootstrap comparison {req_c}"
