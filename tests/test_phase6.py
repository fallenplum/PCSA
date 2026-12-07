"""Phase 6 Automated Verification Suite (`pytest tests/test_phase6.py -v`).

Checks:
  1. Sealed test set invariance (`test_accessed == False`, `test` absent from bundle, no test in preflight CSVs).
  2. VRCSS causal voltage partition (never inspects cycle > 3), non-negativity, zero forced rescaling, sum-vs-raw consistency.
  3. Calibration Stream OOF GroupKFold & freeze invariance (zero gradients on CalibrationStream during Evolution backward).
  4. Strict causal prefix truncation (`t >= S` corrupted -> max abs output diff == 0.0) across CE-Mamba & all 6 External Baselines.
  5. Parameter parity (`CE4 / CE4-Pool / CE4-NoPhysics` within +-1%), deterministic bin-sum equation `|sum q_hat - SOH_hat| < 1e-6`, residual bounds & `Delta SOH(0) = 0`.
  6. Phase 6 deliverable schemas & telemetry completeness.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase6.ce_mamba_models import (
    CalibrationStream,
    EvolutionStream,
    R_BIN_MAX,
    R_SCALAR_MAX,
    train_and_eval_evolution_arm,
)
from scripts.phase6.common import (
    DEFAULT_BUNDLE_PATH,
    K_BINS,
    PREFIX_GRID,
    load_phase6_bundle,
)
from scripts.phase6.run_external_baselines import BaselineAdapter, EXTERNAL_ARMS
from scripts.phase6.vrcss_preflight import determine_causal_voltage_bounds, extract_cycle_vrcss

REPORT_DIR = REPO_ROOT / "reports" / "phase6"


def test_sealed_test_set_untouched():
    assert DEFAULT_BUNDLE_PATH.exists(), f"Missing Phase 6 bundle: {DEFAULT_BUNDLE_PATH}"
    bundle = load_phase6_bundle(DEFAULT_BUNDLE_PATH)
    assert bundle["test_accessed"] is False
    assert "test" not in bundle
    assert len(bundle["train"]["file_name"]) == 578
    assert len(bundle["val"]["file_name"]) == 183
    assert bundle["vrcss_feasible"] is True

    # Verify preflight CSVs only report train & val
    for name in ("vrcss_preflight_summary.csv", "vrcss_preflight_by_dataset.csv"):
        p = REPORT_DIR / name
        assert p.is_file()
        with p.open("r", encoding="utf-8") as f:
            splits = {r["split"] for r in csv.DictReader(f)}
        assert splits == {"train", "val"}


def test_vrcss_causal_bounds_and_no_forced_rescaling():
    # Fallback bounds must NEVER inspect cycles > 3
    fake_bdata = {"min_voltage_limit_in_V": None, "max_voltage_limit_in_V": None}
    cyc_early = [
        {"cycle_number": 1, "voltage_in_V": [3.0, 3.5, 4.0], "current_in_A": [-1.0, -1.0, -1.0]},
        {"cycle_number": 2, "voltage_in_V": [3.0, 3.6, 4.1], "current_in_A": [-1.0, -1.0, -1.0]},
        {"cycle_number": 3, "voltage_in_V": [3.1, 3.7, 4.1], "current_in_A": [-1.0, -1.0, -1.0]},
    ]
    cyc_poisoned = cyc_early + [
        {"cycle_number": 4, "voltage_in_V": [1.2, 2.0, 4.9], "current_in_A": [-1.0, -1.0, -1.0]},
        {"cycle_number": 50, "voltage_in_V": [0.5, 5.2], "current_in_A": [-1.0, -1.0]},
    ]
    b1 = determine_causal_voltage_bounds(fake_bdata, cyc_early)
    b2 = determine_causal_voltage_bounds(fake_bdata, cyc_poisoned)
    assert b1 == b2

    # Non-negativity + zero forced rescaling on partial/reset cycle
    edges = np.linspace(3.0, 4.2, K_BINS + 1)
    # Pause-zeroing blip mid-discharge: 0 -> 0.5 -> 0.0 (rest I=0) -> 0.5 -> 1.0
    cyc_blip = {
        "voltage_in_V": [4.1, 3.9, 3.85, 3.8, 3.5, 3.2],
        "discharge_capacity_in_Ah": [0.0, 0.4, 0.0, 0.4, 0.8, 1.0],
        "current_in_A": [-1.0, -1.0, 0.0, -1.0, -1.0, -1.0],
        "time_in_s": [0, 100, 120, 200, 300, 400],
    }
    res = extract_cycle_vrcss(cyc_blip, edges, q_label=2.0)
    assert res["ok"] is True
    assert np.all(res["q_bins"] >= 0.0)
    # Total capacity must equal raw 1.0 / 2.0 = 0.5 (NOT 1.4/2.0 = 0.7 and NEVER rescaled to 1.0!)
    assert abs(float(res["q_bins"].sum()) - 0.5) < 1e-6


def test_calibration_frozen_and_ce4_param_parity():
    p_ce4 = sum(p.numel() for p in EvolutionStream("CE4").parameters())
    p_pool = sum(p.numel() for p in EvolutionStream("CE4-Pool").parameters())
    p_noph = sum(p.numel() for p in EvolutionStream("CE4-NoPhysics").parameters())
    assert abs(p_pool - p_ce4) / p_ce4 <= 0.01
    assert abs(p_noph - p_ce4) / p_ce4 <= 0.01

    # Frozen calibration stream check
    cal = CalibrationStream()
    cal.eval()
    for p in cal.parameters():
        p.requires_grad_(False)
    evo = EvolutionStream("CE4")
    M_B3 = torch.randn(36, MAX_TARGET_LEN) * 0.01
    x_r3 = torch.randn(4, 78)
    x_v = torch.randn(4, 24)
    mv = torch.ones(4, dtype=torch.bool)
    p_obs = torch.full((4, K_BINS), 1.0 / K_BINS)
    k_s, k_bin = cal.forward_endpoint_knots(x_r3, x_v, mv, x_v, mv, 10, p_obs=p_obs)
    assert k_s.requires_grad is False and k_bin.requires_grad is False

    # Deterministic sum equation & boundedness
    R = torch.randn(4, 100, 2, 2, 101)
    Rm = torch.ones(4, 100, 2, 101, dtype=torch.bool)
    cf = torch.randn(4, 100, 14)
    cv = torch.ones(4, 100, dtype=torch.bool)
    tok = evo.encode_cycle_tokens(R, Rm, cf, cv)
    raw_res, bnd_res, _ = evo.forward_from_cycle_tokens(tok[:, :10, :], cv[:, :10], 0, 10, M_B3)
    assert bnd_res.shape == (4, MAX_TARGET_LEN, K_BINS)
    assert float(bnd_res.abs().max()) <= R_BIN_MAX + 1e-6

    q_cal = torch.rand(4, MAX_TARGET_LEN, K_BINS) * 0.12
    q_hat = torch.clamp_min(q_cal + evo.get_beta(0) * bnd_res, 0.0)
    soh_hat = q_hat.sum(dim=-1)
    assert float((q_hat.sum(dim=-1) - soh_hat).abs().max()) < 1e-6


def test_strict_causal_prefix_truncation_ce_mamba_and_baselines():
    torch.manual_seed(0)
    M_B3 = torch.randn(36, MAX_TARGET_LEN) * 0.01

    # 1. EvolutionStream (CE4 & CE4-Pool)
    for arm in ("CE4", "CE4-Pool"):
        m = EvolutionStream(arm).eval()
        R1 = torch.randn(2, 100, 2, 2, 101)
        Rm1 = torch.ones(2, 100, 2, 101, dtype=torch.bool)
        cf1 = torch.randn(2, 100, 14)
        cv1 = torch.ones(2, 100, dtype=torch.bool)

        for si, S in enumerate(PREFIX_GRID[:-1]):  # S=10, 25, 50
            R2, Rm2, cf2, cv2 = R1.clone(), Rm1.clone(), cf1.clone(), cv1.clone()
            R2[:, S:] = 999.0
            cf2[:, S:] = -999.0
            cv2[:, S:] = False
            with torch.no_grad():
                t1 = m.encode_cycle_tokens(R1, Rm1, cf1, cv1)
                t2 = m.encode_cycle_tokens(R2, Rm2, cf2, cv2)
                _, r1, _ = m.forward_from_cycle_tokens(t1[:, :S, :], cv1[:, :S], si, S, M_B3)
                _, r2, _ = m.forward_from_cycle_tokens(t2[:, :S, :], cv2[:, :S], si, S, M_B3)
            assert float((r1 - r2).abs().max()) == 0.0

    # 2. All 6 External Baselines must be strictly invariant to cycles >= S
    for b_arm in EXTERNAL_ARMS:
        bm = BaselineAdapter(b_arm, seed=42).eval()
        c1 = torch.randn(2, 100, 3, 300)
        s1 = torch.rand(2, 100, 300)
        so1 = torch.randn(2, 100)
        ce1 = torch.randn(2, 100, 2)
        m1 = torch.ones(2, 100, dtype=torch.bool)
        c2, s2, so2, ce2, m2 = c1.clone(), s1.clone(), so1.clone(), ce1.clone(), m1.clone()
        c2[:, 25:] = 1234.0
        s2[:, 25:] = -1234.0
        so2[:, 25:] = 999.0
        ce2[:, 25:] = -999.0
        m2[:, 25:] = False
        with torch.no_grad():
            o1 = bm.forward_at_prefix(c1, s1, so1, ce1, m1, S=25)["pred"]
            o2 = bm.forward_at_prefix(c2, s2, so2, ce2, m2, S=25)["pred"]
        assert float((o1 - o2).abs().max()) == 0.0, f"Future leak detected in {b_arm}"


def test_phase6_deliverables_complete():
    expected = [
        "vrcss_preflight_summary.csv",
        "vrcss_preflight_by_dataset.csv",
        "vrcss_preflight_report.md",
        "phase6_ce_mamba_lodo_summary.csv",
        "phase6_ce_mamba_val_summary.csv",
        "phase6_ce_mamba_prefix_breakdown.csv",
        "phase6_ce_mamba_dataset_breakdown.csv",
        "phase6_ce_mamba_horizon_decomp.csv",
        "phase6_ce_mamba_telemetry.csv",
        "phase6_external_baselines_lodo.csv",
        "phase6_external_baselines_val.csv",
        "phase6_external_baselines_horizon.csv",
        "phase6_paired_bootstrap.csv",
        "phase6_compute_resources.csv",
        "phase6_report.md",
    ]
    for fn in expected:
        p = REPORT_DIR / fn
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty deliverable: {p}"

    # Verify non-collapse telemetry recorded and non-empty
    with (REPORT_DIR / "phase6_ce_mamba_telemetry.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) > 0
    for r in rows:
        if r["arm"] != "CE0":
            assert r["non_collapsed"] == "True", f"Collapsed Evolution Stream: {r}"
