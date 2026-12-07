"""Mandatory CPU preflight & Phase 2B invariant tests for PhaseBand-Mamba Phase 2B."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data
from scripts.phaseband_mamba_phase2b.preflight import run_phase2b_preflight


def test_phase2b_mandatory_cpu_preflight() -> None:
    p2b = prepare_phase2b_data(device=None, include_b0=True)
    res = run_phase2b_preflight(p2b)
    assert res["status"] == "PHASE2B_PREFLIGHT_PASS"
    assert len(res["rows"]) == 6
    assert all(r["status"] == "PASS" for r in res["rows"])
    assert res["param_counts"]["A1"] == res["param_counts"]["A2"]
    assert res["param_counts"]["A3"] <= res["param_counts"]["A1"]


def test_phase2b_deliverables_and_sealed_test() -> None:
    out_dir = REPO_ROOT / "reports" / "phaseband_mamba_phase2b"
    for fname in (
        "phase2b_report.md",
        "phase2b_preflight.csv",
        "phase2b_val_summary.csv",
        "phase2b_domain_summary.csv",
        "phase2b_prefix_buckets.csv",
        "phase2b_a3_diagnostics.csv",
    ):
        assert (out_dir / fname).is_file(), f"Missing Phase 2B deliverable: {fname}"

    with (out_dir / "phase2b_val_summary.csv").open("r", encoding="utf-8", newline="") as f:
        val_rows = list(csv.DictReader(f))
    expected_pairs = {(arm, seed) for arm in ("A0", "A1", "A2", "A3") for seed in ("42", "2024")}
    assert len(val_rows) == 8
    assert {(r["arm"], r["seed"]) for r in val_rows} == expected_pairs

    params_by_arm = {}
    for r in val_rows:
        params_by_arm[r["arm"]] = int(r["trainable_params"])
        for col in ("val_official_mape_m_pct", "val_fixed100_macro_mape_pct", "val_change_mse_mdec", "val_total_mse_mdec"):
            assert math.isfinite(float(r[col]))
        assert float(r["identity_abs_err"]) < 1e-10
    assert params_by_arm["A1"] == params_by_arm["A2"]
    assert params_by_arm["A3"] <= params_by_arm["A1"]

    with (out_dir / "phase2b_a3_diagnostics.csv").open("r", encoding="utf-8", newline="") as f:
        a3_rows = list(csv.DictReader(f))
    assert len(a3_rows) == 2
    for r in a3_rows:
        assert float(r["eps_abs_max"]) <= 0.01 + 1e-6
        for h in (100, 500, 1000, 5000):
            assert float(r[f"l2_ratio_h{h}_max_pct"]) <= 20.1

    cache = torch.load(REPO_ROOT / ".cache" / "birole_phase1_v10_cache.pt", map_location="cpu", weights_only=False)
    assert cache["test_accessed"] is False
