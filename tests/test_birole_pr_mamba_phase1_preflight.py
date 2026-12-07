"""Preflight & invariant verification tests for Bi-Role PR-Mamba Phase 1."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.preflight import run_preflight


def test_phase1_mandatory_preflight_gates() -> None:
    res = run_preflight()
    assert res["status"] == "PREFLIGHT_PASS"
    assert res["data_and_roster_ok"] is True
    assert res["max_rel_param_diff"] <= 0.01
    assert res["zero_init_max_diff"] == 0.0
    assert res["S1-IntraDelta_delta_d_grad_norm"] > 0.0
    assert res["S1-BiDelta_delta_d_grad_norm"] > 0.0
    assert res["bi_delta_e_grad_norm"] > 0.0
    assert res["bc_untouched"] is True
    assert res["missing_cycle_state_preserved"] is True
    assert res["anchor_age_and_cutoff_ok"] is True
    assert res["decomp_identity_err"] < 1e-6
    assert res["shuffle_marginal_invariance_ok"] is True


def test_phase1_outputs_and_sealed_test() -> None:
    out_dir = REPO_ROOT / "reports" / "birole_pr_mamba_phase1_fastcheck"
    report_md = out_dir / "phase1_fastcheck_report.md"
    val_csv = out_dir / "phase1_val_summary.csv"
    dom_csv = out_dir / "phase1_domain_r2.csv"
    assert report_md.is_file()
    assert val_csv.is_file()
    assert dom_csv.is_file()

    with val_csv.open("r", encoding="utf-8", newline="") as f:
        val_rows = list(csv.DictReader(f))
    expected_pairs = {
        (arm, seed)
        for arm in ("B0", "B8", "S1-FUSE", "S1-IntraDelta", "S1-BiDelta")
        for seed in ("42", "2024")
    }
    assert len(val_rows) == 10
    assert {(r["arm"], r["seed"]) for r in val_rows} == expected_pairs

    s1_params = set()
    for r in val_rows:
        for col in ("val_official_mape_pct", "val_fixed100_macro_mape_pct", "val_change_mse", "val_total_mse"):
            assert math.isfinite(float(r[col]))
        if r["arm"].startswith("S1-"):
            s1_params.add(int(r["trainable_params"]))
    assert (max(s1_params) - min(s1_params)) / min(s1_params) <= 0.01

    with dom_csv.open("r", encoding="utf-8", newline="") as f:
        dom_rows = list(csv.DictReader(f))
    assert len(dom_rows) > 0
    assert {(r["arm"], r["seed"]) for r in dom_rows} == expected_pairs

    cache_path = REPO_ROOT / ".cache" / "birole_phase1_v10_cache.pt"
    assert cache_path.is_file()
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    assert cache["test_accessed"] is False
