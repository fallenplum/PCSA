"""Minimal verification tests for PhaseBand-Mamba Phase 2A (CPU Oracle & 4-Arm Preflight)."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phaseband_mamba_phase2a.data_pipeline import load_phase2a_cache_and_scalers
from scripts.phaseband_mamba_phase2a.preflight import run_phase2a_preflight


def test_phase2a_mandatory_cpu_preflight() -> None:
    p2 = load_phase2a_cache_and_scalers()
    res = run_phase2a_preflight(p2)
    assert res["status"] == "PHASE2A_PREFLIGHT_PASS"
    assert res["a1_a2_total_diff"] <= 0.01
    assert res["a1_a2_enc_diff"] <= 0.02
    assert res["param_counts"]["A3"] <= res["param_counts"]["A1"]
    assert all(r["status"] == "PASS" for r in res["rows"])


def test_phase2a_deliverables_and_sealed_test() -> None:
    out_dir = REPO_ROOT / "reports" / "phaseband_mamba_phase2a"
    for fname in (
        "phase2a_audit.md",
        "s3p0_oracle_results.csv",
        "s3p0_domain_summary.csv",
        "phase2a_preflight.csv",
    ):
        assert (out_dir / fname).is_file(), f"Missing Phase 2A deliverable: {fname}"

    with (out_dir / "s3p0_oracle_results.csv").open("r", encoding="utf-8", newline="") as f:
        cell_rows = list(csv.DictReader(f))
    assert len(cell_rows) == 578 + 183
    for r in cell_rows:
        for col in ("mape_pct", "rmse", "change_mse"):
            assert math.isfinite(float(r[col]))

    with (out_dir / "s3p0_domain_summary.csv").open("r", encoding="utf-8", newline="") as f:
        sum_rows = list(csv.DictReader(f))
    life_groups = {(r["split"], r["group_name"]) for r in sum_rows if r["group_type"] == "life_bucket"}
    for sp in ("train", "val"):
        for lb in ("life_<300", "life_300_1000", "life_>1000"):
            assert (sp, lb) in life_groups

    with (out_dir / "phase2a_preflight.csv").open("r", encoding="utf-8", newline="") as f:
        pf_rows = list(csv.DictReader(f))
    assert len(pf_rows) == 10
    assert all(r["status"] == "PASS" for r in pf_rows)

    cache = torch.load(REPO_ROOT / ".cache" / "birole_phase1_v10_cache.pt", map_location="cpu", weights_only=False)
    assert cache["test_accessed"] is False
