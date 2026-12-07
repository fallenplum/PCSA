"""CPU unit tests & deliverable verification for Phase 2B Closure Audit."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phaseband_mamba_phase2b.closure_audit import (
    ORIG_DIR,
    OUT_DIR,
    adjudicate_strict_fixed100,
    compute_normalized_bound_stats,
    paired_cluster_bootstrap,
)


def test_normalized_bound_stats_fixes_span_bug() -> None:
    """Verify r0=1e-4 in [0.0, 0.01] is at u=0.01 (not flagged at 1e-4 or 1e-3, flagged at 1e-2)."""
    vals_init = np.full(10, 1e-4, dtype=np.float64)
    st_init = compute_normalized_bound_stats(vals_init, 0.0, 0.01)
    assert math.isclose(st_init["u_p50"], 0.01, rel_tol=1e-9, abs_tol=1e-12)
    assert st_init["hit_any_1e-4_pct"] == 0.0
    assert st_init["hit_any_1e-3_pct"] == 0.0
    assert st_init["hit_lo_1e-2_pct"] == 100.0
    assert st_init["hit_any_1e-2_pct"] == 100.0

    vals_edges = np.array([0.0, 5e-7, 0.005, 0.0099995, 0.01], dtype=np.float64)
    st_edge = compute_normalized_bound_stats(vals_edges, 0.0, 0.01)
    assert math.isclose(st_edge["hit_lo_1e-4_pct"], 40.0, abs_tol=1e-6)
    assert math.isclose(st_edge["hit_hi_1e-4_pct"], 40.0, abs_tol=1e-6)
    assert math.isclose(st_edge["hit_any_1e-4_pct"], 80.0, abs_tol=1e-6)


def test_strict_fixed100_gate_logic() -> None:
    """Strict non-degradation requires mean >= 0 AND every seed >= 0 (no unauthorized slack)."""
    a1 = {42: 1.88293, 2024: 1.82284}
    a2 = {42: 1.85975, 2024: 1.81759}  # [+0.02318, +0.00525]
    a3 = {42: 1.87150, 2024: 1.84135}  # [+0.01143, -0.01851], mean = -0.00354

    res_a2 = adjudicate_strict_fixed100(a1, a2)
    assert res_a2["strict_mean_pass"] is True
    assert res_a2["strict_all_seeds_pass"] is True
    assert res_a2["strict_non_degrading"] is True

    res_a3 = adjudicate_strict_fixed100(a1, a3)
    assert res_a3["strict_mean_pass"] is False
    assert res_a3["strict_all_seeds_pass"] is False
    assert res_a3["strict_non_degrading"] is False


def test_paired_cluster_bootstrap_edge_cases() -> None:
    """Verify clustered 95% CI, small-cluster flag (<10), and single-cluster NaN protection."""
    a1 = np.array([0.0020, 0.0022, 0.0018, 0.0024, 0.0019, 0.0021], dtype=np.float64)
    arm = np.array([0.0014, 0.0015, 0.0012, 0.0017, 0.0013, 0.0014], dtype=np.float64)

    # 3 clusters -> small_cluster_warning=True, strictly positive CI
    r_small = paired_cluster_bootstrap(a1, arm, [10, 10, 20, 20, 30, 30], n_boot=500, seed=7)
    assert r_small["n_clusters"] == 3
    assert r_small["small_cluster_warning"] is True
    assert r_small["ci_status"] == "small_cluster_warning"
    assert r_small["improved_cell_pct"] == 100.0
    assert r_small["ci_95_lo"] > 0.0 and r_small["ci_95_hi"] >= r_small["ci_95_lo"]

    # 1 cluster (like CALCE) -> NaN CIs + degenerate_single_cluster (no fake zero-width CI)
    r_one = paired_cluster_bootstrap(a1, arm, [1, 1, 1, 1, 1, 1], n_boot=500, seed=7)
    assert r_one["n_clusters"] == 1
    assert r_one["ci_status"] == "degenerate_single_cluster"
    assert math.isnan(r_one["ci_95_lo"]) and math.isnan(r_one["ci_95_hi"])
    assert math.isnan(r_one["rel_ci_95_lo_pct"]) and math.isnan(r_one["prob_positive_pct"])


def test_closure_deliverables_and_invariants() -> None:
    """Verify all 8 deliverables exist, preserve A2/A3 NO-GO, seal test set, and check cluster counts."""
    expected = (
        "strict_gate_readjudication.csv",
        "a3_param_distribution_and_oracle_gap.csv",
        "paired_per_cell_metrics.csv",
        "paired_bootstrap_summary.csv",
        "a3_horizon_residual_audit.csv",
        "a3_oracle_vs_pred_gap.csv",
        "interface_config_audit.csv",
        "phase2b_closure_audit.md",
    )
    for fn in expected:
        p = OUT_DIR / fn
        assert p.is_file() and p.stat().st_size > 100, f"Missing/empty deliverable: {p}"

    md_text = (OUT_DIR / "phase2b_closure_audit.md").read_text(encoding="utf-8")
    assert "A2-NO-GO" in md_text
    assert "A3-NO-GO" in md_text
    assert "test_accessed = False" in md_text
    assert "不得将当前结果表述为严格的单因素解析先验证明" in md_text

    # Strict gate rows preserve NO-GO and mark A3 strict_f100_non_degrading=False
    with (OUT_DIR / "strict_gate_readjudication.csv").open("r", encoding="utf-8") as f:
        srows = {r["comparison"]: r for r in csv.DictReader(f)}
    assert srows["A2_vs_A1"]["preserved_verdict"] == "A2-NO-GO"
    assert srows["A2_vs_A1"]["strict_f100_non_degrading"] == "True"
    assert srows["A3_vs_A1"]["preserved_verdict"] == "A3-NO-GO"
    assert srows["A3_vs_A1"]["strict_f100_non_degrading"] == "False"

    # Bootstrap cluster counts match Phase 0R manifest exactly
    with (OUT_DIR / "paired_bootstrap_summary.csv").open("r", encoding="utf-8") as f:
        brows = [
            r for r in csv.DictReader(f)
            if r["regime"] == "multiprefix" and r["comparison"] == "A3_vs_A1"
            and r["seed"] == "2seed_mean" and r["metric"] == "cell_change_mse"
        ]
    cl_by_grp = {r["group"]: (int(r["n_cells"]), int(r["n_clusters"]), r["ci_status"]) for r in brows}
    assert cl_by_grp["ALL"] == (183, 93, "ok")
    assert cl_by_grp["CALCE"] == (4, 1, "degenerate_single_cluster")
    assert cl_by_grp["SNL"] == (10, 3, "small_cluster_warning")
    assert cl_by_grp["Tongji"] == (30, 4, "small_cluster_warning")
    assert cl_by_grp["Stanford_2"][1] == 14
    assert cl_by_grp["MATR"][1] == 15
    assert cl_by_grp["HUST"][1] == 18
    assert cl_by_grp["ISU_ILCC"][1] == 38

    # Original Phase 2B val summary untouched
    with (ORIG_DIR / "phase2b_val_summary.csv").open("r", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 8
