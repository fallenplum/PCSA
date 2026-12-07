"""CPU/GPU unit tests & deliverable verification for Phase 3-1."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phase3_1.decoders import (
    B3_KNOTS_36,
    LOCAL_KNOTS_32,
    build_cubic_smoothstep_gate,
    build_piecewise_linear_interp_matrix,
    build_phase31_decoder,
    compute_train_only_b4_constants,
)
from scripts.phase3_1.preflight import run_phase31_preflight
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

OUT_DIR = REPO_ROOT / "reports" / "phase3_1"


def test_b3_b4_knot_alignment_and_b4_hard_guarantees() -> None:
    """Verify aligned 32 short knots, cubic smoothstep gate, h>=500 monotonicity, and residual-off."""
    assert len(LOCAL_KNOTS_32) == 32
    assert len(B3_KNOTS_36) == 36
    assert B3_KNOTS_36[:32] == LOCAL_KNOTS_32
    assert B3_KNOTS_36[32:] == (500, 1000, 2000, 5000)

    M_b4 = build_piecewise_linear_interp_matrix(LOCAL_KNOTS_32, max_h=5000, zero_end_at=500)
    assert M_b4.shape == (32, 5000)
    assert float(M_b4[:, 499:].abs().max().item()) == 0.0

    g = build_cubic_smoothstep_gate(100, 500, 5000)
    assert float(g[0].item()) == 1.0 and float(g[99].item()) == 1.0
    assert float(g[499].item()) == 0.0 and float(g[499:].abs().max().item()) == 0.0

    b4_consts = {
        "h_train_max": 4999,
        "phi_norm_scale": np.array([2.2044452, 4.999, 31.19973866, 13.29494921], dtype=np.float64),
        "r_cap": 0.04654,
        "n_train_h400_pts": 1,
        "train_nnls_h400_p95": 0.02,
        "train_nnls_h400_p99": 0.04654,
    }
    b3 = build_phase31_decoder("B3", seed=42)
    b4 = build_phase31_decoder("B4", seed=42, b4_consts=b4_consts)
    assert sum(p.numel() for p in b3.parameters()) == sum(p.numel() for p in b4.parameters()) == 21540

    feat = torch.randn((16, 131)) * 5.0
    hat = torch.ones((16,))
    s_t = torch.full((16,), 100, dtype=torch.long)
    comp = b4.forward_components(feat, hat, s_t, disable_residual=False)
    comp_off = b4.forward_components(feat, hat, s_t, disable_residual=True)

    assert float(comp["eps_full"][:, 499:].abs().max().item()) == 0.0
    assert float(comp["eps_full"].abs().max().item()) <= 0.04654 + 1e-6
    assert float((comp["delta_full"][:, 500:] - comp["delta_full"][:, 499:-1]).max().item()) <= 0.0
    assert float(comp_off["eps_full"].abs().max().item()) == 0.0


def test_phase31_mandatory_preflight_passes() -> None:
    """Verify all 7 Section 1 preflight gates pass strictly on CPU/CUDA with sealed test set."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False
    b4_consts = compute_train_only_b4_constants(p2b)
    pf = run_phase31_preflight(p2b, b4_consts, device)
    assert len(pf["rows"]) == 7
    assert all(r["status"] == "PASS" for r in pf["rows"])


def test_phase31_deliverables_gates_and_sealed_test() -> None:
    """Verify all Phase 3-1 deliverables, sealed test set, non-identifiability note, and B4 h>=500 monotonicity."""
    required = (
        "phase3_1_preflight.csv",
        "phase3_1_val_summary.csv",
        "phase3_1_horizon_summary.csv",
        "phase3_1_gates_and_bootstrap.csv",
        "phase3_1_behavior_audit.csv",
        "phase3_1_report.md",
    )
    for fn in required:
        p = OUT_DIR / fn
        assert p.is_file() and p.stat().st_size > 100, f"Missing/empty deliverable: {p}"

    md = (OUT_DIR / "phase3_1_report.md").read_text(encoding="utf-8")
    assert "test_accessed = False" in md
    assert "独立物理可辨识性" in md

    with (OUT_DIR / "phase3_1_val_summary.csv").open("r", encoding="utf-8") as f:
        vrows = list(csv.DictReader(f))
    assert len(vrows) == 10  # B1, B2, B3, B4, B4_nores x 2 seeds
    assert all(r["enc_hash_match"] == "True" and r["anc_hash_match"] == "True" for r in vrows)

    with (OUT_DIR / "phase3_1_behavior_audit.csv").open("r", encoding="utf-8") as f:
        brows = list(csv.DictReader(f))
    b4_h500 = [r for r in brows if r["section"] == "monotonicity_extrap" and r["arm"] == "B4" and r["region"] in ("real_h>=500", "post_eol_h>=500")]
    assert len(b4_h500) == 4
    assert all(float(r["rise_pct"]) == 0.0 for r in b4_h500)

    b4_int = [r for r in brows if r["section"] == "b4_internals"]
    assert len(b4_int) == 2 and all(float(r["eps_h500_max"]) == 0.0 for r in b4_int)

    with (OUT_DIR / "phase3_1_gates_and_bootstrap.csv").open("r", encoding="utf-8") as f:
        grows = [r for r in csv.DictReader(f) if r["comparison"] == "B4_vs_B3" and r["metric"] == "cell_change_mse"]
    cl_map = {r["group"]: (int(r["n_clusters"]), r["ci_status"]) for r in grows}
    assert cl_map["ALL"] == (93, "ok")
    assert cl_map["CALCE"] == (1, "degenerate_single_cluster")
