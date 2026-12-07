"""Tests for Phase 5-0 Stage 1: Causal 98-Step State Sequence Extraction,
Endpoint & Tamper Invariance of C2SeqPoolNet, Parameter Parity vs C3 Mamba2, and Stage-1 Deliverables.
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
from scripts.phase4_0.causal_multiprefix_features import PREFIX_GRID
from scripts.phase4_3.state_prior_closure import extract_initial_3cyc_24d, extract_latest_3cyc_24d
from scripts.phase5_0.causal_seq_models import (
    C2SeqPoolNet,
    STAGE1_ARMS,
    count_future_c3_mamba_params,
    extract_causal_state_sequence_v3_100,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

OUT_DIR = REPO_ROOT / "reports" / "phase5_0"
P43_DIR = REPO_ROOT / "reports" / "phase4_3"


def _slice_split(sp: dict, n: int = 8) -> dict:
    return {
        k: (v[:n].clone() if isinstance(v, torch.Tensor) else v[:n])
        for k, v in sp.items()
        if isinstance(v, (torch.Tensor, list, np.ndarray))
    }


def test_phase5_0_sealed_endpoint_parity_and_future_tamper_invariance() -> None:
    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    assert raw_meta["test_accessed"] is False

    sub_tr = _slice_split(p2b["train"], n=8)
    V_seq, V_val = extract_causal_state_sequence_v3_100(sub_tr)
    assert V_seq.shape == (8, 98, 24)
    assert bool(V_val.all())

    # Exact endpoint parity with Phase 4-3 v_3 & v_S
    v3_ref = extract_initial_3cyc_24d(sub_tr)
    assert np.array_equal(V_seq[:, 0, :], v3_ref, equal_nan=True)
    for S in PREFIX_GRID:
        vs_ref = extract_latest_3cyc_24d(sub_tr, S)
        assert np.array_equal(V_seq[:, S - 3, :], vs_ref, equal_nan=True)

    # Corrupt cycles > S and all labels -> V_seq[:, :S-2, :] and C2 forward_at_S MUST be bit-identical
    net = C2SeqPoolNet().eval()
    x_c1_fixed = torch.randn(8, 78)
    x_seq_t = torch.from_numpy(V_seq.astype(np.float32))
    m_seq_t = torch.from_numpy(V_val)

    for S in PREFIX_GRID:
        L_S = S - 2
        with torch.no_grad():
            pred_ref = net.forward_at_S(x_c1_fixed, x_seq_t[:, :L_S, :], m_seq_t[:, :L_S])

        tampered = _slice_split(p2b["train"], n=8)
        R_t = tampered["R"].clone()
        Rm_t = tampered["R_mask"].clone()
        R_t[:, S:, ...] = 999.0
        Rm_t[:, S:, ...] = False
        tampered["R"] = R_t
        tampered["R_mask"] = Rm_t
        tampered["soh_target"] = torch.full_like(tampered["soh_target"], -77.0)
        tampered["soh_label_valid"] = torch.zeros_like(tampered["soh_label_valid"])
        tampered["eol_cycle_number"] = torch.full_like(tampered["eol_cycle_number"], 2)

        V_seq_tam, V_val_tam = extract_causal_state_sequence_v3_100(tampered)
        assert np.array_equal(V_seq[:, :L_S, :], V_seq_tam[:, :L_S, :], equal_nan=True)
        assert np.array_equal(V_val[:, :L_S], V_val_tam[:, :L_S])
        with torch.no_grad():
            pred_tam = net.forward_at_S(
                x_c1_fixed,
                torch.from_numpy(V_seq_tam[:, :L_S, :].astype(np.float32)),
                torch.from_numpy(V_val_tam[:, :L_S]),
            )
        assert torch.equal(pred_ref, pred_tam)


def test_phase5_0_param_parity_c2_vs_proposed_c3() -> None:
    ps = count_future_c3_mamba_params()
    assert ps["c0_r2_params"] == 7396
    assert ps["c1_r3_params"] == 7396
    assert ps["c2_head_params"] == ps["c3_head_params"] == 8420
    enc_diff_pct = 100.0 * abs(ps["c2_seq_enc_params"] - ps["c3_mamba_enc_params"]) / ps["c3_mamba_enc_params"]
    tot_diff_pct = 100.0 * abs(ps["c2_total_params"] - ps["c3_total_params"]) / ps["c3_total_params"]
    assert enc_diff_pct < 2.0
    assert tot_diff_pct < 1.0


def test_phase5_0_stage1_deliverables_and_gate_integrity() -> None:
    expected = (
        "phase5_0_lodo_summary.csv",
        "phase5_0_paired_bootstrap.csv",
        "phase5_0_horizon_decomposition.csv",
        "phase5_0_compute_cost.csv",
        "phase5_0_seed_consistency.csv",
        "phase5_0_stage1_report.md",
    )
    for fname in expected:
        fp = OUT_DIR / fname
        assert fp.exists(), f"Missing deliverable: {fp}"
        assert fp.stat().st_size > 200, f"Empty deliverable: {fp}"

    assert (P43_DIR / "phase4_3_lodo_summary.csv").exists()

    with (OUT_DIR / "phase5_0_lodo_summary.csv").open("r", encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))
    # Stage 1 MUST execute ONLY C0, C1, C2 (NO C3/C4 execution)
    assert {r["arm"] for r in sum_rows} == set(STAGE1_ARMS)
    c0_all = next(r for r in sum_rows if r["scope"] == "LODO_ALL_578" and r["arm"] == "C0" and r["seed"] == "mean" and r["S"] == "ALL_S")
    c1_all = next(r for r in sum_rows if r["scope"] == "LODO_ALL_578" and r["arm"] == "C1" and r["seed"] == "mean" and r["S"] == "ALL_S")
    # Exact Phase 4-3 parity: R2[EE]=0.0021485, R3=0.0021006
    assert abs(float(c0_all["cell_chg_mse"]) - 0.0021485) < 1e-5
    assert abs(float(c1_all["cell_chg_mse"]) - 0.0021006) < 1e-5

    with (OUT_DIR / "phase5_0_compute_cost.csv").open("r", encoding="utf-8") as f:
        cost_rows = list(csv.DictReader(f))
    c3_row = next(r for r in cost_rows if r["arm"] == "C3_DenseMamba2_Spec")
    assert c3_row["status"] == "PROPOSED_STAGE2_NOT_RUN"

    with (OUT_DIR / "phase5_0_paired_bootstrap.csv").open("r", encoding="utf-8") as f:
        boot_rows = list(csv.DictReader(f))
    for scope, grp in (("LODO_578", "RWTH"), ("LODO_578", "UL_PUR"), ("VAL_183", "CALCE")):
        sub = [r for r in boot_rows if r["eval_scope"] == scope and r["group"] == grp]
        assert sub
        for r in sub:
            assert r["ci_status"] == "degenerate_single_cluster"
            assert math.isnan(float(r["ci95_rel_lo"]))
            assert math.isnan(float(r["ci95_rel_hi"]))

    with (OUT_DIR / "phase5_0_horizon_decomposition.csv").open("r", encoding="utf-8") as f:
        hz_rows = list(csv.DictReader(f))
    for r in hz_rows:
        assert abs((float(r["between_bias_mse"]) + float(r["within_demeaned_mse"])) - float(r["total_chg_mse"])) < 1e-5

    rep = (OUT_DIR / "phase5_0_stage1_report.md").read_text(encoding="utf-8")
    assert "Stage 1 Gate Decision" in rep
    assert "strict physical ICA" in rep
    assert "EXCL_STANFORD2_RWTH" in rep and "sensitivity" in rep.lower()
    assert "NOT EXECUTED" in rep
