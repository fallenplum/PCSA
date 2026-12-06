"""Regression & gate verification tests for Bi-Role PR-Mamba Phase 0 Audit."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase0.run_phase0_audit import (
    OUT_DIR,
    VENDORED_BMF,
    audit_ssd_numerical_fp64,
    extract_prefix_features,
    strict_json_dumps,
)
from scripts.self_reference_selection.model import selection_kernel
from src.models.battery_mamba_prefix_future.model import dense_ssd, serial_ssd_reference


def test_ssd_fp64_non_constant_delta_parity() -> None:
    """Verify selection_kernel, dense_ssd, and serial_ssd_reference use column index Delta_j."""
    res = audit_ssd_numerical_fp64()
    assert res["passed"], f"SSD FP64 parity check failed: {res}"
    assert res["max_dense_vs_serial"] < 1e-10
    assert res["max_kernel_vs_serial"] < 1e-10
    assert res["max_kernel_vs_dense"] < 1e-10
    assert res["max_wrong_row_delta_t_error"] > 1e-2

    # Additional explicit check on single batch non-constant dt
    g = torch.Generator().manual_seed(123)
    B, L, H, P, N = 2, 10, 4, 8, 5
    x = torch.randn(B, L, H, P, dtype=torch.float64, generator=g)
    dt = torch.linspace(0.05, 1.5, B * L * H, dtype=torch.float64).reshape(B, L, H)
    A = -torch.tensor([0.2, 0.5, 1.0, 1.7], dtype=torch.float64)
    Bm = torch.randn(B, L, N, dtype=torch.float64, generator=g)
    Cm = torch.randn(B, L, N, dtype=torch.float64, generator=g)
    D = torch.randn(H, dtype=torch.float64, generator=g)

    y_dense = dense_ssd(x, dt, A, Bm, Cm, D)
    y_serial = serial_ssd_reference(x, dt, A, Bm, Cm, D)
    K = selection_kernel(dt, A, Bm, Cm)
    y_kernel = (K @ x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3) + x * D[None, None, :, None]

    assert torch.allclose(y_dense, y_serial, atol=1e-10, rtol=1e-8)
    assert torch.allclose(y_kernel, y_serial, atol=1e-10, rtol=1e-8)
    assert torch.allclose(y_kernel, y_dense, atol=1e-10, rtol=1e-8)


def _make_synthetic_battery(n_cycles: int = 120) -> dict:
    rng = np.random.default_rng(7)
    cycles = []
    for k in range(1, n_cycles + 1):
        qd_cap = 1.05 - 0.0015 * k
        qc_arr = np.linspace(0.0, qd_cap * 1.01, 20)
        qd_arr = np.linspace(0.0, qd_cap, 20)
        v_chg = np.linspace(3.0, 4.2, 20) + 0.001 * k + rng.normal(0.0, 1e-4, 20)
        v_dis = np.linspace(4.15, 2.8, 20) - 0.0015 * k + rng.normal(0.0, 1e-4, 20)
        v = np.concatenate([v_chg, v_dis])
        cur = np.concatenate([np.full(20, 1.0 + 0.005 * (k % 5)), np.full(20, -1.5)])
        qc = np.concatenate([qc_arr, np.full(20, qc_arr[-1])])
        qd = np.concatenate([np.zeros(20), qd_arr])
        t = np.linspace(0.0, 3600.0, 40)
        cycles.append({
            "cycle_number": k,
            "voltage_in_V": v.tolist(),
            "current_in_A": cur.tolist(),
            "charge_capacity_in_Ah": qc.tolist(),
            "discharge_capacity_in_Ah": qd.tolist(),
            "time_in_s": t.tolist(),
        })
    return {"nominal_capacity_in_Ah": 1.1, "SOC_interval": [0.0, 1.0], "cycle_data": cycles}


def test_prefix_future_tampering_invariance() -> None:
    """Mutating cycles after S+1 must leave PhysicsAnchor, d, and E bit-for-bit identical."""
    orig = _make_synthetic_battery(n_cycles=120)
    for cutoff_s in (20, 50, 100):
        tampered = _make_synthetic_battery(n_cycles=120)
        for idx in range(cutoff_s, len(tampered["cycle_data"])):
            tampered["cycle_data"][idx]["voltage_in_V"] = [999.0] * 40
            tampered["cycle_data"][idx]["current_in_A"] = [-999.0] * 40
            tampered["cycle_data"][idx]["discharge_capacity_in_Ah"] = [888.0] * 40
        f1 = extract_prefix_features(orig, cutoff_s=cutoff_s, is_rwth=False)
        f2 = extract_prefix_features(tampered, cutoff_s=cutoff_s, is_rwth=False)

        if np.isnan(f1["a_100"]):
            assert np.isnan(f2["a_100"])
        else:
            assert f1["a_100"] == f2["a_100"]

        for key in ("dV_charge", "dV_discharge", "dI_charge_cnorm", "dI_discharge_cnorm"):
            a1, a2 = f1["d"][key], f2["d"][key]
            m1, m2 = np.isfinite(a1), np.isfinite(a2)
            assert np.array_equal(m1, m2)
            assert np.array_equal(a1[m1], a2[m2])

        for key in f1["E"]:
            m1, m2 = f1["E_mask"][key], f2["E_mask"][key]
            assert np.array_equal(m1, m2)
            assert np.array_equal(f1["E"][key][m1], f2["E"][key][m2])


def test_batterymformer_eval_future_label_isolation() -> None:
    """Official BatteryMFormer eval() output must not depend on future soh_trajectory or mask."""
    bmf_root = str(VENDORED_BMF)
    sys.path.insert(0, bmf_root)
    try:
        from models.BatteryMFormer import Model as BMFModel
        cfg = SimpleNamespace(
            seq_len=1, top_k=2, early_cycle_threshold=100, pred_len=5000,
            d_model=16, d_ff=16, d_ffs=16, d_llm=32, n_heads=2,
            e_layers=1, e_layers2=1, d_layers=1, dropout=0.0,
            kernel_size=10, activation="gelu", factor=1,
            charge_discharge_length=300, k_dim=16, enc_in=3,
            num_query=4, cnn_channels=4, stride=10, num_slots=8,
            temperature=1.0, num_segments=10,
        )
        torch.manual_seed(0)
        model = BMFModel(cfg)
        model.eval()
        B, L, FL = 2, 100, 300
        curves = torch.randn(B, L, 3, FL)
        curve_mask = torch.ones(B, L)
        soc = torch.rand(B, L, FL)
        soh_in = torch.rand(B, L, 1)
        cyc_feat = torch.rand(B, L, 2)
        age_emb = torch.randn(B, 1, 32)
        with torch.no_grad():
            o1 = model(curves, curve_mask, soh_trajectory=torch.zeros(B, 5000), trajectory_mask=torch.ones(B, 5000), aging_condition_embedding=age_emb, soc_input=soc, soh_input=soh_in, cycle_level_features=cyc_feat)
            o2 = model(curves, curve_mask, soh_trajectory=torch.full((B, 5000), 999.0), trajectory_mask=torch.zeros(B, 5000), aging_condition_embedding=age_emb, soc_input=soc, soh_input=soh_in, cycle_level_features=cyc_feat)
        assert torch.equal(o1, o2)
    finally:
        if bmf_root in sys.path:
            sys.path.remove(bmf_root)


def test_phase0_deliverables_and_rfc8259_compliance() -> None:
    """Verify exact 3 output files exist, test labels remain sealed, and strict JSON rejects NaN."""
    expected = {"phase0_audit.md", "phase0_denominator_anchor.csv", "phase0_role_statistics.csv"}
    actual = {p.name for p in OUT_DIR.iterdir()}
    assert actual == expected, f"Expected exact 3 files, got {actual}"

    with (OUT_DIR / "phase0_denominator_anchor.csv").open("r", encoding="utf-8") as f:
        anchor_rows = list(csv.DictReader(f))
    assert len(anchor_rows) == 979
    test_rows = [r for r in anchor_rows if r["split"] == "test"]
    assert len(test_rows) == 174
    for r in test_rows:
        assert r["y_100_eval"] == ""
        assert r["err_a100_minus_y100"] == ""
        assert r["y_100_source"] == "sealed_test"

    with (OUT_DIR / "phase0_role_statistics.csv").open("r", encoding="utf-8") as f:
        role_rows = list(csv.DictReader(f))
    assert len(role_rows) >= 24

    audit_text = (OUT_DIR / "phase0_audit.md").read_text(encoding="utf-8")
    assert "PHASE0_BLOCKED — STOP" in audit_text or "PHASE0_COMPLETE — STOP" in audit_text

    # Strict RFC-8259 JSON compliance check
    assert strict_json_dumps({"missing": None, "ok": 1.0}) == '{\n  "missing": null,\n  "ok": 1.0\n}'
    with pytest.raises(ValueError):
        strict_json_dumps({"bad": float("nan")})
