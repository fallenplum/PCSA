"""Regression & pre-registration tests for Bi-Role PR-Mamba Phase 0-R."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import (
    PREFIX_LEN,
    S1_ARMS,
    align_prefix_by_cycle_number,
    build_b0_causal_model_inputs,
    build_s1_causal_model_inputs,
    build_v10_reconstructed_soh_labels,
    select_s1_arm_inputs,
)
from scripts.self_reference_selection.model import selection_kernel
from src.models.battery_mamba_prefix_future.model import dense_ssd, serial_ssd_reference

OUT_DIR = REPO_ROOT / "reports" / "birole_pr_mamba_phase0r_audit"
VENDORED_BMF = REPO_ROOT / "baselines" / "BatteryMFormer"


def _make_shifted_gapped_battery(start_cn: int = 2, skip_cns: tuple[int, ...] = (5, 50), n_raw: int = 120) -> dict:
    rng = np.random.default_rng(11)
    cycles = []
    cn = start_cn
    for k in range(n_raw):
        while cn in skip_cns:
            cn += 1
        qd_cap = 1.08 - 0.0028 * cn  # reaches <= 0.88 around cn=100, <= 0.80 around cn=130
        if qd_cap < 0.70:
            qd_cap = 0.70
        qc_arr = np.linspace(0.0, qd_cap * 1.005, 20)
        qd_arr = np.linspace(0.0, qd_cap, 20)
        v = np.concatenate([
            np.linspace(3.0, 4.2, 20) + 0.001 * cn + rng.normal(0.0, 1e-4, 20),
            np.linspace(4.15, 2.8, 20) - 0.0015 * cn + rng.normal(0.0, 1e-4, 20),
        ])
        cur = np.concatenate([np.full(20, 1.0 + 0.004 * (k % 5)), np.full(20, -1.5)])
        qc = np.concatenate([qc_arr, np.full(20, qc_arr[-1])])
        qd = np.concatenate([np.zeros(20), qd_arr])
        t = np.linspace(0.0, 3600.0, 40)
        cycles.append({
            "cycle_number": cn,
            "voltage_in_V": v.tolist(),
            "current_in_A": cur.tolist(),
            "charge_capacity_in_Ah": qc.tolist(),
            "discharge_capacity_in_Ah": qd.tolist(),
            "time_in_s": t.tolist(),
        })
        cn += 1
    return {"nominal_capacity_in_Ah": 1.1, "SOC_interval": [0.0, 1.0], "cycle_data": cycles}


def test_inherited_ssd_fp64_column_delta_j() -> None:
    """Inherit Phase 0 FP64 parity test (atol=1e-10, rtol=1e-8) and row-index negative control."""
    g = torch.Generator().manual_seed(99)
    B, L, H, P, N = 2, 14, 4, 8, 6
    x = torch.randn(B, L, H, P, dtype=torch.float64, generator=g)
    dt = torch.rand(B, L, H, dtype=torch.float64, generator=g) * 1.5 + 0.05
    A = -torch.rand(H, dtype=torch.float64, generator=g) * 2.0 - 0.1
    Bm = torch.randn(B, L, N, dtype=torch.float64, generator=g)
    Cm = torch.randn(B, L, N, dtype=torch.float64, generator=g)
    D = torch.randn(H, dtype=torch.float64, generator=g)

    yd = dense_ssd(x, dt, A, Bm, Cm, D)
    ys = serial_ssd_reference(x, dt, A, Bm, Cm, D)
    K = selection_kernel(dt, A, Bm, Cm)
    yk = (K @ x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3) + x * D[None, None, :, None]

    assert torch.allclose(yd, ys, atol=1e-10, rtol=1e-8)
    assert torch.allclose(yk, ys, atol=1e-10, rtol=1e-8)

    # Row-index Delta_t negative control must fail cleanly
    cum = (dt * A).permute(0, 2, 1).cumsum(-1)
    causal = torch.ones(L, L, dtype=torch.bool).tril()
    decay = (cum[..., :, None] - cum[..., None, :]).masked_fill(~causal, -torch.inf).exp()
    K_wrong = decay * (Cm @ Bm.transpose(-1, -2))[:, None] * dt.permute(0, 2, 1)[:, :, :, None]
    y_wrong = (K_wrong @ x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3) + x * D[None, None, :, None]
    assert (y_wrong - ys).abs().max().item() > 1e-1


def test_true_cycle_number_alignment_fixes_shift_and_gaps() -> None:
    """Cycles with cycle_number > S must never enter prefix S, and missing slots stay masked."""
    b = _make_shifted_gapped_battery(start_cn=2, skip_cns=(5, 50), n_raw=120)
    # Note: because start_cn=2 and 5, 50 are skipped, raw index 99 has cycle_number=103!
    assert b["cycle_data"][99]["cycle_number"] == 103

    al = align_prefix_by_cycle_number("Tongji_test.pkl", b, cutoff_s=100)
    assert al["max_observed_cn_in_prefix"] == 100
    assert al["anchor_mode"] == "exact_c100"
    assert al["anchor_cycle_number"] == 100
    # Unobserved slots c=1 (idx 0), c=5 (idx 4), c=50 (idx 49) must be invalid
    assert not al["cycle_valid_mask"][0]
    assert not al["cycle_valid_mask"][4]
    assert not al["cycle_valid_mask"][49]
    assert al["n_missing_in_prefix"] == 3

    # Verify V10 EOL truncation stops at exact crossing index <= 0.8 (not off-by-1 slice)
    lbl = build_v10_reconstructed_soh_labels("Tongji_test.pkl", b)
    assert lbl["label_version"] == "V10_reconstructed_soh"
    assert lbl["soh"][-1] <= 0.8
    assert np.all(lbl["soh"][:-1] > 0.8)

    # Verify adjacent-raw spike hold does not avalanche after a permanent regime drop
    from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import _causal_spike_hold
    seq = [1.0, 0.85, 0.84, 0.83, 0.78]
    fixed, spiked = _causal_spike_hold(seq, max_drop=0.03)
    assert spiked == [1, 4]
    assert fixed == [1.0, 1.0, 0.84, 0.83, 0.83]


def test_end_to_end_future_tampering_b0_and_s1_pipelines() -> None:
    """Mutating cycles with cycle_number > S leaves B0 & S1 model inputs + B0 eval bit-exact."""
    orig = _make_shifted_gapped_battery(start_cn=2, skip_cns=(5, 50), n_raw=120)
    age_emb = np.ones((1, 1024), dtype=np.float32) * 0.25

    bmf_root = str(VENDORED_BMF)
    sys.path.insert(0, bmf_root)
    try:
        from models.BatteryMFormer import Model as BMFModel
        cfg = SimpleNamespace(
            seq_len=1, top_k=2, early_cycle_threshold=100, pred_len=5000,
            d_model=16, d_ff=16, d_ffs=16, d_llm=1024, n_heads=2,
            e_layers=1, e_layers2=1, d_layers=1, dropout=0.0,
            kernel_size=10, activation="gelu", factor=1,
            charge_discharge_length=300, k_dim=16, enc_in=3,
            num_query=4, cnn_channels=4, stride=10, num_slots=8,
            temperature=1.0, num_segments=10,
        )
        torch.manual_seed(0)
        bmf = BMFModel(cfg).eval()
    finally:
        if bmf_root in sys.path:
            sys.path.remove(bmf_root)

    for cutoff_s in (20, 50, 100):
        tampered = _make_shifted_gapped_battery(start_cn=2, skip_cns=(5, 50), n_raw=120)
        for cyc in tampered["cycle_data"]:
            if int(cyc["cycle_number"]) > cutoff_s:
                cyc["voltage_in_V"] = [999.0] * 40
                cyc["current_in_A"] = [-888.0] * 40
                cyc["discharge_capacity_in_Ah"] = [777.0] * 40
        tampered["cycle_data"].append({
            "cycle_number": cutoff_s + 250,
            "voltage_in_V": [float("nan")] * 10,
            "current_in_A": [100.0] * 10,
            "charge_capacity_in_Ah": [50.0] * 10,
            "discharge_capacity_in_Ah": [50.0] * 10,
            "time_in_s": [0.0] * 10,
        })

        b0_a = build_b0_causal_model_inputs("Tongji_test.pkl", orig, age_emb, cutoff_s=cutoff_s, max_slots=PREFIX_LEN)
        b0_b = build_b0_causal_model_inputs("Tongji_test.pkl", tampered, age_emb, cutoff_s=cutoff_s, max_slots=PREFIX_LEN)
        for k in b0_a:
            assert torch.equal(b0_a[k], b0_b[k]), f"B0 input mismatch on {k} at S={cutoff_s}"

        with torch.no_grad():
            o1 = bmf(
                b0_a["cycle_curve_data"], b0_a["curve_attn_mask"],
                soh_trajectory=torch.zeros(1, 5000), trajectory_mask=torch.ones(1, 5000),
                aging_condition_embedding=b0_a["aging_condition_embedding"],
                soc_input=b0_a["soc_input"], soh_input=b0_a["soh_input"],
                cycle_level_features=b0_a["cycle_level_features"],
            )
            o2 = bmf(
                b0_b["cycle_curve_data"], b0_b["curve_attn_mask"],
                soh_trajectory=torch.full((1, 5000), 999.0), trajectory_mask=torch.zeros(1, 5000),
                aging_condition_embedding=b0_b["aging_condition_embedding"],
                soc_input=b0_b["soc_input"], soh_input=b0_b["soh_input"],
                cycle_level_features=b0_b["cycle_level_features"],
            )
        assert torch.equal(o1, o2)

        s1_a = build_s1_causal_model_inputs("Tongji_test.pkl", orig, cutoff_s=cutoff_s, max_slots=PREFIX_LEN)
        s1_b = build_s1_causal_model_inputs("Tongji_test.pkl", tampered, cutoff_s=cutoff_s, max_slots=PREFIX_LEN)
        for arm in S1_ARMS:
            aa = select_s1_arm_inputs(s1_a, arm)
            ab = select_s1_arm_inputs(s1_b, arm)
            assert list(aa.keys()) == list(ab.keys())
            for k in aa:
                assert torch.equal(aa[k], ab[k]), f"S1 arm {arm} mismatch on {k} at S={cutoff_s}"


def test_s1_fuse_and_s1_intradelta_strict_identical_input_no_E() -> None:
    """Lock S1-FUSE and S1-IntraDelta to 100% identical [R, d] inputs without E."""
    b = _make_shifted_gapped_battery(start_cn=1, skip_cns=(), n_raw=105)
    s1 = build_s1_causal_model_inputs("MATR_test.pkl", b, cutoff_s=100, max_slots=100)
    fuse_in = select_s1_arm_inputs(s1, "S1-FUSE")
    intra_in = select_s1_arm_inputs(s1, "S1-IntraDelta")
    intra_alias = select_s1_arm_inputs(s1, "S1-IntraΔ")
    bi_in = select_s1_arm_inputs(s1, "S1-BiDelta")

    assert set(fuse_in.keys()) == set(intra_in.keys()) == set(intra_alias.keys())
    assert "E" not in fuse_in and "E_mask" not in fuse_in
    assert "d" in fuse_in and "d_mask" in fuse_in
    for k in fuse_in:
        assert torch.equal(fuse_in[k], intra_in[k])
    assert "E" in bi_in and "E_mask" in bi_in


def test_phase0r_deliverables_manifest_exclusivity_and_sealed_test() -> None:
    """Verify exact 4 Phase 0-R deliverables, counts, exclusivity, sealed test, and pre-registration text."""
    expected = {"phase0r_audit.md", "split_manifest.csv", "denominator_anchor.csv", "phase0r_role_statistics.csv"}
    actual = {p.name for p in OUT_DIR.iterdir()}
    assert actual == expected, f"Expected exact 4 files, got {actual}"

    with (OUT_DIR / "split_manifest.csv").open("r", encoding="utf-8") as f:
        m_rows = list(csv.DictReader(f))
    assert len(m_rows) == 979

    # Missing counts: MICH_EXP 9/0/3, XJTU 15/8/0
    miss_mich_exp = Counter(r["split"] for r in m_rows if r["subdataset"] == "MICH_EXP" and r["local_v10_present"] != "True")
    miss_xjtu = Counter(r["split"] for r in m_rows if r["subdataset"] == "XJTU" and r["local_v10_present"] != "True")
    assert (miss_mich_exp["train"], miss_mich_exp["val"], miss_mich_exp["test"]) == (9, 0, 3)
    assert (miss_xjtu["train"], miss_xjtu["val"], miss_xjtu["test"]) == (15, 8, 0)

    elig = [r for r in m_rows if r["eligible_for_phase1"] == "True"]
    shas = [r["pkl_sha256"] for r in elig]
    assert len(shas) == len(set(shas)) > 900

    conds_by_sp = {sp: {r["aging_condition_id"] for r in m_rows if r["split"] == sp} for sp in ("train", "val", "test")}
    assert len(conds_by_sp["train"] & conds_by_sp["val"]) == 0
    assert len(conds_by_sp["train"] & conds_by_sp["test"]) == 0
    assert len(conds_by_sp["val"] & conds_by_sp["test"]) == 0

    with (OUT_DIR / "denominator_anchor.csv").open("r", encoding="utf-8") as f:
        d_rows = list(csv.DictReader(f))
    assert len(d_rows) == 979
    for r in d_rows:
        assert r["label_version"] == "V10_reconstructed_soh"
        if r["split"] == "test":
            assert r["y_100_v10_reconstructed"] == ""
            assert r["err_a100_minus_y100"] == ""
            assert r["y_100_source"] == "sealed_test"
        if r["eligible_for_phase1"] == "True":
            assert r["anchor_mode"] == "exact_c100"

    with (OUT_DIR / "phase0r_role_statistics.csv").open("r", encoding="utf-8") as f:
        r_rows = list(csv.DictReader(f))
    d_train = [r for r in r_rows if r["split_scope"] == "train" and r["role"] == "intra_d"]
    assert {r["feature_name"] for r in d_train} == {"dV_charge", "dV_discharge"}
    assert all(r["is_gate_basis"] == "True" and r["train_gate_pass"] == "True" for r in d_train)
    assert all(r["vetoes_d"] == "False" for r in r_rows if r["role"] == "cross_E")

    md_text = (OUT_DIR / "phase0r_audit.md").read_text(encoding="utf-8")
    assert "PHASE0R_READY — STOP" in md_text
    assert "Intra-CONDITIONAL-GO" in md_text
    assert "S1-FUSE" in md_text and "S1-IntraΔ" in md_text
    assert "V10_reconstructed_soh" in md_text
