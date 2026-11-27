"""Focused unit tests for EO-DDSSM P1-A + P2-A switches, dual target gate, and feature invariance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.eo_ddssm_p1a_p2a import common as c
from scripts.eo_ddssm_p1a_p2a import p1_runner as p1r
from scripts.eo_ddssm_p1a_p2a import p2_features as pf
from scripts.eo_ddssm_p1a_p2a import p2_runner as p2r


def test_p1_arm_definitions_2x2_complete() -> None:
    assert len(c.P1_ARMS) == 4
    pairs = {(a["D"], a["V"]): a["arm"] for a in c.P1_ARMS}
    assert pairs == {
        (1, 1): "M10-Control",
        (0, 1): "M10-NoFeedbackReadout",
        (1, 0): "M10-NoVoltageLoss",
        (0, 0): "M10-DoubleOff",
    }
    for a in c.P1_ARMS:
        assert a["zero_feedback_channels"] is (a["D"] == 0)
        assert a["use_voltage_loss"] is (a["V"] == 1)


def test_source_only_role_guard_rejects_target() -> None:
    c.verify_source_only_role("train")
    c.verify_source_only_role("val")
    with pytest.raises(PermissionError):
        c.verify_source_only_role("test")
    with pytest.raises(PermissionError):
        c.verify_source_only_role("target")


def test_dual_target_gate_blocks_when_p1_or_p2_unsealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock_p = tmp_path / "EXECUTION_LOCK.json"
    pf_p = tmp_path / "P1_PREFLIGHT_RECEIPT.json"
    seal_p = tmp_path / "P1_SOURCE_SELECTIONS_SEALED.json"
    p2_rec_p = tmp_path / "P2_SOURCE_ONLY_RECEIPT.json"
    p2_dec_p = tmp_path / "P2_DECISION.json"

    lock_sha = c.write_json(lock_p, {"spec_version": c.SPEC_VERSION})
    c.write_json(pf_p, {"status": "PASS"})
    monkeypatch.setattr(p1r, "LOCK_PATH", lock_p)
    monkeypatch.setattr(p1r, "PREFLIGHT_PATH", pf_p)
    monkeypatch.setattr(p1r, "SEAL_PATH", seal_p)
    monkeypatch.setattr(p1r, "P2_RECEIPT_PATH", p2_rec_p)
    monkeypatch.setattr(p1r, "P2_DECISION_PATH", p2_dec_p)

    # Missing P1 seal -> blocked
    with pytest.raises(PermissionError):
        p1r._verify_dual_target_gate()

    # Valid P1 seal, missing P2 receipt -> blocked
    c.write_json(
        seal_p,
        {"status": "ALL_16_SOURCE_SELECTED", "lock_sha256": lock_sha, "units": {f"u{i}": {} for i in range(16)}},
    )
    with pytest.raises(PermissionError):
        p1r._verify_dual_target_gate()

    # P2 receipt with nonzero target_reads -> blocked
    c.write_json(p2_rec_p, {"status": "COMPLETE", "target_reads": 1, "backbone_updates": 0})
    c.write_json(p2_dec_p, {"decision": "HOLD"})
    with pytest.raises(PermissionError):
        p1r._verify_dual_target_gate()

    # Both P1 and P2 validly sealed -> gate opens
    c.write_json(p2_rec_p, {"status": "COMPLETE", "target_reads": 0, "backbone_updates": 0})
    got = p1r._verify_dual_target_gate()
    assert got[1] == lock_sha


def test_p1_microbatch_loss_v0_excludes_voltage_from_autograd() -> None:
    q = torch.zeros((2, 128), requires_grad=True)
    a = torch.zeros((2,), requires_grad=True)
    v_prior = torch.ones((2, 100, 2, 150), requires_grad=True)
    targets = {
        "q_target": torch.zeros((2, 128)),
        "q_mask": torch.ones((2, 128), dtype=torch.bool),
        "a100_target": torch.zeros((2,)),
        "a100_mask": torch.ones((2,), dtype=torch.bool),
        "aK_target": torch.zeros((2,)),
        "aK_mask": torch.ones((2,), dtype=torch.bool),
        "v_target": torch.zeros((2, 100, 2, 150)),
        "v_mask": torch.ones((2, 100, 2, 150), dtype=torch.bool),
    }
    denoms = {"q_den": 256, "a_den100": 2, "a_denK": 2, "v_den": 60000}

    # V=0: v_prior receives exact None gradient
    out_v0 = c.compute_p1_microbatch_losses(
        {"queries": q, "anchor": a}, {"queries": q, "anchor": a}, v_prior, targets, denoms, use_voltage_loss=False
    )
    assert float(out_v0["L_aux_V"].item()) == 0.0
    assert float(out_v0["L_V_unweighted"].item()) > 0.0
    (g_v0,) = torch.autograd.grad(out_v0["L_total"], (v_prior,), allow_unused=True)
    assert g_v0 is None

    # V=1: v_prior receives nonzero gradient
    out_v1 = c.compute_p1_microbatch_losses(
        {"queries": q, "anchor": a}, {"queries": q, "anchor": a}, v_prior, targets, denoms, use_voltage_loss=True
    )
    assert float(out_v1["L_aux_V"].item()) > 0.0
    (g_v1,) = torch.autograd.grad(out_v1["L_total"], (v_prior,), allow_unused=True)
    assert g_v1 is not None and float(g_v1.norm().item()) > 0.0


def test_p2_standardizer_stabilization_and_ridge_unpenalized_intercept() -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(50, 4))
    # Col 1 has < min_finite samples; Col 2 has FP32-level noise std ~1e-7
    X_tr[3:, 1] = np.nan
    X_tr[:, 2] = 1.0 + 1e-7 * rng.normal(size=(50,))
    mu, sd = pf.fit_inner_standardizer(X_tr, min_finite=10, std_floor=1e-2)
    assert sd[1] == 1.0
    assert sd[2] == pytest.approx(1e-2)

    # Unpenalized intercept invariance under constant target shift
    y0 = 0.90 + 0.05 * X_tr[:, 0]
    w0, b0 = p2r._fit_ridge_unpenalized_intercept(X_tr[:, [0, 3]], y0, alpha=0.01)
    w1, b1 = p2r._fit_ridge_unpenalized_intercept(X_tr[:, [0, 3]], y0 + 5.0, alpha=0.01)
    assert np.allclose(w0, w1, atol=1e-12)
    assert (b1 - b0) == pytest.approx(5.0, abs=1e-12)


def test_asymmetric_decision_table_never_lets_a_veto_b() -> None:
    def _mk(gain: float, pos: int) -> dict:
        return {
            "ISU_ILCC": {"gain_V_cond_S0": {"equal_domain_gain": gain, "positive_domains": pos, "total_domains": 9}},
            "MATR": {"gain_V_cond_S0": {"equal_domain_gain": gain, "positive_domains": pos, "total_domains": 9}},
        }

    # B positive & stable, A negative -> MUST retain direction, NOT reject!
    res = p2r._evaluate_asymmetric_decision(_mk(0.01, 7), _mk(-0.005, 2), "gain_V_cond_S0")
    assert res["decision"] == "RETAIN_DIRECTION_EXPOSED_BACKBONE_MAY_MASK_GAIN"

    # B negative, A positive -> conditional only, do not promote directly
    res2 = p2r._evaluate_asymmetric_decision(_mk(-0.001, 3), _mk(0.01, 7), "gain_V_cond_S0")
    assert res2["decision"] == "CONDITIONAL_ON_EXPOSED_BACKBONE_ONLY_DO_NOT_PROMOTE_DIRECTLY"
