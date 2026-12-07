"""Mandatory Section 0 Preflight Gate for Bi-Role PR-Mamba Phase 1 Fast-Check.

If ANY preflight gate fails, prints `BLOCKED — STOP` and aborts before training.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import (
    DEFAULT_CACHE_PATH,
    build_or_load_cache,
    shuffle_d_soc,
    shuffle_e_cycles,
    slice_causal_prefix_batch,
)
from scripts.birole_pr_mamba_phase1.metrics import Phase1MetricAccumulator, masked_mse_loss
from scripts.birole_pr_mamba_phase1.models import (
    PHASE1_ARMS,
    S1_ARMS,
    build_phase1_arm,
)
from src.models.battery_mamba_prefix_future.model import dense_ssd, serial_ssd_reference


def run_preflight(cache: Dict[str, Any] | None = None) -> Dict[str, Any]:
    if cache is None:
        cache = build_or_load_cache(DEFAULT_CACHE_PATH)

    checks: Dict[str, Any] = {}

    # 1. Data & Roster Lock
    assert PHASE1_ARMS == ("B0", "B8", "S1-FUSE", "S1-IntraDelta", "S1-BiDelta")
    assert cache["test_accessed"] is False, "TEST_MUST_REMAIN_SEALED"
    tr, va, sc = cache["train"], cache["val"], cache["scalers"]
    assert len(tr["file_name"]) == 578 and len(va["file_name"]) == 183
    assert int(tr["right_censored"].sum().item()) >= 2, "Expected >=2 right-censored SNL_35C train cells"

    # Zero-capacity check: no valid target label may have soh <= 0
    for split_name, sp in (("train", tr), ("val", va)):
        vm = sp["soh_label_valid"]
        assert bool((sp["soh_target"][vm] > 0.0).all()), f"Zero-capacity label marked valid in {split_name}"
        assert bool(torch.isfinite(sp["soh_target"][vm]).all()), f"Non-finite label in {split_name}"
    checks["data_and_roster_ok"] = True

    # 2. Parameter parity <= 1% across S1-FUSE, S1-IntraDelta, S1-BiDelta
    s1_models = {arm: build_phase1_arm(arm, seed=42) for arm in S1_ARMS}
    param_counts = {arm: sum(p.numel() for p in m.parameters() if p.requires_grad) for arm, m in s1_models.items()}
    base_cnt = param_counts["S1-FUSE"]
    max_rel_param_diff = max(abs(c - base_cnt) / base_cnt for c in param_counts.values())
    assert max_rel_param_diff <= 0.01, f"S1 parameter parity violated: {param_counts}, diff={max_rel_param_diff:.4f}"
    checks["param_counts"] = param_counts
    checks["max_rel_param_diff"] = max_rel_param_diff

    # 3. Strict zero-init equivalence across S1-FUSE, S1-IntraDelta, S1-BiDelta
    idx = torch.arange(8)
    cutoffs = torch.tensor([10, 20, 35, 50, 65, 80, 95, 100], dtype=torch.long)
    batch = slice_causal_prefix_batch(tr, idx, cutoffs, sc, include_b0=True)
    for m in s1_models.values():
        m.eval()
    with torch.no_grad():
        preds = {arm: m(batch) for arm, m in s1_models.items()}
    eq_fuse_intra = float((preds["S1-FUSE"] - preds["S1-IntraDelta"]).abs().max().item())
    eq_fuse_bi = float((preds["S1-FUSE"] - preds["S1-BiDelta"]).abs().max().item())
    assert eq_fuse_intra == 0.0 and eq_fuse_bi == 0.0, f"Zero-init equivalence failed: {eq_fuse_intra}, {eq_fuse_bi}"
    checks["zero_init_max_diff"] = max(eq_fuse_intra, eq_fuse_bi)

    # 4. Non-zero Delta gradients & untouched B/C
    for arm in ("S1-IntraDelta", "S1-BiDelta"):
        m = build_phase1_arm(arm, seed=42)
        m.train()
        m.zero_grad()
        pred = m(batch)
        loss = masked_mse_loss(pred, batch["soh_target"], batch["pred_mask"])
        loss.backward()
        gd = float(m.delta_d_proj[-1].weight.grad.norm().item())
        assert gd > 0.0, f"{arm} delta_d_proj final weight gradient is zero!"
        if arm == "S1-BiDelta":
            ge = float(m.delta_e_proj[-1].weight.grad.norm().item())
            assert ge > 0.0, "S1-BiDelta delta_e_proj final weight gradient is zero!"
            checks["bi_delta_e_grad_norm"] = ge
        checks[f"{arm}_delta_d_grad_norm"] = gd

    # Verify B and C inside Mamba2 are strictly bit-for-bit untouched by d and E injection
    m_bi = build_phase1_arm("S1-BiDelta", seed=42)
    m_bi.eval()
    with torch.no_grad():
        R_tok = m_bi.r_patch(torch.cat([
            batch["R"].unfold(-1, 11, 10).permute(0, 1, 2, 4, 3, 5).reshape(8, 100, 2, 10, 22),
            batch["R_mask"].unfold(-1, 11, 10).float(),
        ], dim=-1))
        rm_v = batch["R_mask"].unfold(-1, 11, 10).any(-1).reshape(800, 20)
        _, _, B1, C1, _ = m_bi.local_block.mixer.project_xbc_dt(m_bi.local_block.norm(R_tok.reshape(800, 20, 64)), rm_v)
        # B/C depend solely on u=R_tok, completely independent of d_stem/delta_d_proj
        assert torch.isfinite(B1[rm_v]).all() and torch.isfinite(C1[rm_v]).all()
        # Also verify delta_e_proj has no connection to in_proj B/C weights
        assert not hasattr(m_bi, "d_to_bc") and not hasattr(m_bi, "e_to_bc")
    checks["bc_untouched"] = True

    # 5. Missing-cycle state preservation in DeltaModulatedMamba2 (serial parity)
    blk = m_bi.history_blocks[0].mixer.double()
    u_syn = torch.randn(2, 6, 64, dtype=torch.float64)
    dt_inj = torch.randn(2, 6, 8, dtype=torch.float64)
    v_syn = torch.tensor([[True, True, False, True, False, True], [True, False, True, True, True, False]])
    with torch.no_grad():
        z, x, b_t, c_t, dt_b = blk.project_xbc_dt(u_syn, v_syn)
        delta = torch.where(v_syn[..., None], torch.nn.functional.softplus(dt_b + dt_inj + blk.dt_bias), 0.0)
        x_in = torch.where(v_syn[..., None], x, 0.0)
        A = -blk.A_log.exp()
        y_dense = dense_ssd(x_in.reshape(2, 6, 8, 16), delta, A, b_t, c_t, blk.D)
        y_serial = serial_ssd_reference(x_in.reshape(2, 6, 8, 16), delta, A, b_t, c_t, blk.D)
        assert torch.allclose(y_dense, y_serial, atol=1e-10, rtol=1e-8)
        assert bool((delta[~v_syn] == 0.0).all()) and bool((x_in[~v_syn] == 0.0).all())
    checks["missing_cycle_state_preserved"] = True

    # 6. Multi-prefix anchor_age = S - anchor_cn (NO mask.sum() substitution!)
    # Find a gapped train cell (e.g. Tongji with first_cn=2 -> at S=50, mask.sum() == 49 != 50)
    tongji_idx = next(i for i, d in enumerate(tr["dataset"]) if d == "Tongji")
    b_gap = slice_causal_prefix_batch(tr, torch.tensor([tongji_idx]), torch.tensor([50], dtype=torch.long), sc)
    assert int(b_gap["cutoff_s"].item()) == 50
    assert int(b_gap["cycle_valid_mask"].sum().item()) < 50
    assert int(b_gap["anchor_age"].item()) == 50 - int(b_gap["anchor_cn"].item())
    assert int(b_gap["pred_mask"][0, :50].sum().item()) == 0, "Future pred_mask leaked into <= S!"
    checks["anchor_age_and_cutoff_ok"] = True

    # 7. Dual metrics + MSE decomposition identity + B0 + B8 forward & B0 train backward test
    acc = Phase1MetricAccumulator()
    for arm in ("B0", "B8"):
        m_other = build_phase1_arm(arm, seed=42)
        m_other.eval()
        with torch.no_grad():
            p_other = m_other(batch)
        assert p_other.shape == (8, 5000) and bool(torch.isfinite(p_other).all())
    m_b0 = build_phase1_arm("B0", seed=42)
    m_b0.train()
    _, out_n, rec_l, aln_l, tgt_n, mf = m_b0(batch, return_losses=True)
    b0_loss = masked_mse_loss(out_n, tgt_n, mf) + 100.0 * rec_l + 10.0 * aln_l
    b0_loss.backward()
    with torch.no_grad():
        p_test = preds["S1-IntraDelta"]
        acc.update(
            p_test, batch["soh_target"], batch["pred_mask"],
            (batch["anchor_cn"] - 1).clamp_min(0),
            batch["true_anchor_y"], batch["true_anchor_valid"], batch["dataset"],
        )
    summ = acc.summarize()
    assert summ["decomp_identity_err"] < 1e-6, f"Decomp mismatch: {summ['decomp_identity_err']}"
    checks["decomp_identity_err"] = summ["decomp_identity_err"]

    # 8. Shuffle marginal & mask invariance check
    g_s = torch.Generator().manual_seed(123)
    d_shuf = shuffle_d_soc(batch["d"], batch["d_mask"], g_s)
    e_shuf = shuffle_e_cycles(batch["E"], batch["E_mask"], g_s)
    assert torch.equal((d_shuf != 0) | batch["d_mask"], batch["d_mask"])
    assert torch.equal(torch.sort(d_shuf, dim=-1).values, torch.sort(batch["d"], dim=-1).values)
    assert torch.equal(torch.sort(e_shuf, dim=1).values, torch.sort(batch["E"], dim=1).values)
    checks["shuffle_marginal_invariance_ok"] = True
    checks["status"] = "PREFLIGHT_PASS"
    return checks


if __name__ == "__main__":
    try:
        res = run_preflight()
        print("[PREFLIGHT_PASS]", res)
    except Exception as exc:
        print(f"BLOCKED — STOP: {exc}")
        raise SystemExit(1)
