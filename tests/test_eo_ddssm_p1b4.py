"""Unit tests for EO-DDSSM P1-B4 coverage audit, NoSin, KRH-NoKnee, and truncation invariance."""
from __future__ import annotations

import numpy as np
import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_p1b3 import core as b3_c
from scripts.eo_ddssm_p1b4.coverage_audit import split_indices
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2


def test_p1b4_split_disjoint_and_counts() -> None:
    r4_lock = p1a_c.read_json(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json") if hasattr(p1a_c, "read_json") else None
    if r4_lock is None:
        from scripts.shared_degradation_state_v1.data import read
        r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    expected = {"ISU_ILCC": (255, 59, 78), "MATR": (278, 64, 85)}
    for fold, (nf, ns, ne) in expected.items():
        pack = p1a_c.load_authenticated_source_role(fold, "train", r4_lock)
        fit, sel, ev, _ = split_indices(pack, fold)
        assert (len(fit), len(sel), len(ev)) == (nf, ns, ne)
        sf, ss, se = set(fit.tolist()), set(sel.tolist()), set(ev.tolist())
        assert not (sf & ss) and not (sf & se) and not (ss & se)


def test_p1b4_nosin_and_krh_no_knee_contracts() -> None:
    cal = obs_r2.load_fold_calibration("ISU_ILCC")
    m0 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=2024, time_mode="original", dynamics_mode="query")
    m1 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=2024, time_mode="no_sin", dynamics_mode="query")
    m2 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=2024, time_mode="original", dynamics_mode="krh_no_knee")

    assert m0.parameter_count() == 101459
    assert m1.parameter_count() == 101459
    qmlp_params = sum(p.numel() for p in m2.core.head.query_mlp.parameters() if p.requires_grad)
    assert qmlp_params == 10817
    assert m2.parameter_count() == 109974
    assert m2.parameter_count() - qmlp_params == 99157

    h = torch.randn(4, 128)
    a = torch.randn(4)
    t = torch.tensor([0.0, 0.05, 0.15, 0.5, 1.5], dtype=torch.float32)

    # NoSin equivalence
    tb = t.unsqueeze(0).expand(4, -1)
    tf = m0.core.head.build_time_features(tb).clone()
    tf[..., 2] = 0.0
    t0 = torch.zeros((4, 1), dtype=torch.float32)
    tf0 = m0.core.head.build_time_features(t0).clone()
    tf0[..., 2] = 0.0
    d_manual = (
        m0.core.head.query_mlp(torch.cat((h.unsqueeze(1).expand(-1, 5, -1), a.view(-1, 1, 1).expand(-1, 5, 1), tf), dim=-1)).squeeze(-1)
        - m0.core.head.query_mlp(torch.cat((h.unsqueeze(1), a.view(-1, 1, 1), tf0), dim=-1)).squeeze(-1)
    )
    d_c1 = r_mod.head_delta_at_t(m1.core.head, h, a, t, time_mode="no_sin")
    assert torch.allclose(d_manual, d_c1, atol=1e-6)

    # KRH math
    assert m2.krh is not None
    assert float(m2.krh.native_delta(h, a, t[:1]).abs().max().item()) == 0.0
    t_post = torch.tensor([0.15, 0.25, 1.0, 3.0], dtype=torch.float32)
    assert float(m2.krh.native_derivative(h, a, t_post).max().item()) <= 1e-7
    t_sm = torch.tensor([0.04, 0.10, 0.25, 1.2], dtype=torch.float32, requires_grad=True)
    ag = torch.autograd.grad(m2.krh.native_delta(h, a, t_sm).sum(), t_sm)[0]
    an = m2.krh.native_derivative(h, a, t_sm).sum(dim=0)
    assert float((ag - an).abs().max().item()) < 2e-6


def test_p1b4_post_truncation_invariance() -> None:
    from scripts.shared_degradation_state_v1.data import read
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    raw = p1a_c.load_authenticated_source_role("ISU_ILCC", "train", r4_lock)
    fit, _, _, _ = split_indices(raw, "ISU_ILCC")
    p_orig = b3_c.build_truncated_subpack(raw, fit[:16], 680)
    corr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    q_rec = np.asarray(corr["query_records"], dtype=np.int64)
    corr["target_encoded"][:, 680:] = 999.0
    corr["loss_mask"][:, 680:] = True
    corr["query_targets"][:, q_rec > 680] = -999.0
    corr["query_loss_mask"][:, q_rec > 680] = True
    p_corr = b3_c.build_truncated_subpack(corr, fit[:16], 680)
    for k in p_orig:
        assert np.array_equal(p_orig[k], p_corr[k])
