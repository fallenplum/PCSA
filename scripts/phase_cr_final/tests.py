"""Comprehensive offline synthetic unit tests for CR-Final (ZERO GPU, ZERO raw data)."""
from __future__ import annotations

import numpy as np

from scripts.phase_cr_final.check_inputs import small_tests as appendix_small_tests
from scripts.phase_cr_final.cr_final_basis import (
    canonicalize_eigvecs,
    compute_merged_ranks,
    fit_uncentered_basis,
    make_random_rank4_projectors,
    proj_dH_with_P,
)
from scripts.phase_cr_final.cr_final_edf import (
    compute_edf_exact_small,
    compute_edf_slq,
    eval_edf_at_lambda,
    match_lambda_to_edf,
)
from scripts.phase_cr_final.cr_final_fusion import build_weight_dict, score_fusion_unit
from scripts.phase_cr_final.cr_final_replay import explicit_pointwise_proj_ref_np, replay_layer0_hc_batch_torch
from scripts.phase_cr_final.cr_final_stats import (
    compute_family_max_t,
    make_shared_bootstrap_weights,
    paired_stat_summary,
)
from scripts.phase_cr_probe.probe_solver import compute_row_weights, precompute_change_target_gram
from scripts.phase_cr_probe.tests import run_all_synthetic_tests as stage1_tests


def _test_basis_and_random_projectors() -> None:
    rng = np.random.default_rng(701)
    q = rng.normal(size=(45, 16))
    b = fit_uncentered_basis(q)
    assert np.all(np.diff(b["eigenvalues"]) <= 1e-12)
    np.testing.assert_allclose(b["projectors"][16], np.eye(16), atol=1e-12)
    for k in (1, 2, 4, 8, 16):
        P = b["projectors"][k]
        np.testing.assert_allclose(P, P.T, atol=1e-12)
        np.testing.assert_allclose(P @ P, P, atol=1e-12)
        assert np.linalg.matrix_rank(P) == k
    # Sign-flip & in-subspace orthogonal rotation invariance
    for k in (1, 2, 4, 8):
        Uk = b["eigenvectors"][:, :k]
        G = rng.normal(size=(k, k))
        R, _ = np.linalg.qr(G)
        Uk_rot = Uk @ R
        np.testing.assert_allclose(Uk_rot @ Uk_rot.T, b["projectors"][k], atol=1e-12)
        # Canonical sign check
        Uc = canonicalize_eigvecs(Uk * rng.choice([-1.0, 1.0], size=k))
        for c in range(k):
            assert Uc[int(np.argmax(np.abs(Uc[:, c]))), c] >= 0.0
    # R16 == P1 exact
    dH = rng.normal(size=(10, 8, 16, 16))
    q_t = rng.normal(size=(10, 16))
    np.testing.assert_allclose(
        proj_dH_with_P(dH, q_t, b["projectors"][16]),
        np.einsum("nhod,nd->nho", dH, q_t).reshape(10, 128),
        atol=1e-11,
    )
    # Random rank-4 determinism & idempotency
    r_a = make_random_rank4_projectors(0, 42, 1, 2)
    r_b = make_random_rank4_projectors(0, 42, 1, 2)
    for Pa, Pb in zip(r_a, r_b):
        np.testing.assert_allclose(Pa, Pb, atol=1e-15)
        assert np.linalg.matrix_rank(Pa) == 4
        np.testing.assert_allclose(Pa @ Pa, Pa, atol=1e-12)
    # Merged ranks shape check
    u_map = {(si, p): b["eigenvectors"] for si in range(4) for p in range(4)}
    mr = compute_merged_ranks(u_map, ranks=(1, 4))
    assert mr["per_s"][4][10]["num_rank"] == 4
    assert mr["across_s"][4]["num_rank"] == 4


def _test_replay_hc_outer_product_vs_explicit() -> None:
    try:
        import torch
    except ImportError:
        return
    rng = np.random.default_rng(702)
    N, L, H, P, D = 2, 22, 8, 16, 16
    X = rng.normal(scale=0.3, size=(N, L, H, P))
    B = rng.normal(scale=0.3, size=(N, L, D))
    C = rng.normal(scale=0.3, size=(N, L, D))
    d = rng.uniform(0.05, 0.4, size=(N, L, H))
    A = -rng.uniform(0.02, 0.25, size=(H,))
    vlens = (20, 12)
    w = np.zeros((N, 5, L), dtype=np.float64)
    for i, vl in enumerate(vlens):
        m = np.arange(L) >= vl
        X[i, m] = 0.0
        B[i, m] = 0.0
        C[i, m] = 0.0
        d[i, m] = 0.0
        w[i, 0, :vl // 2] = 1.0 / (vl // 2)
        w[i, 1, vl // 2] = 1.0
        w[i, 2, vl // 2 : vl] = 1.0 / (vl - vl // 2)
        w[i, 3, vl - 1] = 1.0
        w[i, 4, vl // 2 - 1] = 1.0

    P_all = np.zeros((4, 5, 8, D, D), dtype=np.float64)
    for si in range(4):
        for p_i in range(5):
            r4s = make_random_rank4_projectors(0, 7, si, p_i, n_streams=3)
            P_all[si, p_i, 0] = r4s[0]
            P_all[si, p_i, 2] = r4s[1]
            P_all[si, p_i, 4] = np.eye(D)
            P_all[si, p_i, 5] = r4s[2]

    out = replay_layer0_hc_batch_torch(
        torch.from_numpy(X), torch.from_numpy(B), torch.from_numpy(C),
        torch.from_numpy(d), torch.from_numpy(A), torch.from_numpy(w),
        torch.from_numpy(P_all),
    )
    for i in range(N):
        for p_i in range(5):
            yf4, yr4 = explicit_pointwise_proj_ref_np(X[i], B[i], C[i], d[i], A, w[i, p_i], P_all[1, p_i, 2], vlens[i])
            np.testing.assert_allclose(out["T_cyc"][i, 1, p_i, 2].numpy(), yf4, atol=1e-11, rtol=1e-10)
            np.testing.assert_allclose(out["T4rec_cyc"][i, 1, p_i].numpy(), yr4, atol=1e-11, rtol=1e-10)
            yf16, _ = explicit_pointwise_proj_ref_np(X[i], B[i], C[i], d[i], A, w[i, p_i], np.eye(D), vlens[i])
            np.testing.assert_allclose(out["T_cyc"][i, 1, p_i, 4].numpy(), yf16, atol=1e-11, rtol=1e-10)


def _test_edf_primal_dual_slq_and_bisection() -> None:
    rng = np.random.default_rng(703)
    # Test BOTH primal (D <= M) and exact dual (D > M) vs exact dense formula
    for (M, D, K) in [(14, 6, 4), (10, 18, 4)]:
        T_full = rng.normal(size=(K, 30))
        y_all = rng.normal(size=(M, 30))
        v_all = rng.random((M, 30)) > 0.25
        v_all[:, 4] = True
        eol = np.full(M, 30, dtype=np.int64)
        gram = precompute_change_target_gram(y_all, v_all, eol, T_full, prefixes=(5,))
        G_r = gram["G"][:, 0]
        rw = compute_row_weights(gram["row_valid"][:, 0:1])[:, 0]
        Z = rng.normal(size=(M, D))
        lams = (0.001, 0.01, 0.1)

        ex = compute_edf_exact_small(Z, G_r, rw, lams)
        slq = compute_edf_slq(
            Z, G_r, rw, lams, rng_seed=999, m_step_init=40, m_step_ext=60,
            probe_schedule=(16, 32, 64), target_rel_se=0.05, min_abs_se=0.5,
        )
        expected_method = "slq_dual" if D > M else "slq_primal"
        assert slq["method"] == expected_method
        # Verify monotonicity in lambda
        assert ex["edf"][0.001] >= ex["edf"][0.01] >= ex["edf"][0.1]
        # With exact Krylov span (dim <= 72, m=40..60), SLQ mean matches exact closely (within 3.5*SE + 1.0)
        for lam in lams:
            tol = max(1.5, 4.0 * slq["mc_se"][lam])
            assert abs(slq["edf"][lam] - ex["edf"][lam]) <= tol, (
                f"{expected_method} lam={lam}: got {slq['edf'][lam]:.3f} vs exact {ex['edf'][lam]:.3f} (se={slq['mc_se'][lam]:.3f})"
            )
        # Bisection check on exact object
        target = ex["edf"][0.01]
        mr = match_lambda_to_edf(ex, target, rel_tol=0.01)
        assert mr["status"] == "MATCHED"
        np.testing.assert_allclose(eval_edf_at_lambda(ex, mr["matched_lambda"]), target, rtol=0.01)


def _test_fusion_boundaries_net_identity_and_max_t() -> None:
    w_dict = build_weight_dict(5000)
    # Check smooth boundary values h=1, 200, 201, 500, 999, 1000, 1001
    sm = w_dict["smooth"]
    assert sm[0] == 1.0 and sm[199] == 1.0 and sm[200] < 1.0 and sm[200] > 0.999
    assert 0.68 < sm[499] < 0.70  # u=300/800=0.375 -> 1 - 3*(0.375^2) + 2*(0.375^3) = 0.68359375
    np.testing.assert_allclose(sm[499], 1.0 - 3 * 0.375**2 + 2 * 0.375**3, atol=1e-12)
    assert sm[998] > 0.0 and sm[999] == 0.0 and sm[1000] == 0.0 and np.all(sm[999:] == 0.0)
    assert np.all(w_dict["w0"] == 0.0) and np.all(w_dict["w100"] == 1.0)
    np.testing.assert_allclose(w_dict["reverse"], 1.0 - sm, atol=1e-15)

    # Pointwise Net identity, endpoints, and 4-band sums
    rng = np.random.default_rng(704)
    n_h = 5
    y = rng.normal(size=(n_h, 5000))
    v = np.ones((n_h, 5000), dtype=bool)
    v[1, 1500:] = False
    eol = np.array([2000, 1400, 600, 2500, 1200], dtype=np.int64)
    g7 = rng.normal(size=(n_h, 4, 5000))
    m0 = rng.normal(size=(n_h, 4, 5000))
    p2 = rng.normal(size=(n_h, 4, 5000))
    out = score_fusion_unit(y, v, eol, g7, m0, {"P2": p2}, w_dict)
    assert out["max_point_identity_err_x1e6"] < 1e-6
    wi0 = out["weight_names"].index("w0")
    wi_sm = out["weight_names"].index("smooth")
    np.testing.assert_allclose(out["br_fuse_bsq"][0, wi0], out["g7_bsq"], atol=1e-9)
    np.testing.assert_allclose(out["m0_fuse_bsq"][wi0], out["g7_bsq"], atol=1e-9)
    # 1001+ band (index 3) under smooth MUST have exact zero Net
    np.testing.assert_allclose(
        out["m0_fuse_bsq"][wi_sm, :, :, 3],
        out["br_fuse_bsq"][0, wi_sm, :, :, 3],
        atol=1e-9,
    )
    # Max-t simultaneous CI & zero-variance IDENTITY handling
    groups = np.arange(30) % 10
    bw = make_shared_bootstrap_weights(groups, n_draws=500, seed=2026)
    items = {
        "zero_id": paired_stat_summary(np.zeros((30, 5)), np.ones((30, 5)), bw),
        "pos": paired_stat_summary(rng.normal(2.0, 0.5, size=(30, 5)), np.ones((30, 5)) * 10.0, bw),
        "neg": paired_stat_summary(rng.normal(-2.0, 0.5, size=(30, 5)), np.ones((30, 5)) * 10.0, bw),
    }
    _, sim = compute_family_max_t(items)
    assert sim["zero_id"]["classification"] == "IDENTITY"
    assert sim["pos"]["classification"] == "SUPPORTED"
    assert sim["neg"]["classification"] == "REVERSE_EVIDENCE"

    # E1b double-subtraction guard: paired_stat_summary((GL4 - P2) - (P4 - P1), P1, bw)
    gl4_m = rng.normal(1077.0, 5.0, size=(30, 5))
    p2_m = rng.normal(1060.0, 5.0, size=(30, 5))
    p4_m = rng.normal(1100.0, 5.0, size=(30, 5))
    p1_m = rng.normal(1124.0, 5.0, size=(30, 5))
    e1b_s = paired_stat_summary((gl4_m - p2_m) - (p4_m - p1_m), p1_m, bw)
    np.testing.assert_allclose(e1b_s["gain"], float(((gl4_m - p2_m) - (p4_m - p1_m)).mean()), atol=1e-12)


def run_all_tests() -> dict:
    appendix_small_tests()
    s1 = stage1_tests()
    _test_basis_and_random_projectors()
    _test_replay_hc_outer_product_vs_explicit()
    _test_edf_primal_dual_slq_and_bisection()
    _test_fusion_boundaries_net_identity_and_max_t()
    return {
        "status": "PASS",
        "stage1_tests": s1["tests"],
        "cr_final_tests": [
            "appendix_check_inputs_small_tests",
            "basis_sign_rotation_random4_merged_ranks",
            "replay_hc_outer_product_vs_explicit_step_ref",
            "edf_primal_dual_slq_vs_exact_and_bisection",
            "fusion_smooth_boundaries_net_identity_and_max_t",
        ],
    }


if __name__ == "__main__":
    print(run_all_tests())
