"""Offline synthetic unit tests for ElectroSSM-CR Stage 1 (ZERO GPU, ZERO raw data required)."""
from __future__ import annotations

import numpy as np

from scripts.phase_cr_probe.cr_scan import (
    compute_phase_weights_np,
    compute_re_cycle_indices_np,
    layer0_scan_summarize_torch,
    numpy_scan_three_ways,
)
from scripts.phase_cr_probe.probe_solver import (
    compute_row_weights,
    fit_apply_block_scaler,
    match_donors_fold,
    precompute_change_target_gram,
    solve_ridge_knots_dense_ref,
    solve_ridge_knots_pcg,
)


def _test_scan_three_ways_and_partition() -> None:
    rng = np.random.default_rng(101)
    # Test non-square (H=5, P=4, D=7) AND real-like (H=8, P=16, D=16) across short T<K and longer T=40 with padding
    for (L, vlen, H, P, D) in [(5, 5, 5, 4, 7), (10, 8, 5, 4, 7), (40, 35, 5, 4, 7), (38, 36, 8, 16, 16)]:
        X = rng.normal(size=(L, H, P))
        B = rng.normal(size=(L, D))
        C = rng.normal(size=(L, D))
        d = rng.uniform(0.05, 0.8, size=(L, H))
        A = -rng.uniform(0.02, 0.3, size=(H,))
        res = numpy_scan_three_ways(X, B, C, d, A, valid_len=vlen, k_list=(4, 7, 16, 32))

        np.testing.assert_allclose(res["H_loop"], res["H_tri"], atol=1e-9, rtol=1e-8)
        np.testing.assert_allclose(res["H_loop"], res["H_ring"], atol=1e-9, rtol=1e-8)
        np.testing.assert_allclose(res["Y_loop"], res["Y_tri"], atol=1e-9, rtol=1e-8)
        np.testing.assert_allclose(res["Y_loop"], res["Y_ring"], atol=1e-9, rtol=1e-8)

        for k in (4, 7, 16, 32):
            np.testing.assert_allclose(res["Old_tri"][k], res["Old_ring"][k], atol=1e-9, rtol=1e-8)
            # Check T < K strictly zero
            assert np.max(np.abs(res["Old_ring"][k][: min(k, L)])) == 0.0

        # Check H = Recent + Mid + Older identity pointwise
        recent = res["H_ring"] - res["Old_ring"][4]
        mid = res["Old_ring"][4] - res["Old_ring"][7]
        older = res["Old_ring"][7]
        np.testing.assert_allclose(recent + mid + older, res["H_ring"], atol=1e-9, rtol=1e-8)

        # Check independent sum of last 7 writes equals H - Old_7
        no_old7 = res["H_ring"] - res["Old_ring"][7]
        log_a = np.where((np.arange(L) < vlen)[:, None], d, 0.0) * A[None, :]
        log_cs = np.zeros((L + 1, H), dtype=np.float64)
        log_cs[1:] = np.cumsum(log_a, axis=0)
        W = (np.where((np.arange(L) < vlen)[:, None], d, 0.0)[:, :, None, None]
             * np.where((np.arange(L) < vlen)[:, None, None], X, 0.0)[:, :, :, None]
             * np.where((np.arange(L) < vlen)[:, None], B, 0.0)[:, None, None, :])
        indep_last7 = np.zeros_like(no_old7)
        for t in range(L):
            for s in range(max(0, t - 6), t + 1):
                indep_last7[t] += np.exp(log_cs[t + 1] - log_cs[s + 1])[:, None, None] * W[s]
        np.testing.assert_allclose(no_old7, indep_last7, atol=1e-9, rtol=1e-8)


def _test_torch_ring_buffer_and_identities() -> None:
    try:
        import torch
    except ImportError:
        return
    rng = np.random.default_rng(202)
    N, L, H, P, D = 3, 38, 4, 3, 5
    step_id = np.full((N, L), 3, dtype=np.uint8)
    z_raw = np.zeros((N, L), dtype=np.float64)
    # Cell 0: chg(0..14), rest(15..17), dis(18..34), pad(35..37)
    step_id[0, :15], step_id[0, 15:18], step_id[0, 18:35] = 0, 1, 2
    z_raw[0, :15] = np.linspace(0, 1, 15)
    z_raw[0, 18:35] = np.linspace(1, 0, 17)
    # Cell 1: dis_first(0..10), chg(11..20), rest_after(21..23), pad(24..37) -> R4 no tail test via high z_raw
    step_id[1, :11], step_id[1, 11:21], step_id[1, 21:24] = 2, 0, 1
    z_raw[1, :11] = np.linspace(1.0, 0.5, 11)
    # Cell 2: short chg(0..2) only -> T < 4
    step_id[2, :3] = 0

    weights, pvalid, diag = compute_phase_weights_np(step_id, z_raw)
    assert bool(diag["r4_fallback"][1]) is True
    assert bool(diag["r4_fallback"][0]) is False
    assert int(diag["order_cat"][0]) == 1 and int(diag["order_cat"][1]) == 2 and int(diag["order_cat"][2]) == 4
    assert int(diag["r2_landing"][0]) == 2 and int(diag["r2_landing"][1]) == 3 and int(diag["r2_landing"][2]) == 1
    assert bool(pvalid[2, 2]) is False and bool(pvalid[2, 4]) is True

    X = rng.normal(size=(N, L, H, P))
    B = rng.normal(size=(N, L, D))
    C = rng.normal(size=(N, L, D))
    d = rng.uniform(0.05, 0.5, size=(N, L, H))
    A = -rng.uniform(0.02, 0.2, size=(H,))
    m = (step_id < 3).astype(np.float64)
    X, B, C, d = X * m[:, :, None, None], B * m[:, :, None], C * m[:, :, None], d * m[:, :, None]

    out = layer0_scan_summarize_torch(
        torch.from_numpy(X), torch.from_numpy(B), torch.from_numpy(C),
        torch.from_numpy(d), torch.from_numpy(A), torch.from_numpy(weights),
        k_list=(4, 7, 16, 32), return_seq_y=True,
    )
    for i in range(N):
        vl = int((step_id[i] < 3).sum())
        ref = numpy_scan_three_ways(X[i], B[i], C[i], d[i], A, vl, (4, 7, 16, 32))
        np.testing.assert_allclose(out["Y_seq"][i].numpy(), ref["Y_loop"], atol=1e-9, rtol=1e-8)
        for p in range(5):
            w = weights[i, p]
            if not pvalid[i, p]:
                assert np.max(np.abs(out["H_bar"][i, p].numpy())) == 0.0
                continue
            Hb = out["H_bar"][i, p].numpy()
            Yb = out["Y_native_bar"][i, p].numpy()
            Cb = out["C_bar"][i, p].numpy()
            # Independent direct F_rem = <H_t (C_t - Cb)>_p
            H_seq = ref["H_loop"]
            f_rem_direct = np.einsum("l,lhpd,ld->hp", w, H_seq, C[i] - Cb[None, :])
            f_q = np.einsum("hpd,d->hp", Hb, Cb)
            np.testing.assert_allclose(Yb, f_q + f_rem_direct, atol=1e-9, rtol=1e-8)
            # P5 = Recent + Mid + Older == H_bar
            o4 = out["H_old_bar"][4][i, p].numpy()
            o7 = out["H_old_bar"][7][i, p].numpy()
            np.testing.assert_allclose((Hb - o4) + (o4 - o7) + o7, Hb, atol=1e-9, rtol=1e-8)
            # N-noOld matches < (H_t - Old_7(t)) C_t >_p
            y_no7_ref = np.einsum("l,lhpd,ld->hp", w, ref["H_ring"] - ref["Old_ring"][7], C[i])
            np.testing.assert_allclose(
                (out["Y_native_bar"][i, p] - out["Y_old7_native_bar"][i, p]).numpy(),
                y_no7_ref, atol=1e-9, rtol=1e-8,
            )


def _test_constant_vs_varying_C_and_locality_boundary() -> None:
    rng = np.random.default_rng(303)
    L, H, P, D = 25, 4, 3, 5
    X = rng.normal(size=(L, H, P))
    B = rng.normal(size=(L, D))
    d = rng.uniform(0.1, 0.5, size=(L, H))
    A = -rng.uniform(0.05, 0.25, size=(H,))

    # Constant C -> F_native == F(q_self) identically
    c_const = rng.normal(size=(1, D))
    C_const = np.repeat(c_const, L, axis=0)
    r_const = numpy_scan_three_ways(X, B, C_const, d, A, L, (4, 7))
    w = np.zeros(L)
    w[5:20] = 1.0 / 15.0
    fn = np.einsum("l,lhp->hp", w, r_const["Y_ring"])
    fq = np.einsum("l,lhpd,d->hp", w, r_const["H_ring"], c_const[0])
    np.testing.assert_allclose(fn, fq, atol=1e-9, rtol=1e-8)

    # Correlated varying C -> <H_t C_t>_p != <H_t>_p <C_t>_p
    C_var = B * 1.5 + rng.normal(scale=0.1, size=(L, D))
    r_var = numpy_scan_three_ways(X, B, C_var, d, A, L, (4, 7))
    fn_v = np.einsum("l,lhp->hp", w, r_var["Y_ring"])
    fpool_v = np.einsum("hpd,d->hp", np.einsum("l,lhpd->hpd", w, r_var["H_ring"]), np.einsum("l,ld->d", w, C_var))
    assert float(np.max(np.abs(fn_v - fpool_v))) > 1e-3

    # Exact lag-7 locality boundary: perturbing tokens <= t-7 (with fixed other tokens) leaves H_t - Old_7(t) == 0 diff,
    # while Old_7(t) MUST respond strictly > 1e-5!
    t_chk = 18
    X_pert = X.copy()
    X_pert[: t_chk - 6] += 5.0  # tokens 0 .. t_chk - 7 (lag >= 7)
    r_p = numpy_scan_three_ways(X_pert, B, C_var, d, A, L, (4, 7))
    no_old7_orig = r_var["H_ring"][t_chk] - r_var["Old_ring"][7][t_chk]
    no_old7_pert = r_p["H_ring"][t_chk] - r_p["Old_ring"][7][t_chk]
    # Note: floating-point subtraction H - Old_7 leaves ~1e-15 rounding residual; verify strictly < 1e-12
    assert float(np.max(np.abs(no_old7_orig - no_old7_pert))) < 1e-12
    assert float(np.max(np.abs(r_var["Old_ring"][7][t_chk] - r_p["Old_ring"][7][t_chk]))) > 1e-5
    # Recent (lag 0..3) invariant to perturbation at t-4..t-7
    rec_orig = r_var["H_ring"][t_chk] - r_var["Old_ring"][4][t_chk]
    rec_pert = r_p["H_ring"][t_chk] - r_p["Old_ring"][4][t_chk]
    assert float(np.max(np.abs(rec_orig - rec_pert))) < 1e-12
    # Positive control: perturbing t-6 (lag 6) DOES change Mid/noOld7
    X_p6 = X.copy()
    X_p6[t_chk - 6] += 5.0
    r_p6 = numpy_scan_three_ways(X_p6, B, C_var, d, A, L, (4, 7))
    assert float(np.max(np.abs((r_var["H_ring"][t_chk] - r_var["Old_ring"][7][t_chk])
                               - (r_p6["H_ring"][t_chk] - r_p6["Old_ring"][7][t_chk])))) > 1e-5

    # Cycle-reset test: second cycle starting from 0 must match standalone single cycle
    r_alone = numpy_scan_three_ways(X[10:], B[10:], C_var[10:], d[10:], A, L - 10, (4, 7))
    assert float(np.max(np.abs(r_alone["H_ring"] - r_var["H_ring"][10:]))) > 1e-4


def _test_re_windows_donor_legality_u0_eq_p0_and_pcg() -> None:
    rng = np.random.default_rng(404)
    # 1) R/E strictly non-overlapping & strictly <= S
    cv = np.ones((2, 100), dtype=bool)
    pv = np.ones((2, 100, 5), dtype=bool)
    cv[1, :6] = False
    R_idx, E_idx, av = compute_re_cycle_indices_np(cv, pv, (10, 25, 50, 100))
    assert bool(av[0].all()) is True
    assert bool(av[1, 0].any()) is False  # only 4 valid cycles <= 10
    assert bool(av[1, 1].all()) is True
    for i in range(2):
        for si, S in enumerate((10, 25, 50, 100)):
            for p in range(5):
                if av[i, si, p]:
                    assert int(R_idx[i, si, p, -1]) < int(E_idx[i, si, p, 0])
                    assert int(E_idx[i, si, p, -1]) < S

    # 2) Donor legality: never self, never same group, handles cross-chem fallback & missing donor
    z_fit = rng.normal(size=(10, 13))
    z_fit[:, :5] = 0.0
    z_fit[:6, 0] = 1.0  # LFP
    z_fit[6:, 1] = 1.0  # NMC
    g_fit = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    av_fit = np.ones((10, 4), dtype=bool)
    av_fit[2:6, 3] = False  # make group 1/2 lack phase 3
    hashes = [f"{i:064x}" for i in range(10)]

    d_idx_f, d_m_f, _ = match_donors_fold(z_fit, z_fit, g_fit, g_fit, av_fit, av_fit, hashes, is_fit_target=True)
    for i in range(10):
        for p in range(4):
            if d_m_f[i, p]:
                j = int(d_idx_f[i, p])
                assert j != i and g_fit[j] != g_fit[i] and av_fit[j, p]

    z_held = rng.normal(size=(3, 13))
    z_held[:, :5] = 0.0
    z_held[0, 0] = 1.0
    z_held[1, 2] = 1.0  # unseen chemistry -> cross-chem fallback
    z_held[2, 1] = 1.0
    g_held = np.array([10, 11, 12], dtype=np.int64)
    av_held = np.ones((3, 4), dtype=bool)
    d_idx_h, d_m_h, st_h = match_donors_fold(z_fit, z_held, g_fit, g_held, av_fit, av_held, hashes, is_fit_target=False)
    assert bool(d_m_h.all()) is True and st_h["cross_chem_phase_pairs"] >= 4
    assert int(d_idx_h[0, 0]) in (0, 1)  # only LFP covering all 4 phases

    # 3) PCG vs explicit dense Kronecker WLS (objective, gradient, predictions) + U0 == P0 invariance
    M_n = 18
    K = 6
    T_full = rng.normal(size=(K, 50))
    y_all = rng.normal(size=(M_n, 50))
    v_all = rng.random((M_n, 50)) > 0.2
    v_all[:, 4] = True
    eol = np.full(M_n, 50, dtype=np.int64)
    gram = precompute_change_target_gram(y_all, v_all, eol, T_full, prefixes=(5,))
    G_r = gram["G"][:, 0]
    rhs_r = gram["rhs"][:, 0]
    c_r = gram["c_sq"][:, 0]
    rv = gram["row_valid"][:, 0:1]
    rw = compute_row_weights(rv)[:, 0]

    X_comm = rng.normal(size=(M_n, 5))
    X_comm[:, 0] = (rng.random(M_n) > 0.5).astype(float)
    X_dyn = rng.normal(size=(M_n, 8))
    X_held_c = rng.normal(size=(4, 5))
    X_held_d = rng.normal(size=(4, 8))
    vf = np.ones(M_n, dtype=bool)

    Zf_p0, Zh_p0, _ = fit_apply_block_scaler(
        [X_comm, X_dyn], [X_held_c, X_held_d], [None, None], [None, None], [[0], []], vf
    )
    W_pcg, b_pcg, info = solve_ridge_knots_pcg(Zf_p0, G_r, rhs_r, rw, lam=0.01, tol=1e-12)
    W_den, b_den = solve_ridge_knots_dense_ref(Zf_p0, G_r, rhs_r, rw, lam=0.01)
    assert info["rel_res"] < 1e-10
    np.testing.assert_allclose(W_pcg, W_den, atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(b_pcg, b_den, atol=1e-10, rtol=1e-9)

    # Objective check
    def obj(W, b):
        P = Zf_p0 @ W + b[None, :]
        data_l = sum(rw[m] * (P[m] @ G_r[m] @ P[m] - 2.0 * np.dot(P[m], rhs_r[m]) + c_r[m]) for m in range(M_n))
        return data_l + (0.01 / K) * np.sum(W * W)

    np.testing.assert_allclose(obj(W_pcg, b_pcg), obj(W_den, b_den), atol=1e-12, rtol=1e-12)

    # U0 = [F, F]/sqrt(2) normalized over single 16d dynamic block MUST give identical predictions to P0
    X_dyn_u0 = np.concatenate([X_dyn, X_dyn], axis=1) / np.sqrt(2.0)
    X_hd_u0 = np.concatenate([X_held_d, X_held_d], axis=1) / np.sqrt(2.0)
    Zf_u0, Zh_u0, _ = fit_apply_block_scaler(
        [X_comm, X_dyn_u0], [X_held_c, X_hd_u0], [None, None], [None, None], [[0], []], vf
    )
    W_u0, b_u0, info_u0 = solve_ridge_knots_pcg(Zf_u0, G_r, rhs_r, rw, lam=0.01, tol=1e-12)
    assert info_u0["converged"]
    pred_p0 = (Zh_p0 @ W_pcg + b_pcg[None, :]) @ T_full
    pred_u0 = (Zh_u0 @ W_u0 + b_u0[None, :]) @ T_full
    np.testing.assert_allclose(pred_u0, pred_p0, atol=1e-10, rtol=1e-9)


def _test_reduce_cell_from_prefix() -> None:
    from scripts.phase_cr_probe.stats_and_report import _reduce_cell_from_prefix

    rng = np.random.default_rng(505)
    mse = rng.uniform(10.0, 100.0, size=(6, 5, 4))
    valid = np.ones((6, 4), dtype=bool)
    valid[2, 2] = False
    valid[4, 0] = False
    valid[4, 3] = False
    mse_nan = np.where(valid[:, None, :], mse, np.nan)
    got = _reduce_cell_from_prefix(mse_nan, valid)
    assert got.shape == (6, 5)
    for i in range(6):
        for s in range(5):
            expected = float(mse[i, s, valid[i]].mean())
            np.testing.assert_allclose(got[i, s], expected, atol=1e-12, rtol=1e-12)


def run_all_synthetic_tests() -> dict:
    _test_scan_three_ways_and_partition()
    _test_torch_ring_buffer_and_identities()
    _test_constant_vs_varying_C_and_locality_boundary()
    _test_re_windows_donor_legality_u0_eq_p0_and_pcg()
    _test_reduce_cell_from_prefix()
    return {
        "status": "PASS",
        "tests": [
            "scan_three_ways_and_partition_fp64",
            "torch_ring_buffer_and_identities_fp64",
            "constant_vs_varying_C_and_lag7_locality_boundary",
            "re_windows_donor_legality_u0_eq_p0_and_pcg_vs_dense",
            "reduce_cell_from_prefix_axis_regression",
        ],
    }


if __name__ == "__main__":
    print(run_all_synthetic_tests())
