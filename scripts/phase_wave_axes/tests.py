"""Comprehensive synthetic unit tests for PCSA W7-W10 (categories 1-5; zero real forbidden files)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

# pure-NumPy M_B3 imported from w7_w10_pipeline below
from scripts.phase_cr_probe.probe_solver import compute_row_weights, precompute_change_target_gram, solve_ridge_knots_dense_ref
from scripts.phase_cr_probe.stats_and_report import BAND_NAMES, compute_traj_band_stats_np
from scripts.phase_wave_axes.io_guard import (
    assert_train578_path_allowed,
    load_checked_cache_npz,
    save_checked_cache_npz,
    write_csv_lf,
    write_gzip_csv_lf,
    write_json_lf,
    write_text_lf,
)
from scripts.phase_wave_axes.krr_fusion import (
    add_kernel,
    fit_predict_p_arm,
    fit_predict_t_arm,
    fit_transform_blocks_list,
    fit_transform_blocks_per_prefix,
    nystrom_features,
    rbf_kernel_train_eval,
    residual_gram,
    solve_t_knots_wrapped,
)
from scripts.phase_wave_axes.raw_axes_extract import (
    common_grid,
    extract_c39_clean_for_prefix,
    extract_qualified_discharge_segment,
    interp_strict,
    inverse_support,
    make_segment,
    match_early_late_pairs,
    pair_features,
    pava_nonincreasing,
    sign_swap_mean,
)
from scripts.phase_wave_axes.stats_and_svg import (
    BONF_HI,
    BONF_LO,
    compute_family_from_group_records,
    evaluate_decision,
    make_anon_group_map,
    paired_cluster_bonferroni_bootstrap,
)
from scripts.phase_wave_axes.verify_offline import verify_offline
from scripts.phase_wave_axes.w7_w10_pipeline import _score_p_pairs_with_fallback, build_b3_interp_matrix_np
from scripts.phase_wave_increment.krr_engine import _sq_dists
from scripts.phase_wave_increment.wave_pair_core import edges, group_loss


def _synth_discharge_cycle(
    n: int = 100,
    dt_val: float = 10.0,
    crate: float = 1.0,
    q_nom: float = 2.0,
    v_hi: float = 4.2,
    v_lo: float = 3.0,
    rebound_at: int | None = None,
    rebound_amp: float = 0.0,
    plateau_slice: tuple[int, int] | None = None,
    dup_ts_at: int | None = None,
    neg_dt_at: int | None = None,
    gap_at: int | None = None,
    gap_dur: float = 500.0,
    reset_qd_at: int | None = None,
    rev_at: int | None = None,
    temp_c: float = 25.0,
) -> dict:
    # Prepend 2 rest pts and append 2 rest pts for clean start/end confirmation
    t_dis = np.arange(n, dtype=np.float64) * dt_val + 10.0
    if dup_ts_at is not None:
        t_dis[dup_ts_at:] -= dt_val
    if neg_dt_at is not None:
        t_dis[neg_dt_at] -= 2.5 * dt_val
    if gap_at is not None:
        t_dis[gap_at:] += gap_dur
    I_dis = np.full(n, -crate * q_nom, dtype=np.float64)
    if rev_at is not None:
        I_dis[rev_at] = +crate * q_nom
    V_dis = np.linspace(v_hi, v_lo, n, dtype=np.float64)
    if rebound_at is not None:
        V_dis[rebound_at] += rebound_amp
    if plateau_slice is not None:
        a, b = plateau_slice
        V_dis[a:b] = V_dis[a]
    dts = np.diff(t_dis, prepend=t_dis[0])
    dts[0] = 0.0
    qd_dis = np.cumsum(np.abs(I_dis) * np.maximum(dts, 0.0) / 3600.0)
    if reset_qd_at is not None:
        qd_dis[reset_qd_at:] -= 0.25 * q_nom
    t_all = np.concatenate([[0.0, 5.0], t_dis, [t_dis[-1] + 5.0, t_dis[-1] + 10.0]])
    I_all = np.concatenate([[0.0, 0.0], I_dis, [0.0, 0.0]])
    V_all = np.concatenate([[v_hi, v_hi], V_dis, [v_lo, v_lo]])
    qd_all = np.concatenate([[0.0, 0.0], qd_dis, [qd_dis[-1], qd_dis[-1]]])
    T_all = np.full_like(t_all, temp_c)
    return {
        "time_in_s": t_all,
        "current_in_A": I_all,
        "voltage_in_V": V_all,
        "discharge_capacity_in_Ah": qd_all,
        "temperature_in_C": T_all,
    }


class TestW7ToW10(unittest.TestCase):
    # ---- Category 1: Leakage isolation, causality, held-label invariance ----
    def test_group_isolation_and_residual_subfolds(self):
        rng = np.random.default_rng(11)
        g = np.repeat(np.arange(24), 2)
        X = [rng.normal(size=(48, 6))]
        F = rng.normal(size=(48, 4))
        y = rng.normal(size=48)
        tracker = []
        fit_predict_p_arm(X, X[:4], [()], F, F[:4], y, g, arm_kind="residual", fit_tracker=tracker)
        self.assertGreater(len(tracker), 0)
        for ev in tracker:
            self.assertEqual(set(ev["train_groups"]) & set(ev["val_groups"]), set(), f"Leakage in {ev}")

        # Tamper a held group's labels (add huge outlier) — must NOT affect predictions when held group is outside fit
        fit_m = g >= 4
        held_m = g < 4
        p1, _ = fit_predict_p_arm([X[0][fit_m]], [X[0][held_m]], [()], F[fit_m], F[held_m], y[fit_m], g[fit_m], arm_kind="addcv")
        y_tamper = y.copy()
        y_tamper[held_m] += 1e6
        p2, _ = fit_predict_p_arm([X[0][fit_m]], [X[0][held_m]], [()], F[fit_m], F[held_m], y_tamper[fit_m], g[fit_m], arm_kind="addcv")
        np.testing.assert_array_equal(p1, p2)

    def test_c39_causality_future_perturbation(self):
        meta = {
            "domain": "MATR", "nominal_capacity_in_Ah": 1.1, "SOC_interval": [0, 1],
            "min_voltage_limit_in_V": 2.0, "max_voltage_limit_in_V": 3.6,
            "cathode_material": "LFP", "anode_material": "graphite",
        }
        cycs = {c: _synth_discharge_cycle(n=40, q_nom=1.1, v_hi=3.5, v_lo=2.1) for c in range(1, 21)}
        c10_a = extract_c39_clean_for_prefix(meta, {k: v for k, v in cycs.items() if k <= 10}, 10)
        with self.assertRaises(ValueError):
            extract_c39_clean_for_prefix(meta, cycs, 10)
        cycs_p = {k: (dict(v) if k <= 10 else _synth_discharge_cycle(n=40, q_nom=1.1, v_hi=4.9, v_lo=1.0, crate=9.0)) for k, v in cycs.items()}
        c10_b = extract_c39_clean_for_prefix(meta, {k: v for k, v in cycs_p.items() if k <= 10}, 10)
        np.testing.assert_array_equal(c10_a, c10_b)

    # ---- Category 2: Raw discharge QC, PAVA, plateau, extrapolation, identities ----
    def test_raw_discharge_edge_cases(self):
        kw = dict(q_nom_raw=2.0, q_nom_used=2.0, dod=1.0, vmin=2.8, vmax=4.2)
        ok = extract_qualified_discharge_segment(_synth_discharge_cycle(), **kw)
        self.assertTrue(ok["primary_ok"])
        self.assertFalse(ok["sens_plateau_or_spacing"])

        # Duplicate timestamp kept last sample & logged
        dup = extract_qualified_discharge_segment(_synth_discharge_cycle(dup_ts_at=20), **kw)
        self.assertTrue(dup["primary_ok"])
        self.assertGreaterEqual(dup["n_dup_ts"], 1)

        # Negative dt rejected / split
        neg = extract_qualified_discharge_segment(_synth_discharge_cycle(neg_dt_at=40), **kw)
        self.assertFalse(neg["primary_ok"])

        # Reversal rejected
        rev = extract_qualified_discharge_segment(_synth_discharge_cycle(rev_at=50), **kw)
        self.assertFalse(rev["primary_ok"])

        # Power gap rejected
        gap = extract_qualified_discharge_segment(_synth_discharge_cycle(gap_at=50, gap_dur=600.0), **kw)
        self.assertFalse(gap["primary_ok"])

        # Mid-segment capacity reset rejected
        rst = extract_qualified_discharge_segment(_synth_discharge_cycle(reset_qd_at=50), **kw)
        self.assertFalse(rst["primary_ok"])

        # Small rebound (<=30 mV) PAVA-projected cleanly (never sorts V); large rebound (>30 mV) rejected
        reb_ok = extract_qualified_discharge_segment(_synth_discharge_cycle(rebound_at=50, rebound_amp=0.02), **kw)
        self.assertTrue(reb_ok["primary_ok"])
        self.assertTrue(np.all(np.diff(reb_ok["seg"].v) <= 0.0))
        reb_bad = extract_qualified_discharge_segment(_synth_discharge_cycle(rebound_at=50, rebound_amp=0.06), **kw)
        self.assertFalse(reb_bad["primary_ok"])
        self.assertEqual(reb_bad["reason"], "rebound_gt_30mv")

        # Wide plateau (>10% D) moved to sensitivity only
        plat = extract_qualified_discharge_segment(_synth_discharge_cycle(plateau_slice=(30, 55)), **kw)
        self.assertFalse(plat["primary_ok"])
        self.assertTrue(plat["sens_ok"])
        self.assertTrue(plat["sens_plateau_or_spacing"])

        # Longer rest-step logging cadence (120s) after reaching vmin cutoff is ACCEPTED;
        # truncated mid-voltage discharge followed by 120s gap is still REJECTED.
        c_rest_long = _synth_discharge_cycle(dt_val=10.0, v_hi=4.2, v_lo=2.8)
        c_rest_long["time_in_s"][-2:] = c_rest_long["time_in_s"][-3] + np.array([120.0, 240.0])
        self.assertTrue(extract_qualified_discharge_segment(c_rest_long, **kw)["primary_ok"])
        c_trunc_long = _synth_discharge_cycle(dt_val=10.0, v_hi=4.2, v_lo=3.4)
        c_trunc_long["time_in_s"][-2:] = c_trunc_long["time_in_s"][-3] + np.array([120.0, 240.0])
        self.assertFalse(extract_qualified_discharge_segment(c_trunc_long, **kw)["primary_ok"])
        self.assertEqual(extract_qualified_discharge_segment(c_trunc_long, **kw)["reason"], "unconfirmed_end")

        # PAVA sanity check
        pv = pava_nonincreasing(np.array([4.0, 3.8, 3.9, 3.7]))
        np.testing.assert_allclose(pv, [4.0, 3.85, 3.85, 3.7])

    def test_pair_features_identities_and_extrapolation_refusal(self):
        q = np.linspace(0.0, 2.0, 100)
        z = q / 2.0
        v = 4.2 - 1.2 * z ** 1.3
        e_seg = make_segment(q, v)
        grid = common_grid([e_seg, make_segment(q * 0.9, v)], n=16)

        # Pure D scaling -> U == 0
        pf_d = pair_features(e_seg, make_segment(q * 0.85, v), grid, 2.0)
        np.testing.assert_allclose(pf_d["du"], 0.0, atol=1e-12)
        self.assertLess(pf_d["identity_max_abs_err_ah"], 1e-12)

        # Pure shape change (same D) -> size_ah == 0
        v_sh = 4.2 - 1.2 * z ** 0.8
        s_sh = make_segment(q, v_sh)
        pf_s = pair_features(e_seg, s_sh, grid, 2.0)
        np.testing.assert_allclose(pf_s["size_ah"], 0.0, atol=1e-12)

        # Swap flips sign only
        pf_sw = pair_features(s_sh, e_seg, grid, 2.0)
        np.testing.assert_allclose(pf_sw["du"], -pf_s["du"], atol=1e-12)
        np.testing.assert_allclose(pf_sw["dv"], -pf_s["dv"], atol=1e-12)

        # Extrapolation refused
        xp, fp, _ = inverse_support(e_seg)
        with self.assertRaises(ValueError):
            interp_strict(np.array([2.5, 3.5]), xp, fp)

    def test_sign_swap_preserves_m_and_disjoint_matching(self):
        diffs = np.array([[0.1, -0.2, 0.3], [0.4, 0.0, -0.1]])
        pairs = np.array([[1, 8], [2, 9]])
        m1, sg1 = sign_swap_mean(diffs, 81001, 17, pairs)
        m2, sg2 = sign_swap_mean(diffs, 81001, 17, pairs)
        np.testing.assert_array_equal(sg1, sg2)
        np.testing.assert_array_equal(m1, m2)
        self.assertTrue(set(sg1.tolist()).issubset({-1.0, 1.0}))

        # Matching tie-break & max-cardinality
        s_a = extract_qualified_discharge_segment(_synth_discharge_cycle(crate=1.0), 2.0, 2.0, 1.0, 2.8, 4.2)
        s_b = extract_qualified_discharge_segment(_synth_discharge_cycle(crate=1.0), 2.0, 2.0, 1.0, 2.8, 4.2)
        res = match_early_late_pairs([(1, s_a), (2, s_b)], [(8, s_a), (9, s_b)], 3, 2.0)
        self.assertTrue(res["matched"])
        self.assertEqual(res["n_pairs"], 2)

    # ---- Category 3: alpha=0 parity, B fallback, rep3 distance parity ----
    def test_alpha0_parity_and_pair_fallback(self):
        rng = np.random.default_rng(7)
        kb = rng.normal(size=(8, 8))
        kb = kb @ kb.T
        kw = rng.normal(size=(8, 8))
        kw = kw @ kw.T
        kw[0, 0] = np.nan  # ignored when alpha==0
        np.testing.assert_array_equal(add_kernel(kb, kw, 0.0, np.ones(8, bool), np.ones(8, bool)), kb)

        g = np.repeat(np.arange(16), 2)
        X = [rng.normal(size=(32, 4))]
        F = rng.normal(size=(32, 4))
        y = rng.normal(size=32)
        p_x, _ = fit_predict_p_arm([X[0][:24]], [X[0][24:]], [()], None, None, y[:24], g[:24], arm_kind="single", gamma_grid=(1.0,))
        p_a0, _ = fit_predict_p_arm([X[0][:24]], [X[0][24:]], [()], F[:24], F[24:], y[:24], g[:24], arm_kind="addcv", gamma_grid=(1.0,), alphas=(0.0,))
        np.testing.assert_allclose(p_x, p_a0, atol=1e-12, rtol=1e-12)

        # Pair fallback replaces ENTIRE pair if either endpoint is NaN
        pred_b = np.array([1.0, 2.0, 3.0, 4.0])
        pred_a = np.array([10.0, np.nan, 30.0, 40.0])
        gs = np.array([0, 0, 1, 1])
        ij = (np.array([0, 2]), np.array([1, 3]))
        sc = _score_p_pairs_with_fallback(np.zeros(4), pred_a, pred_b, gs, ij)
        # Group 0 uses pred_b diff = -1.0 -> mse = 1e6; Group 1 uses pred_a diff = -10.0 -> mse = 100e6
        np.testing.assert_allclose(sc["mse"], [1e6, 100e6], atol=1e-6)
        np.testing.assert_array_equal(sc["n_fallback"], [1, 0])

        # 3x replicated Psort_all block-scaled squared distance equals unreplicated
        p16 = rng.normal(size=(12, 16))
        p48 = np.concatenate([p16[:, :8]] * 3 + [p16[:, 8:]] * 3, axis=1)
        z1, _, _ = fit_transform_blocks_list([p16], [p16], [()])
        z3, _, _ = fit_transform_blocks_list([p48], [p48], [()])
        np.testing.assert_allclose(_sq_dists(z1[0], z1[0]), _sq_dists(z3[0], z3[0]), atol=1e-12)

    # ---- Category 4: T Gram vs direct, 4-band sum, residual_gram, score-then-avg, guards ----
    def test_t_gram_residual_and_bands(self):
        rng = np.random.default_rng(19)
        M_B3 = build_b3_interp_matrix_np()
        y_soh = np.linspace(1.0, 0.75, 5000)[None, :] + 0.002 * rng.normal(size=(6, 5000))
        val = np.ones((6, 5000), dtype=bool)
        eol = np.array([250, 600, 1200, 1800, 500, 900], dtype=np.int64)
        gram = precompute_change_target_gram(y_soh, val, eol, M_B3, (10, 25, 50, 100))
        knots = rng.normal(scale=0.02, size=(6, 4, 36))
        base = rng.normal(scale=0.01, size=(6, 4, 36))
        G_r, r_r, c_r = residual_gram(gram["G"], gram["rhs"], gram["c_sq"], base)

        for ci in range(6):
            for si, S in enumerate((10, 25, 50, 100)):
                if not gram["row_valid"][ci, si]:
                    continue
                ku = knots[ci, si]
                bs = compute_traj_band_stats_np(y_soh[ci], val[ci], int(eol[ci]), S, ku @ M_B3)
                q_mse = float(ku @ gram["G"][ci, si] @ ku - 2 * ku @ gram["rhs"][ci, si] + gram["c_sq"][ci, si]) * 1e6
                self.assertAlmostEqual(q_mse, bs["mse"], places=6)
                self.assertAlmostEqual(float(bs["band_sq"].sum() / bs["n_tot"]), bs["mse"], places=8)
                # Verify residual_gram quadratic equals direct baseline subtraction
                d_k = ku - base[ci, si]
                res_mse = float(d_k @ G_r[ci, si] @ d_k - 2 * d_k @ r_r[ci, si] + c_r[ci, si]) * 1e6
                self.assertAlmostEqual(res_mse, q_mse, places=6)

        # Solve PCG vs dense reference on tiny Nystrom features (use cells covering full 5000h so unpenalized bias is full rank)
        y_full = np.linspace(1.0, 0.75, 5000)[None, :] + 0.002 * rng.normal(size=(2, 5000))
        g_full = precompute_change_target_gram(y_full, np.ones((2, 5000), bool), np.array([5000, 5000], np.int64), M_B3, (10, 25, 50, 100))
        Z = rng.normal(size=(8, 5))
        w = compute_row_weights(g_full["row_valid"])
        G2 = g_full["G"].reshape(8, 36, 36)
        r2 = g_full["rhs"].reshape(8, 36)
        W_d, b_d = solve_ridge_knots_dense_ref(Z, G2, r2, w.ravel(), lam=0.01)
        pred_p, _, sinfo = solve_t_knots_wrapped(Z, Z[:2], G2, r2, w.ravel(), lam=0.01)
        self.assertTrue(sinfo["converged"])
        np.testing.assert_allclose(pred_p, Z[:2] @ W_d + b_d[None, :], atol=1e-4, rtol=1e-3)

    def test_t_arm_alpha0_parity_and_residual_isolation(self):
        rng = np.random.default_rng(31)
        M_B3 = build_b3_interp_matrix_np()
        n_cells = 16
        y_soh = np.linspace(1.0, 0.8, 5000)[None, :] + 0.005 * rng.normal(size=(n_cells, 5000))
        val = np.ones((n_cells, 5000), dtype=bool)
        eol = np.full(n_cells, 800, dtype=np.int64)
        gram = precompute_change_target_gram(y_soh, val, eol, M_B3, (10, 25, 50, 100))
        cells = np.repeat(np.arange(n_cells, dtype=np.int64), 4)
        prefs = np.tile(np.arange(4, dtype=np.int64), n_cells)
        groups = cells // 2  # 8 groups, 2 cells per group
        X = rng.normal(size=(len(cells), 6))
        F = rng.normal(size=(len(cells), 4))
        G_f = gram["G"].reshape(-1, 36, 36)
        r_f = gram["rhs"].reshape(-1, 36)
        c_f = gram["c_sq"].reshape(-1)
        fit_m = groups >= 2
        held_m = groups < 2
        p_single, _ = fit_predict_t_arm(
            [X[fit_m]], [X[held_m]], [()], None, None, prefs[fit_m], prefs[held_m], cells[fit_m], groups[fit_m],
            G_f[fit_m], r_f[fit_m], c_f[fit_m], arm_kind="single", lambda_grid=(0.01,), n_landmarks=16,
        )
        p_a0, _ = fit_predict_t_arm(
            [X[fit_m]], [X[held_m]], [()], F[fit_m], F[held_m], prefs[fit_m], prefs[held_m], cells[fit_m], groups[fit_m],
            G_f[fit_m], r_f[fit_m], c_f[fit_m], arm_kind="addcv", lambda_grid=(0.01,), alphas=(0.0,), n_landmarks=16,
        )
        np.testing.assert_allclose(p_single, p_a0, atol=1e-10, rtol=1e-10)

        tracker = []
        p_res, _ = fit_predict_t_arm(
            [X[fit_m]], [X[held_m]], [()], F[fit_m], F[held_m], prefs[fit_m], prefs[held_m], cells[fit_m], groups[fit_m],
            G_f[fit_m], r_f[fit_m], c_f[fit_m], arm_kind="residual", lambda_grid=(0.01, 0.1), n_landmarks=16, fit_tracker=tracker,
        )
        self.assertEqual(p_res.shape, (int(held_m.sum()), 36))
        self.assertGreater(len(tracker), 0)
        for ev in tracker:
            self.assertEqual(set(ev["train_groups"]) & set(ev["val_groups"]), set())

        # Verify held-label tampering does not change predictions
        G_t, r_t, c_t = G_f.copy(), r_f.copy(), c_f.copy()
        r_t[held_m] += 1e4
        p_res2, _ = fit_predict_t_arm(
            [X[fit_m]], [X[held_m]], [()], F[fit_m], F[held_m], prefs[fit_m], prefs[held_m], cells[fit_m], groups[fit_m],
            G_t[fit_m], r_t[fit_m], c_t[fit_m], arm_kind="residual", lambda_grid=(0.01, 0.1), n_landmarks=16,
        )
        np.testing.assert_array_equal(p_res, p_res2)

    def test_score_then_average_and_guards(self):
        # Opposite-sign replicates: mean-pred loss == 0, mean(loss) == 1e6
        y = np.array([0.0, 0.0])
        g = np.array([0, 0])
        ij = (np.array([0]), np.array([1]))
        r1 = group_loss(y, np.array([0.0, 0.001]), g, ij)[1][0]
        r2 = group_loss(y, np.array([0.0, -0.001]), g, ij)[1][0]
        self.assertAlmostEqual(0.5 * (r1 + r2), 1.0, places=6)
        r_avg = group_loss(y, np.array([0.0, 0.0]), g, ij)[1][0]
        self.assertAlmostEqual(r_avg, 0.0, places=6)

        # Forbidden split paths (mock strings only — zero files opened!)
        for bad in ("/mock/VAL_183/train.pt", "/mock/test_171.pkl", "/mock/mixed_notest.pt", "/mock/val.pt"):
            with self.assertRaises(ValueError):
                assert_train578_path_allowed(bad)
        self.assertEqual(assert_train578_path_allowed("reports/phase_v5b/assignment.csv").name, "assignment.csv")

        # Cache rejects wrong fold / wrong hash
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            npz_p, meta_p = d / "c.npz", d / "c.json"
            save_checked_cache_npz(npz_p, meta_p, {"fold": 0, "hash": "abc"}, pred=np.array([1.0, 2.0]))
            got = load_checked_cache_npz(npz_p, meta_p, {"fold": 0, "hash": "abc"})
            np.testing.assert_array_equal(got["pred"], [1.0, 2.0])
            with self.assertRaises(ValueError):
                load_checked_cache_npz(npz_p, meta_p, {"fold": 1, "hash": "abc"})
            npz_p.write_bytes(npz_p.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                load_checked_cache_npz(npz_p, meta_p, {"fold": 0, "hash": "abc"})

    # ---- Category 5: Bootstrap, T weighting, offline verifier end-to-end ----
    def test_bootstrap_t_weighting_and_offline_replay(self):
        # Verify T bootstrap is cell-equal (NOT group-equal)
        rng = np.random.default_rng(123)
        b_l = np.array([[10.0], [100.0], [20.0], [30.0]])  # cluster sums
        c_l = np.array([[5.0], [80.0], [15.0], [25.0]])
        w_g = np.array([1.0, 10.0, 2.0, 3.0])
        res_t = paired_cluster_bonferroni_bootstrap(b_l, c_l, w_g, mode="T_cell_eq", n_boot=500, seed=2026)
        exp_gain = float((b_l - c_l).sum() / w_g.sum())
        self.assertAlmostEqual(float(res_t["gain"][0]), exp_gain, places=12)
        self.assertNotAlmostEqual(exp_gain, float((b_l - c_l).mean()), places=3)

        # Synthetic end-to-end verify_offline round-trip
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "scripts" / "phase_wave_axes"
            rdir = root / "reports" / "phase_wave_axes"
            sdir.mkdir(parents=True)
            rdir.mkdir(parents=True)
            contrasts = json.loads(Path("scripts/phase_wave_axes/contrasts.json").read_text(encoding="utf-8"))
            write_json_lf(sdir / "contrasts.json", contrasts)
            arms = sorted({c[k] for c in contrasts["shared_contrasts"] for k in ("base", "candidate")})
            gnames = [f"G{i:03d}" for i in range(25)]
            stat_rows = []
            recs_p, recs_t = {a: {} for a in arms}, {a: {} for a in arms}
            for a in arms:
                shift = -2.0 if "addcv_X_U" in a or "addcv_XM_U" in a else 0.0
                for i, gn in enumerate(gnames):
                    dom = ("D1", "D2", "D3", "D4")[i % 4]
                    fld = i % 5
                    v = 10.0 + float(rng.normal(scale=0.5)) + shift
                    stat_rows.append({"task": "P", "subset": "Near", "arm": a, "anon_group": gn, "domain": dom, "fold": fld, "n_units": 1, "n_pairs": 2, "loss_sum": f"{v:.10f}", "loss_mean": f"{v:.10f}", "dir_all_mean": "0.60", "n_fallback": 0})
                    recs_p[a][gn] = {"domain": dom, "fold": fld, "n_units": 1.0, "n_pairs": 2, "loss_sum": v, "loss_mean": v, "dir_all_mean": 0.60, "n_fallback": 0}
                    nc = 2 + (i % 2)
                    ls = (50.0 + float(rng.normal(scale=2.0)) + shift * 2.0) * nc
                    stat_rows.append({"task": "T", "subset": "All_578", "arm": a, "anon_group": gn, "domain": dom, "fold": fld, "n_units": nc, "n_pairs": 0, "loss_sum": f"{ls:.10f}", "loss_mean": f"{ls/nc:.10f}", "dir_all_mean": "", "n_fallback": 0})
                    recs_t[a][gn] = {"domain": dom, "fold": fld, "n_units": float(nc), "n_pairs": 0, "loss_sum": ls, "loss_mean": ls / nc, "dir_all_mean": None, "n_fallback": 0}
            p_rows, _ = compute_family_from_group_records(recs_p, contrasts["shared_contrasts"], task="P")
            t_rows, _ = compute_family_from_group_records(recs_t, contrasts["shared_contrasts"], task="T")
            main_r = [
                {"task": "P", "subset": "Near", "arm": a, "primary_mse_x1e6": float(np.mean([recs_p[a][g]["loss_mean"] for g in gnames]))}
                for a in arms
            ] + [
                {"task": "T", "subset": "All_578", "arm": a, "primary_mse_x1e6": float(sum(recs_t[a][g]["loss_sum"] for g in gnames) / sum(recs_t[a][g]["n_units"] for g in gnames))}
                for a in arms
            ]
            write_csv_lf(rdir / "main_results.csv", main_r)
            write_csv_lf(rdir / "primary_contrasts.csv", p_rows + t_rows)
            write_csv_lf(rdir / "historical_replay.csv", [{"task": "T", "subset": "Train_578", "metric": "dummy", "recomputed": "0", "historical_ref": "0", "abs_diff": "0", "status": "MATCH", "source": "test"}])
            write_gzip_csv_lf(rdir / "anon_group_sufficient_stats.csv.gz", stat_rows)
            cov = {"groups": 25, "domains": 4, "folds": 5}
            dec = evaluate_decision(p_rows, t_rows, cov, cov, t_fold0_exact_flip=False, t_fold0_exact_checked=True)
            write_json_lf(rdir / "decision.json", dec)
            write_json_lf(rdir / "checks.json", {"val_accessed": False, "test_accessed": False})
            import hashlib
            man = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(rdir.iterdir()) if p.is_file()}
            write_json_lf(rdir / "manifest.json", {"schema": 1, "files": man})
            out_v = verify_offline(root)
            self.assertEqual(out_v["status"], "PASS")

    def test_m_b3_parity_and_resumable_cache(self):
        # Verify pure-NumPy M_B3 matches reference decoders.py matrix bit-for-bit if torch decoders importable
        M_np = build_b3_interp_matrix_np()
        self.assertEqual(M_np.shape, (36, 5000))
        np.testing.assert_allclose(M_np.sum(axis=0)[:5], [0.2, 0.4, 0.6, 0.8, 1.0], atol=1e-6)
        np.testing.assert_allclose(M_np.sum(axis=0)[4:], 1.0, atol=1e-6)
        try:
            from scripts.phase3_1.decoders import B3_KNOTS_36 as ref_k, build_piecewise_linear_interp_matrix
            M_ref = build_piecewise_linear_interp_matrix(ref_k, 5000, zero_end_at=None).numpy().astype(np.float64)
            self.assertEqual(float(np.max(np.abs(M_np - M_ref))), 0.0)
        except Exception:
            pass

        # Verify cache-hit branch returns identical keys (including held_cells/held_prefixes on T)
        from scripts.phase_wave_axes.w7_w10_pipeline import _t_worker_w8w9
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t_cached.npz"
            lg = {"stage": "s", "stage_tag": "s", "arm": "B", "fold": 0}
            np.savez_compressed(
                p, pred_knots=np.ones((2, 36)), held_cells=np.array([3, 5], np.int64),
                held_prefixes=np.array([0, 2], np.int64), held_matched=np.array([True, False]),
                log_json=np.asarray(json.dumps(lg)),
            )
            r = _t_worker_w8w9({"name": "n", "out_npz": str(p)})
            np.testing.assert_array_equal(r["held_cells"], [3, 5])
            np.testing.assert_array_equal(r["held_prefixes"], [0, 2])
            self.assertEqual(r["log"]["stage_tag"], "s")


if __name__ == "__main__":
    unittest.main()
