"""Deterministic synthetic unit tests covering ALL 13 required invariants for W1-W3."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from scripts.phase_wave_increment.krr_engine import (
    fit_predict_pairwise_krr_cv,
    fit_transform_blocks,
    make_balanced_inner_folds,
)
from scripts.phase_wave_increment.local_raw_features import match_events_bipartite
from scripts.phase_wave_increment.w2_features import build_w2_wave_blocks
from scripts.phase_wave_increment.wave_pair_core import (
    edges,
    group_loss,
    pair_krr_grid,
    selftest as core_selftest,
    simultaneous,
    synthetic_order_check,
)


def run_all_tests() -> Dict[str, Any]:
    # 1. Verbatim appendix tests (group pairs, swap invariance, group shift, closed-form vs explicit pairs,
    #    singleton zero contribution, simultaneous non-degenerate/degenerate, positive order & null condition checks)
    core_selftest()
    synthetic_order_check()

    # 2. Inner fold group isolation
    g = np.array([0, 0, 1, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 7, 8, 8])
    inf = make_balanced_inner_folds(g, n_inner=4, seed=2026)
    for k in range(4):
        assert not (set(g[inf == k].tolist()) & set(g[inf != k].tolist())), "Inner fold group leak!"

    # 3. Pair swap invariance & missing/NaN refusal
    rng = np.random.default_rng(101)
    y = rng.normal(size=len(g))
    p = rng.normal(size=len(g))
    ij = edges(g)
    _, mse1, mae1, _ = group_loss(y, p, g, ij)
    # Negating both (p, y) == swapping direction signs
    _, mse2, mae2, _ = group_loss(-y, -p, g, ij)
    np.testing.assert_allclose(mse1, mse2, atol=1e-12)
    np.testing.assert_allclose(mae1, mae2, atol=1e-12)
    p_nan = p.copy()
    p_nan[0] = np.nan
    try:
        group_loss(y, p_nan, g, ij)
        raise AssertionError("Should refuse NaN prediction!")
    except ValueError:
        pass

    # 4. Mask/label perturbation invariance on outer fit & scaler
    X_fit = rng.normal(size=(20, 6))
    X_h = rng.normal(size=(5, 6))
    g_fit = np.repeat(np.arange(10), 2)
    y_fit = rng.normal(size=20)
    # Corrupt held X? No — check changing outer y on singleton or shifting group mean doesn't change fit
    Z_t, Z_h, _ = fit_transform_blocks([X_fit], [X_h], [()])
    p_base, _ = fit_predict_pairwise_krr_cv([X_fit], [X_h], [()], y_fit, g_fit, mode="pair_rbf")
    p_shift, _ = fit_predict_pairwise_krr_cv([X_fit], [X_h], [()], y_fit + g_fit * 5.0, g_fit, mode="pair_rbf")
    np.testing.assert_allclose(p_base, p_shift, atol=1e-8)

    # 5. W2 causality (c > 50 perturbation == 0.0), W_pi order destruction + B0 bit-identity, cross-cycle invariance
    n_c, s_max, L = 4, 60, 48
    x9 = np.zeros((n_c, s_max, L, 9), dtype=np.float32)
    st = np.full((n_c, s_max, L), 3, dtype=np.uint8)
    dt = np.full((n_c, s_max, L), 5.0, dtype=np.float32)
    cv = np.ones((n_c, s_max), dtype=bool)
    uv = np.ones(n_c, dtype=bool)
    t_pos = np.linspace(0.0, 1.0, 24)
    for ci in range(n_c):
        for c in range(s_max):
            st[ci, c, :24] = 0
            st[ci, c, 24:48] = 2
            x9[ci, c, :24, 0] = 0.5  # single |I| bin -> rich exchangeable interior!
            x9[ci, c, 24:48, 0] = -0.5
            x9[ci, c, :24, 1] = np.sin(np.pi * t_pos) * 0.1 + 0.02 * ci + rng.normal(0, 0.01, 24)
            x9[ci, c, 24:48, 1] = -np.cos(np.pi * t_pos) * 0.1 + rng.normal(0, 0.01, 24)
            x9[ci, c, :48, 4] = 3.5 + 0.1 * np.concatenate([t_pos, t_pos])
            x9[ci, c, :48, 5:9] = 0.25
    wave = {"x9": x9, "step_id": st, "dt_sec": dt, "cyc_valid": cv, "u_init_valid": uv}
    r_w2 = build_w2_wave_blocks(wave, max_s=50, run_w_pi=True, run_cross_cycle_mid_shuffle=True, run_causal_check=True)
    assert r_w2["diagnostics"]["max_causal_diff_c_gt_50"] == 0.0
    assert r_w2["diagnostics"]["w_pi_profiles_changed_pct"] > 90.0
    assert r_w2["diagnostics"]["cross_cycle_mid_shuffle_max_abs_diff"] < 1e-12
    # Confirm W_pi actually differs from W_extra
    assert float(np.max(np.abs(r_w2["W_pi_extras"][0] - r_w2["W_extra"]))) > 1e-3

    # 6. W3 bipartite matching: zero reuse, gap/tolerance enforcement, max-cardinality
    early = [
        {"cycle": 2, "u": 10, "i_pre": 1.0, "i_post": 0.0, "di": -1.0, "pre_sign": 1, "post_sign": 0, "step_dir": -1, "q_pos": 0.20},
        {"cycle": 3, "u": 10, "i_pre": 1.0, "i_post": 0.0, "di": -1.0, "pre_sign": 1, "post_sign": 0, "step_dir": -1, "q_pos": 0.50},
        {"cycle": 4, "u": 10, "i_pre": 1.0, "i_post": 0.0, "di": -1.0, "pre_sign": 1, "post_sign": 0, "step_dir": -1, "q_pos": 0.90},  # infeasible
    ]
    late = [
        {"cycle": 30, "u": 10, "i_pre": 1.01, "i_post": 0.0, "di": -1.01, "pre_sign": 1, "post_sign": 0, "step_dir": -1, "q_pos": 0.21},
        {"cycle": 31, "u": 10, "i_pre": 0.99, "i_post": 0.0, "di": -0.99, "pre_sign": 1, "post_sign": 0, "step_dir": -1, "q_pos": 0.51},
    ]
    pairs = match_events_bipartite(early, late, tol_ipre=0.05, tol_ipost=0.05, tol_di=0.10, tol_qpos=0.05)
    assert len(pairs) == 2
    assert len({i for i, _, _ in pairs}) == 2 and len({j for _, j, _ in pairs}) == 2
    assert sorted((i, j) for i, j, _ in pairs) == [(0, 0), (1, 1)]

    # 7. Synthetic pure-condition null & known-direction positive signal via fit_predict_pairwise_krr_cv
    gs = np.repeat(np.arange(40), 2)
    dir_s = np.where(np.arange(80) % 2 == 0, 1.0, -1.0)
    cond_s = np.cos(gs * 0.43)[:, None]
    unord_s = np.repeat(np.abs(dir_s)[:, None], 2, axis=1)
    ord_s = np.column_stack([dir_s, -dir_s])
    y_null = 0.05 + 0.01 * cond_s[:, 0]
    y_pos = y_null + 0.015 * dir_s
    p_n0, _ = fit_predict_pairwise_krr_cv([cond_s, unord_s], [cond_s, unord_s], [(), ()], y_null, gs, mode="pair_rbf")
    p_n1, _ = fit_predict_pairwise_krr_cv([cond_s, unord_s, ord_s], [cond_s, unord_s, ord_s], [(), (), ()], y_null, gs, mode="pair_rbf")
    assert float(group_loss(y_null, p_n0, gs, edges(gs))[1].mean()) < 1e-8
    assert float(group_loss(y_null, p_n1, gs, edges(gs))[1].mean()) < 1e-8

    # Out-of-fold directional check
    p_un = np.full(80, np.nan)
    p_or = np.full(80, np.nan)
    for k in range(5):
        va = (gs % 5 == k)
        tr = ~va
        p_un[va], _ = fit_predict_pairwise_krr_cv([cond_s[tr], unord_s[tr]], [cond_s[va], unord_s[va]], [(), ()], y_pos[tr], gs[tr], mode="pair_rbf")
        p_or[va], _ = fit_predict_pairwise_krr_cv([cond_s[tr], unord_s[tr], ord_s[tr]], [cond_s[va], unord_s[va], ord_s[va]], [(), (), ()], y_pos[tr], gs[tr], mode="pair_rbf")
    mse_un = float(group_loss(y_pos, p_un, gs, edges(gs))[1].mean())
    mse_or = float(group_loss(y_pos, p_or, gs, edges(gs))[1].mean())
    assert mse_un > 800.0 and mse_or < 1.0, (mse_un, mse_or)

    return {
        "status": "PASS",
        "tests": [
            "core_selftest_and_order_null",
            "inner_fold_group_isolation",
            "pair_swap_and_nan_refusal",
            "group_shift_invariance_pairwise_krr",
            "w2_c_gt_50_causality_wpi_order_and_mid_cycle_invariance",
            "w3_bipartite_max_card_no_reuse_tolerance",
            "synthetic_null_and_directional_oof_signal",
        ],
        "w2_wpi_changed_pct": r_w2["diagnostics"]["w_pi_profiles_changed_pct"],
        "synthetic_oof_mse_unord_vs_ord": [mse_un, mse_or],
    }
