"""Comprehensive offline synthetic unit tests for phase_response_audit (E1-E4). ZERO GPU, ZERO raw data."""
from __future__ import annotations

import numpy as np

from scripts.phase_response_audit.ElectroSSM_E1_train578 import analytic as e1_analytic, tests as e1_verbatim_tests
from scripts.phase_response_audit.e1_audit import detect_extended_plateau_pattern, extract_cycle_events
from scripts.phase_response_audit.e2_identifiability import (
    RC_4,
    infinite_horizon_relaxation_cond,
    recurrence_qs_segment,
    residualize_s_energy,
    synthetic_recovery_on_grids,
)
from scripts.phase_response_audit.e3_e4_eval import rbf_krr_fit_predict
from scripts.phase_response_audit.e3_e4_features import _aggregate_prefix_e3_blocks, e4_match_weights


def _test_e1_edge_cases() -> None:
    # 1) Time reset (dt < 0)
    t = np.r_[np.arange(10) * 5.0, np.arange(10) * 5.0]
    i = np.r_[np.ones(10), np.zeros(10)]
    r = extract_cycle_events(t, i)
    assert r["quality"]["dt_neg"] == 1 and not r["flags"]["after_load"]

    # 2) Missing values (NaN)
    t2 = np.arange(25) * 5.0
    i2 = np.r_[np.ones(10), np.nan, np.zeros(14)]
    r2 = extract_cycle_events(t2, i2)
    assert r2["quality"]["n_nan"] == 1 and not r2["flags"]["after_load"]

    # 3) Low-frequency sampling (dt=600s > 300s)
    r3 = extract_cycle_events(np.arange(5) * 600.0, np.r_[1.0, 1.0, 0.0, 0.0, 0.0])
    assert not r3["observed"]

    # 4) First segment rest (cycle-start rest excluded from after_load onset)
    t4 = np.arange(30) * 5.0
    r4 = extract_cycle_events(t4, np.r_[np.zeros(10), np.ones(20)])
    assert r4["flags"]["low_run"] and not r4["flags"]["after_load"]

    # 5) No rest (constant charge only)
    r5 = extract_cycle_events(np.arange(30) * 5.0, np.ones(30))
    assert not r5["flags"]["low_sample"] and r5["flags"]["no_event"] and len(r5["plateaus_chg"]) == 1

    # 6) Reverse order (discharge -> rest -> charge)
    r6 = extract_cycle_events(np.arange(40) * 5.0, np.r_[np.full(15, -1.0), np.zeros(10), np.full(15, 1.0)])
    assert r6["flags"]["dis_stop"] and r6["flags"]["after_load"] and not r6["v6_chg_rest_dis"]

    # 7) Single CC segment
    r7 = extract_cycle_events(np.arange(20) * 5.0, np.full(20, 0.5))
    assert r7["plateaus_chg"] == [0.5] and not r7["flags"]["loaded_step"]

    # 8) Same first plateau, different subsequent multi-step plateau -> extended detector catches it!
    seq_a = [(1.0, 1.0)] * 5 + [(1.0, 2.0)] * 5
    ext = detect_extended_plateau_pattern(seq_a)
    assert ext["seq_change"] is True and ext["alternating"] is False

    # 9) Alternating A-B-A-B pattern
    seq_alt = [(1.0,), (2.0,)] * 6
    ext2 = detect_extended_plateau_pattern(seq_alt)
    assert ext2["alternating"] is True


def _test_e2_analytic_and_cond() -> None:
    rng = np.random.default_rng(710)
    dt = np.exp(rng.normal(1.6, 0.8, 299))
    i_c = np.repeat(rng.normal(size=10), 30)
    i_c[60:95] = 0.0
    eps = 1e-5
    q, s = recurrence_qs_segment(dt, i_c, RC_4, warm_init=False)
    qp, _ = recurrence_qs_segment(dt, i_c, RC_4 * np.exp(eps), warm_init=False)
    qm, _ = recurrence_qs_segment(dt, i_c, RC_4 * np.exp(-eps), warm_init=False)
    err = float(np.max(np.abs((qp - qm) / (2.0 * eps) - s)))
    assert err < 1e-8, f"E2 s_k derivative err={err}"

    # Constant current with warm init (q_prev = i, s_prev = 0) -> s MUST stay 0.0
    qc, sc = recurrence_qs_segment(np.full(20, 5.0), np.full(21, 1.5), RC_4, warm_init=True)
    assert float(np.max(np.abs(sc))) == 0.0
    assert float(np.max(np.abs(qc - 1.5))) < 1e-12

    # Infinite-horizon pure-relaxation condition numbers (~41.33 Fick, ~6.86 RC)
    ih = infinite_horizon_relaxation_cond()
    assert abs(ih["Fick"]["design_cond"] - 41.330754257181326) < 1e-6
    assert abs(ih["RC"]["design_cond"] - 6.857422053579732) < 1e-6

    # Synthetic recovery check on a clean multi-step grid
    dt_s = np.full(119, 5.0)
    i_s = np.r_[np.full(30, 1.0), np.full(30, 0.0), np.full(30, -0.5), np.full(30, 0.5)]
    rec = synthetic_recovery_on_grids([("syn", dt_s, i_s)], RC_4)
    r0_clean = [r for r in rec if r["noise_mv"] == 0.0 and r["fit_warm_init"] is True][0]
    assert r0_clean["recon_rmse_mv"] < 0.1
    assert 0.0 <= residualize_s_energy(s, i_c, q, np.cumsum(np.r_[0.0, i_c[1:] * dt / 3600.0])) <= 1.0


def _test_e3_e4_causality_krr_and_uniform_reduction() -> None:
    rng = np.random.default_rng(711)
    # Causality + D_shuffle endpoint invariance
    valid = np.zeros((100, 3), dtype=bool)
    valid[:30, 0] = True
    resp = rng.normal(size=(100, 3, 5))
    key = rng.normal(size=(100, 3, 5))
    a10 = _aggregate_prefix_e3_blocks(valid, resp, key, 10, 0)
    vp, rp, kp = valid.copy(), resp.copy(), key.copy()
    vp[10:] = True
    rp[10:] += 100.0
    kp[10:] -= 50.0
    a10p = _aggregate_prefix_e3_blocks(vp, rp, kp, 10, 0)
    for k in ("U", "R", "D", "D_eqwt", "D_4stat", "D_shuffle"):
        assert float(np.max(np.abs(a10[k] - a10p[k]))) == 0.0
    # Preserve first-3 ref and end -> diff columns in D_shuffle == D
    assert float(np.max(np.abs(a10["D_shuffle"][:, 5:10] - a10["D"][None, 5:10]))) == 0.0

    # E4 identical keys MUST reduce exactly to uniform mean
    k_same = np.tile(np.array([1.0, 0.0, 1.0, 3.0, 1.0]), (7, 1))
    j_cyc = np.arange(1, 8)
    wp = e4_match_weights(k_same, k_same[0], j_cyc, 10, "E4_proto_kernel", bandwidth=1.0)
    wu = e4_match_weights(k_same, k_same[0], j_cyc, 10, "E4_hist_mean")
    np.testing.assert_allclose(wp, wu, atol=1e-14)

    # RBF KRR exact-map solver smoke check
    M, D, K = 36, 5, 36
    Z = rng.normal(size=(M, D))
    Zh = rng.normal(size=(6, D))
    G_f = np.repeat(np.eye(K, dtype=np.float64)[None, :, :], M, axis=0)
    rhs_f = rng.normal(size=(M, K))
    c_sq_f = np.sum(rhs_f ** 2, axis=1)
    rw_f = np.full(M, 1.0 / M)
    grp_f = np.arange(M) % 8
    kh, Phi_f, info = rbf_krr_fit_predict(Z, Zh, G_f, rhs_f, c_sq_f, rw_f, grp_f, gamma_mults=(1.0,), lams=(0.01, 0.1))
    assert kh.shape == (6, K) and info["rel_res"] < 1e-6 and Phi_f.shape[0] == M


def run_all_tests() -> dict:
    e1_verbatim_tests()
    an = e1_analytic()
    _test_e1_edge_cases()
    _test_e2_analytic_and_cond()
    _test_e3_e4_causality_krr_and_uniform_reduction()
    return {
        "status": "PASS",
        "e1_analytic": an,
        "tests": [
            "e1_verbatim_tests",
            "e1_9_edge_cases_and_extended_plateaus",
            "e2_analytic_s_derivative_warm_const_cond_41.33_6.86_and_recovery",
            "e3_causality_d_shuffle_endpoints_and_rbf_krr",
            "e4_identical_keys_exact_uniform_mean",
        ],
    }


if __name__ == "__main__":
    print(run_all_tests())
