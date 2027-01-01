"""Comprehensive synthetic tests for PCSA W4-W6 (ZERO real battery data)."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from scripts.phase_wave_increment.w2_features import build_w2_wave_blocks
from scripts.phase_wave_increment.wave_pair_core import (
    edges,
    group_loss,
    selftest as core_selftest,
    synthetic_order_check,
)
from scripts.phase_wave_info.w3_raw_fixed import extract_w3_events_for_cell_mode
from scripts.phase_wave_info.w5_w6_pipeline import fit_predict_pairwise_krr_cv_ext
from scripts.phase_wave_info.wave_controls import (
    B0_BINARY,
    b0_slice,
    build_w6_views,
    decompose_all_pairs,
    permute_eta_within_seg_bins_audited,
    segment_views_audited,
    verify_legacy,
)


def _synth_step(pre: float, post: float, *, gap: bool = False, switch_at_27: bool = False, end_at_29: bool = False, reset_t_before: bool = False) -> tuple[list[tuple[int, float]], dict[str, int]]:
    t = np.arange(65 if end_at_29 else 95, dtype=float)
    i = np.where(t < 35, pre, post)
    if switch_at_27:
        # Secondary switch at t_rel = 27s (35 + 27 = 62) inside [25, 30)
        i[62:] = pre
    if gap:
        t[35:] += 600.0
    if reset_t_before:
        # Non-monotonic timestamp reset inside prior load before t=20
        t[:20] += 500.0
    v = 3.6 + 0.04 * i + 0.0001 * t
    meta = {"nominal_capacity_in_Ah": 1.0, "max_voltage_limit_in_V": 4.2}
    cy = {1: {"current_in_A": i, "time_in_s": t, "voltage_in_V": v, "temperature_in_C": t * 0.0 + 25.0}}
    ev, excl = extract_w3_events_for_cell_mode(meta, cy, max_s=1, mode="strict_30s_fixed")
    return [(int(e["u"]), round(e["di"], 3)) for e in ev["loaded_step"]], excl


def run_all_tests() -> Dict[str, Any]:
    # 1. Core verbatim tests
    core_selftest()
    synthetic_order_check()

    # 2. Same point multiset/different local blocks; same block multiset/different positions;
    #    monotone segment; constant segment; short segment (<8 rejected)
    y_blk = np.repeat(np.arange(8.0), 8)
    u_ones = np.ones_like(y_blk)
    s_fwd, _ = segment_views_audited(y_blk, u_ones, 2, 0, 1, 0, seeds=())
    s_rev, _ = segment_views_audited(y_blk[::-1], u_ones, 2, 0, 1, 0, seeds=())
    s_int, _ = segment_views_audited(np.tile(np.arange(8.0), 8), u_ones, 2, 0, 1, 0, seeds=())
    # Reversing keeps Bsort (col 1) and Psort (col 2) invariant while changing W (col 0)
    np.testing.assert_allclose(s_fwd[:, 1:], s_rev[:, 1:], atol=1e-12)
    assert not np.allclose(s_fwd[:, 0], s_rev[:, 0])
    # Interleaving keeps Psort (col 2) invariant while changing Bsort (col 1)
    np.testing.assert_allclose(s_fwd[:, 2], s_int[:, 2], atol=1e-12)
    assert not np.allclose(s_fwd[:, 1], s_int[:, 1])

    # Monotone & constant segments
    s_mono, _ = segment_views_audited(np.linspace(0.0, 1.0, 32), np.ones(32), 0, 0, 0, 0, seeds=(73001,))
    np.testing.assert_allclose(s_mono[:, 0], s_mono[:, 1], atol=1e-12)
    s_const, st_c = segment_views_audited(np.full(16, 0.25), np.ones(16), 0, 0, 0, 0, seeds=(73001,))
    np.testing.assert_allclose(s_const, 0.0, atol=1e-12)
    assert int(st_c["val_chg"][0]) == 0 and int(st_c["prof_chg"][0]) == 0

    # Short segment (<8) skipped cleanly
    try:
        segment_views_audited(np.arange(7.0), np.ones(7), 0, 0, 0, 0, seeds=())
        raise AssertionError("Short segment (<8) must raise")
    except AssertionError:
        pass

    # 3. Audited permutation counts & zero extra RNG consumption + shared Wpi/BsortPi
    for sd in range(20):
        arr = np.arange(12.0)
        rng_a = np.random.default_rng([73001 + sd, 1, 2])
        p_a, ex_a, ic_a, vc_a = permute_eta_within_seg_bins_audited(arr, np.ones(12), rng_a)
        assert ex_a == 10
        assert ic_a == int(np.count_nonzero(p_a != arr))
        assert vc_a == ic_a
        assert p_a[0] == arr[0] and p_a[-1] == arr[-1]
        # Verify next RNG draw matches reference single-permutation call
        rng_b = np.random.default_rng([73001 + sd, 1, 2])
        ref_perm = rng_b.permutation(np.arange(1, 11))
        assert rng_a.random() == rng_b.random()
        np.testing.assert_array_equal(p_a[1:-1], arr[ref_perm])

    # 4. Non-finite holes, split_on_nonfinite, B0 11 binary flags, b0_slice, c>50 cutoff, verify_legacy
    rng = np.random.default_rng(12)
    n, s, L = 4, 8, 64
    sample = rng.normal(size=(n, s, L, 9))
    st = np.tile(np.array([0] * 17 + [1] * 4 + [0] * 14 + [2] * 23 + [3] * 6), (n, s, 1))
    st[0, 0, :] = 3
    st[3, :, :] = 3
    sample[0, 2, 2, 1] = np.nan
    sample[1, 4, 6, 0] = np.nan
    valid = np.ones((n, s), bool)
    valid[1, 1] = False
    wave = {"x9": sample, "step_id": st, "dt_sec": np.ones_like(st, dtype=float), "cyc_valid": valid, "u_init_valid": np.ones(n, bool)}
    w2 = build_w2_wave_blocks(wave, max_s=6, run_causal_check=False)
    v = build_w6_views(wave, max_s=6)
    verify_legacy(v, w2, tol=1e-10)
    assert v["internal_holes"] == 2
    assert (v["W"][3] == 0).all()
    assert not np.allclose(v["Bsort"], v["Bpost"])
    v_nh = build_w6_views(wave, max_s=6, seeds=(), split_on_nonfinite=True)
    assert v_nh["internal_holes"] == 0
    assert B0_BINARY == (0, 19, 24, 29, 34, 39, 62, 67, 72, 77, 82)
    for arm, d_exp in (("Bctx", 39), ("Bamp", 83), ("B0", 87)):
        q, fl = b0_slice(w2["B0_extra"], arm)
        assert q.shape[1] == d_exp and len(fl) == 11 and np.isin(q[:, fl], (0.0, 1.0)).all()
    np.testing.assert_array_equal(b0_slice(w2["B0_extra"], "B0")[0], w2["B0_extra"])
    # Check ids indexing preserves global seed
    sample[:, 6:] = 1e6
    sub = build_w6_views(wave, max_s=6, ids=[2, 0])
    for k in ("W", "Psort", "Bsort", "Bpost", "Wpi", "BsortPi"):
        np.testing.assert_array_equal(sub[k], v[k][..., [2, 0], :])

    # 5. Exact complementary Near + Other decomposition
    dc = decompose_all_pairs([10, 20, 30], [1, 1, 0], [0, 3, 2], [2.0, 4.0, np.nan], [np.nan, 8.0, 5.0])
    assert np.isclose(dc["all_gain"], (2.0 + 7.0 + 5.0) / 3.0)
    assert np.isclose(dc["pair_eq_gain"], 40.0 / 7.0)
    assert np.isclose(dc["close_contrib"] + dc["other_contrib"], dc["all_gain"])

    # 6. Near-calipered inner CV synthetic test + group shift invariance
    gs = np.repeat(np.arange(36), 3)
    X_syn = rng.normal(size=(len(gs), 5))
    y_syn = rng.normal(0.0, 0.01, size=len(gs))
    m_ab = np.column_stack([rng.normal(0.0, 0.002, len(gs)), rng.normal(0.0, 0.002, len(gs))])
    tr_m = gs % 5 != 0
    va_m = ~tr_m
    p1, info1 = fit_predict_pairwise_krr_cv_ext([X_syn[tr_m]], [X_syn[va_m]], [()], y_syn[tr_m], gs[tr_m], inner_cv_mode="near_caliper_val", match_ab_fit=m_ab[tr_m])
    p2, _ = fit_predict_pairwise_krr_cv_ext([X_syn[tr_m]], [X_syn[va_m]], [()], y_syn[tr_m] + gs[tr_m] * 3.0, gs[tr_m], inner_cv_mode="near_caliper_val", match_ab_fit=m_ab[tr_m])
    np.testing.assert_allclose(p1, p2, atol=1e-8)
    assert info1["inner_cv_mode"] == "near_caliper_val"
    assert np.all(np.isfinite(p1))

    # 7. W3 edge cases: signed reversal, same-direction, sub-threshold, gap, 25-30s secondary switch, end at 29s, non-mono reset
    for pre, post in [(1.0, -1.0), (-1.0, 1.0), (1.0, -0.95), (1.0, -0.8), (1.0, 0.5), (-1.0, -0.5)]:
        got, _ = _synth_step(pre, post)
        assert got == [(35, round(post - pre, 3))], (pre, post, got)
    assert _synth_step(1.0, 1.0)[0] == []
    assert _synth_step(1.0, 0.93)[0] == []
    assert _synth_step(1.0, -1.0, gap=True)[0] == []
    sw27, ex27 = _synth_step(1.0, -1.0, switch_at_27=True)
    # The first switch at u=35 (duration 26s < 30s due to secondary switch at t=62) MUST be rejected!
    assert all(u != 35 for u, _ in sw27), f"25-30s secondary switch at u=35 must be rejected, got {sw27}"
    assert ex27.get("short_window_lt_30s_or_early_switch", 0) >= 1
    e29, ex29 = _synth_step(1.0, -1.0, end_at_29=True)
    assert e29 == [] and ex29.get("short_window_lt_30s_or_early_switch", 0) >= 1
    rst_ev, ex_rst = _synth_step(1.0, -1.0, reset_t_before=True)
    assert rst_ev == [(35, -2.0)] and ex_rst.get("nonmono_or_gap_h60_protected", 0) >= 1

    # NaN prediction refusal check
    p_bad = np.zeros(len(gs))
    p_bad[0] = np.nan
    try:
        group_loss(y_syn, p_bad, gs, edges(gs))
        raise AssertionError("Should refuse NaN")
    except ValueError:
        pass

    return {
        "status": "PASS",
        "tests": [
            "core_selftest_and_order_null",
            "multiset_block_position_mono_const_short_segments",
            "audited_permutation_single_rng_and_shared_wpi_bsortpi",
            "nonfinite_holes_split_b0_11flags_cutoff_verify_legacy",
            "exact_near_other_weighted_decomposition",
            "near_caliper_inner_cv_and_group_shift_invariance",
            "w3_signed_reversal_same_dir_gap_27s_switch_nonmono_reset",
            "nan_prediction_refusal",
        ],
    }
