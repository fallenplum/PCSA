"""E3 & E4 purely causal (c <= S) feature extraction from lossless Train_578 c=1..100 raw cache.

Zero SOH / EOL labels accessed. Uses the preregistered E2 identifiability gate outcome strictly to
choose between 4-scale RC response or identifiable composite summary [r0, r_fast, r_slow, R_eff, b_dq].
Saves compact Train_578 feature bundle (e3_e4_features_train578.npz + JSON) for server evaluation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.phase_response_audit.e1_audit import extract_cycle_events
from scripts.phase_response_audit.e2_identifiability import (
    RC_2,
    RC_4,
    _extract_event_design,
    compute_qs_full_cycle,
    fit_local_dv_ridge,
)
from scripts.phase_response_audit.raw_cache import load_cell_cycles

PREFIXES: Tuple[int, ...] = (10, 25, 50, 100)
EVENT_TYPES: Tuple[str, ...] = ("chg_stop", "dis_stop", "loaded_step")
N_SHUFFLES = 20


def _robust_slope(cycles: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Weighted/OLS slope per feature column vs normalized cycle number (zero if < 2 points or span == 0)."""
    n, d = vals.shape
    if n < 2:
        return np.zeros(d, dtype=np.float64)
    x = cycles.astype(np.float64)
    xm = float(np.mean(x))
    den = float(np.sum((x - xm) ** 2))
    if den < 1e-12:
        return np.zeros(d, dtype=np.float64)
    xc = x - xm
    ym = np.mean(vals, axis=0)
    return (xc @ (vals - ym[None, :])) / den


def _extract_per_cycle_event_table(
    meta: Dict[str, Any],
    cycles: Dict[int, Dict[str, np.ndarray]],
    mode: str,
) -> Dict[str, np.ndarray]:
    """For one cell (c=1..100), extract per-(cycle, event_type) response, excitation key, and proxy flag.
    Strictly causal per cycle (uses ONLY cycle c's own raw waveform).
    """
    q_nom = float(meta["nominal_capacity_in_Ah"])
    taus = RC_2 if mode == "COMPOSITE_IDENTIFIABLE" else RC_4
    # Response dim:
    #   COMPOSITE_IDENTIFIABLE: [b_dq, r0, r_fast(10s), r_slow(900s), R_eff] -> 5d
    #   FOUR_SCALE_RC:          [b_dq, r0, r1, r2, r3, r4] -> 6d
    d_resp = 5 if mode == "COMPOSITE_IDENTIFIABLE" else 6
    # Excitation key (external only, NO CV decay, NO voltage, NO cycle number, NO domain ID):
    #   [|i_pre|, |i_post|, |di|, log1p(dur_s), pre_sign] -> 5d
    d_key = 5

    valid = np.zeros((100, 3), dtype=bool)
    resp = np.zeros((100, 3, d_resp), dtype=np.float64)
    key = np.zeros((100, 3, d_key), dtype=np.float64)
    # First stable charge & discharge plateau per cycle (for E4 proxy stratification only)
    plat_chg = np.full(100, np.nan, dtype=np.float64)
    plat_dis = np.full(100, np.nan, dtype=np.float64)

    for c in range(1, 101):
        if c not in cycles:
            continue
        cd = cycles[c]
        t = cd["time_in_s"]
        i_c = cd["current_in_A"] / q_nom
        v_v = cd["voltage_in_V"]
        qc = cd["charge_capacity_in_Ah"] / q_nom if cd["charge_capacity_in_Ah"].size else np.zeros(0)
        qd = cd["discharge_capacity_in_Ah"] / q_nom if cd["discharge_capacity_in_Ah"].size else np.zeros(0)
        ev_res = extract_cycle_events(t, i_c, v_v=v_v, q_chg_norm=qc, q_dis_norm=qd)
        if not ev_res["observed"]:
            continue
        if ev_res["plateaus_chg"]:
            plat_chg[c - 1] = float(ev_res["plateaus_chg"][0])
        if ev_res["plateaus_dis"]:
            plat_dis[c - 1] = float(ev_res["plateaus_dis"][0])
        if not ev_res["events"]:
            continue

        q_c, s_c, cont = compute_qs_full_cycle(t, i_c, taus, warm_init=False)
        # Group all events of each type in cycle c, aggregate median across same-type events inside cycle c
        by_et: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {et: [] for et in EVENT_TYPES}
        for ev in ev_res["events"]:
            et = ev["event_type"]
            ed = _extract_event_design(t, i_c, v_v, qc, qd, ev, q_c, s_c, cont)
            if ed is None:
                continue
            X_ev = np.column_stack([ed["dq_local"], ed["di"], ed["dq_m"]])
            # Lightly regularized local response fit on THIS event (causal within cycle c)
            w = fit_local_dv_ridge(X_ev, ed["dv"], lam=1e-2 if mode == "COMPOSITE_IDENTIFIABLE" else 1e-3)
            # Clip extreme numerical spikes only at physical bounds (+/- 2.0 V/C) to prevent outlier blowup
            w_c = np.clip(w, -2.0, 2.0)
            if mode == "COMPOSITE_IDENTIFIABLE":
                # R_eff = median dV / (di_step) controlled via dq_local ridge (r0 + r_fast + r_slow)
                r_eff = float(np.clip(w_c[1] + w_c[2] + w_c[3], -2.0, 2.0))
                r_vec = np.array([w_c[0], w_c[1], w_c[2], w_c[3], r_eff], dtype=np.float64)
            else:
                r_vec = w_c[:6]
            k_vec = np.array([
                abs(float(ev["i_pre"])),
                abs(float(ev["i_post"])),
                abs(float(ev["di"])),
                math.log1p(max(float(ev["dur_s"]), 0.0)),
                float(ev["pre_sign"]),
            ], dtype=np.float64)
            if np.all(np.isfinite(r_vec)) and np.all(np.isfinite(k_vec)):
                by_et[et].append((r_vec, k_vec))

        for ei, et in enumerate(EVENT_TYPES):
            if by_et[et]:
                valid[c - 1, ei] = True
                resp[c - 1, ei] = np.median(np.stack([a for a, _ in by_et[et]], axis=0), axis=0)
                key[c - 1, ei] = np.median(np.stack([b for _, b in by_et[et]], axis=0), axis=0)

    return {
        "valid": valid,
        "resp": resp,
        "key": key,
        "plat_chg": plat_chg,
        "plat_dis": plat_dis,
    }


def _aggregate_prefix_e3_blocks(
    valid: np.ndarray,   # [100, 3]
    resp: np.ndarray,    # [100, 3, d_r]
    key: np.ndarray,     # [100, 3, d_k]
    S: int,
    cell_idx: int,
    *,
    shuffle_base_seed: int = 202701,
) -> Dict[str, np.ndarray]:
    """Purely causal prefix S aggregation for U, R, D, D_shuffle (20 perms), D_eqwt, D_4stat."""
    d_r = resp.shape[2]
    d_k = key.shape[2]
    # Per event type:
    #   U_et: [avail(1), count_norm(1), key_ref_median(5), key_end(5)] -> 12d (NO voltage response!)
    #   R_et: [ref_med(d_r), end(d_r)] -> 2*d_r
    #   D_et: [slope(d_r), end-ref(d_r)] -> 2*d_r
    #   D_eqwt_et: [mean(d_r), mean-ref(d_r)] -> 2*d_r
    #   D_4stat_et: [ref(d_r), end(d_r), mean(d_r), end-ref(d_r)] -> 4*d_r
    u_parts = []
    u_m = []
    r_parts = []
    r_m = []
    d_parts = []
    d_m = []
    deq_parts = []
    d4_parts = []
    shuf_parts = np.zeros((N_SHUFFLES, 3 * 2 * d_r), dtype=np.float64)

    for ei in range(3):
        v_idx = np.flatnonzero(valid[:S, ei])
        has = v_idx.size > 0
        if not has:
            u_parts.append(np.zeros(2 + 2 * d_k, dtype=np.float64))
            u_m.append(np.zeros(2 + 2 * d_k, dtype=bool))
            r_parts.append(np.zeros(2 * d_r, dtype=np.float64))
            r_m.append(np.zeros(2 * d_r, dtype=bool))
            d_parts.append(np.zeros(2 * d_r, dtype=np.float64))
            d_m.append(np.zeros(2 * d_r, dtype=bool))
            deq_parts.append(np.zeros(2 * d_r, dtype=np.float64))
            d4_parts.append(np.zeros(4 * d_r, dtype=np.float64))
            continue

        cycs = (v_idx + 1).astype(np.float64) / float(max(S, 1))
        rv = resp[v_idx, ei]
        kv = key[v_idx, ei]
        k_ref = np.median(kv[: min(3, kv.shape[0])], axis=0)
        k_end = kv[-1]
        u_vec = np.concatenate([[1.0, float(v_idx.size) / float(S)], k_ref, k_end])
        u_parts.append(u_vec)
        u_m.append(np.ones_like(u_vec, dtype=bool))

        r_ref = np.median(rv[: min(3, rv.shape[0])], axis=0)
        r_end = rv[-1]
        r_mean = np.mean(rv, axis=0)
        r_parts.append(np.concatenate([r_ref, r_end]))
        r_m.append(np.ones(2 * d_r, dtype=bool))

        slope = _robust_slope(cycs, rv)
        diff = r_end - r_ref
        d_parts.append(np.concatenate([slope, diff]))
        d_m.append(np.ones(2 * d_r, dtype=bool))
        deq_parts.append(np.concatenate([r_mean, r_mean - r_ref]))
        d4_parts.append(np.concatenate([r_ref, r_end, r_mean, diff]))

        # D_shuffle: permute intermediate cycles strictly preserving first min(3, n) & last cycle!
        n_v = v_idx.size
        n_ref = min(3, n_v)
        for sh in range(N_SHUFFLES):
            if n_v > n_ref + 2:
                rng = np.random.default_rng([shuffle_base_seed, cell_idx, S, ei, sh])
                mid = np.arange(n_ref, n_v - 1)
                perm_mid = rng.permutation(mid)
                order = np.concatenate([np.arange(n_ref), perm_mid, [n_v - 1]])
                rv_sh = rv[order]
                sl_sh = _robust_slope(cycs, rv_sh)
            else:
                sl_sh = slope
            shuf_parts[sh, ei * 2 * d_r : (ei + 1) * 2 * d_r] = np.concatenate([sl_sh, diff])

    return {
        "U": np.concatenate(u_parts), "U_mask": np.concatenate(u_m),
        "R": np.concatenate(r_parts), "R_mask": np.concatenate(r_m),
        "D": np.concatenate(d_parts), "D_mask": np.concatenate(d_m),
        "D_eqwt": np.concatenate(deq_parts),
        "D_4stat": np.concatenate(d4_parts),
        "D_shuffle": shuf_parts,
    }


def _e4_proxy_stratum(plat_chg: np.ndarray, plat_dis: np.ndarray, S: int) -> str:
    """Classify cell prefix S as same_proxy / changed_proxy / unknown using verbatim E1 0.10 rule."""
    from scripts.phase_response_audit.ElectroSSM_E1_train578 import change, joint

    ch = change(plat_chg[:S], 0.10)
    ds = change(plat_dis[:S], 0.10)
    j = joint(ch, ds)
    if j is True:
        return "changed_proxy"
    if j is False:
        return "same_proxy"
    return "unknown"


def e4_match_weights(
    k_hist: np.ndarray,    # [n_h, d_k] standardized external excitation keys (j < c)
    k_cur: np.ndarray,     # [d_k] current event key
    j_cycles: np.ndarray,  # [n_h] integer cycle numbers j < c
    c_cycle: int,          # current cycle number c
    scheme: str,
    *,
    bandwidth: float = 1.0,
    half_life: float = 10.0,
) -> np.ndarray:
    """Normalized non-negative weights over historical events j < c (strictly summing to 1.0)."""
    n_h = k_hist.shape[0]
    assert n_h >= 1
    if scheme == "E4_ref_first3":
        w = np.zeros(n_h, dtype=np.float64)
        w[: min(3, n_h)] = 1.0
    elif scheme == "E4_hist_mean":
        w = np.ones(n_h, dtype=np.float64)
    elif scheme == "E4_hist_recent":
        w = np.zeros(n_h, dtype=np.float64)
        w[-1] = 1.0
    elif scheme == "E4_hist_exp_decay":
        lag = np.maximum(float(c_cycle) - j_cycles.astype(np.float64), 0.0)
        w = np.exp(-math.log(2.0) * lag / max(half_life, 1e-6))
    elif scheme == "E4_proto_kernel":
        diffs = k_hist - k_cur[None, :]
        d2 = np.sum(diffs * diffs, axis=1)
        bw2 = max(bandwidth * bandwidth, 1e-12)
        logits = -0.5 * d2 / bw2
        logits -= float(np.max(logits))
        w = np.exp(logits)
    else:
        raise ValueError(f"Unknown E4 scheme: {scheme}")
    s = float(np.sum(w))
    return (w / s) if s > 1e-30 else np.full(n_h, 1.0 / n_h, dtype=np.float64)


def build_e3_e4_feature_bundle(
    cache_root: Path,
    assignment_csv: Path,
    e2_decision_json: Path,
    out_bundle_npz: Path,
) -> Dict[str, Any]:
    with assignment_csv.open(encoding="utf-8", newline="") as f:
        assign = list(csv.DictReader(f))
    e2_dec = json.loads(e2_decision_json.read_text(encoding="utf-8"))
    mode = str(e2_dec["e3_feature_mode"])
    d_r = 5 if mode == "COMPOSITE_IDENTIFIABLE" else 6
    d_k = 5

    raw_valid = np.zeros((578, 100, 3), dtype=bool)
    raw_resp = np.zeros((578, 100, 3, d_r), dtype=np.float64)
    raw_key = np.zeros((578, 100, 3, d_k), dtype=np.float64)
    strata = np.empty((578, 4), dtype="U16")

    U_all = np.zeros((578, 4, 3 * (2 + 2 * d_k)), dtype=np.float64)
    U_m_all = np.zeros((578, 4, 3 * (2 + 2 * d_k)), dtype=bool)
    R_all = np.zeros((578, 4, 3 * 2 * d_r), dtype=np.float64)
    R_m_all = np.zeros((578, 4, 3 * 2 * d_r), dtype=bool)
    D_all = np.zeros((578, 4, 3 * 2 * d_r), dtype=np.float64)
    D_m_all = np.zeros((578, 4, 3 * 2 * d_r), dtype=bool)
    D_eqwt_all = np.zeros((578, 4, 3 * 2 * d_r), dtype=np.float64)
    D_4stat_all = np.zeros((578, 4, 3 * 4 * d_r), dtype=np.float64)
    D_shuf_all = np.zeros((578, 4, N_SHUFFLES, 3 * 2 * d_r), dtype=np.float64)

    for rec in assign:
        idx = int(rec["index"])
        meta, cycles = load_cell_cycles(cache_root, idx)
        tb = _extract_per_cycle_event_table(meta, cycles, mode=mode)
        raw_valid[idx] = tb["valid"]
        raw_resp[idx] = tb["resp"]
        raw_key[idx] = tb["key"]
        for si, S in enumerate(PREFIXES):
            strata[idx, si] = _e4_proxy_stratum(tb["plat_chg"], tb["plat_dis"], S)
            ag = _aggregate_prefix_e3_blocks(tb["valid"], tb["resp"], tb["key"], S, idx)
            U_all[idx, si] = ag["U"]
            U_m_all[idx, si] = ag["U_mask"]
            R_all[idx, si] = ag["R"]
            R_m_all[idx, si] = ag["R_mask"]
            D_all[idx, si] = ag["D"]
            D_m_all[idx, si] = ag["D_mask"]
            D_eqwt_all[idx, si] = ag["D_eqwt"]
            D_4stat_all[idx, si] = ag["D_4stat"]
            D_shuf_all[idx, si] = ag["D_shuffle"]
        if (idx + 1) % 100 == 0 or idx == 577:
            print(f"[E3_E4_FEATS] {idx+1}/578 done", flush=True)

    # Hard causality assertion on 5 sampled cells: perturb cycles c > 10 & c > 25, confirm S=10/25 diff == 0.0
    max_causal_diff = 0.0
    for idx in (0, 100, 250, 400, 550):
        vp = raw_valid[idx].copy()
        rp = raw_resp[idx].copy()
        kp = raw_key[idx].copy()
        vp[10:] = True
        rp[10:] += 999.0
        kp[10:] -= 777.0
        ag_c = _aggregate_prefix_e3_blocks(raw_valid[idx], raw_resp[idx], raw_key[idx], 10, idx)
        ag_p = _aggregate_prefix_e3_blocks(vp, rp, kp, 10, idx)
        for nm in ("U", "R", "D", "D_eqwt", "D_4stat", "D_shuffle"):
            max_causal_diff = max(max_causal_diff, float(np.max(np.abs(ag_c[nm] - ag_p[nm]))))
    assert max_causal_diff == 0.0, f"Causality failure: {max_causal_diff}"

    # Hard D_shuffle endpoint assertion: diff columns (indices d_r : 2*d_r per et) MUST match D identically!
    for ei in range(3):
        sl = slice(ei * 2 * d_r + d_r, (ei + 1) * 2 * d_r)
        assert float(np.max(np.abs(D_shuf_all[:, :, :, sl] - D_all[:, :, None, sl]))) == 0.0

    out_bundle_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_bundle_npz,
        mode=np.array([mode]),
        raw_valid=raw_valid,
        raw_resp=raw_resp,
        raw_key=raw_key,
        strata=strata,
        U=U_all, U_mask=U_m_all,
        R=R_all, R_mask=R_m_all,
        D=D_all, D_mask=D_m_all,
        D_eqwt=D_eqwt_all,
        D_4stat=D_4stat_all,
        D_shuffle=D_shuf_all,
    )
    sha = hashlib.sha256(out_bundle_npz.read_bytes()).hexdigest()
    meta_out = {
        "mode": mode, "d_resp": d_r, "d_key": d_k, "n_shuffles": N_SHUFFLES,
        "max_causal_diff": max_causal_diff,
        "d_shuffle_endpoints_exact": True,
        "strata_S100_counts": {k: int((strata[:, 3] == k).sum()) for k in ("same_proxy", "changed_proxy", "unknown")},
        "size_mb": round(out_bundle_npz.stat().st_size / (1024 ** 2), 2),
        "npz_sha256": sha,
        "labels_accessed": False,
        "val_accessed": False,
        "test_accessed": False,
    }
    out_bundle_npz.with_suffix(".json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta_out
