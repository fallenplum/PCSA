#!/usr/bin/env python3
"""CR-Final CLI: ElectroSSM frozen Layer-0 representation final audit.

Subcommands:
    selftest : Offline synthetic unit tests (ZERO GPU, ZERO raw data).
    audit    : Verify 25 Stage-1 extract/fit NPZs + 75 V5b e60.pt + 25 A0 resume.pt + V5b manifests.
    features : Build uncentered bases + single-pass GPU frozen Layer-0 replay (Tk, T4-Recent, T-Rand4, H_ref_mu).
    fit      : Fit all preregistered FP64 PCG linear probes strictly inside each (fold, seed).
    edf      : Compute head-conditional multi-output masked weighted EDF (exact small / SLQ primal / exact dual)
               and run fit-only bisection lambda matching to R16@0.01 (and T16@0.01).
    fuse     : Fixed-weight trajectory fusion on G7 with exact G7+M0 zero control & pointwise Net decomposition.
    analyze  : Aggregate all 25 units, 10k paired cluster x seed bootstrap, max-t simultaneous CIs, SVGs & verdicts.
    verify   : Offline independent recomputation from anonymous CSVs + manifest SHA256 audit (ZERO GPU/raw data).
    all      : Run audit -> features -> fit -> edf -> fuse -> analyze -> verify.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phase_cr_final.cr_final_basis import (
    PREFIXES,
    RANKS,
    build_fold_seed_bases,
    concat_dH_with_Qk,
    proj_dH_with_P,
)
from scripts.phase_cr_final.cr_final_edf import (
    compute_edf_exact_small,
    compute_edf_slq,
    match_lambda_to_edf,
)
from scripts.phase_cr_final.cr_final_fusion import (
    NON_ENDPOINT_WEIGHTS,
    WEIGHT_NAMES,
    build_weight_dict,
    score_fusion_unit,
)
from scripts.phase_cr_final.cr_final_replay import (
    reduce_replay_to_re,
    replay_layer0_hc_batch_torch,
)
from scripts.phase_cr_final.cr_final_stats import (
    BAND_NAMES,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CORE_7,
    OTHER_6,
    REQUIRED_GRID_BRANCHES,
    SEEDS,
    bootstrap_draws_from_shared,
    classify_verdicts,
    compute_family_max_t,
    make_shared_bootstrap_weights,
    paired_stat_summary,
    render_cr_final_svgs,
    verify_from_anonymous_artifacts,
)
from scripts.phase_cr_final.tests import run_all_tests
from scripts.phase_cr_probe.cr_scan import (
    MAIN_PHASE_INDICES,
    N_PHASES,
    R2C_PHASE_INDICES,
    compute_phase_weights_np,
    compute_re_cycle_indices_np,
    extract_layer0_pre_scan_tensors,
)
from scripts.phase_cr_probe.run_cr_probe import _build_standardized_pt_for_all_cycles as _build_std_pt_ref
from scripts.phase_cr_probe.probe_solver import (
    compute_row_weights,
    fit_apply_block_scaler,
    match_donors_fold,
    precompute_change_target_gram,
    solve_ridge_knots_pcg,
)
from scripts.phase_cr_probe.stats_and_report import (
    compute_traj_band_stats_np,
    loso_loco_ranges,
    sha256_file,
    write_csv,
)

EXPECTED_ORDER_SHA = "56de1292da05029f2c7b6a36ca66324f92fb2cd3dc06a947438e6c211eeca0f1"
EXPECTED_LOCK = "68c90ccf67ba191e08c801bc6e767bcd69c48627f7ba974b25bd193095cc429f"
EXPECTED_FOLDS = [116, 116, 116, 115, 115]
COMMON_BIN_COLS: Tuple[int, ...] = (0, 1, 2, 3, 4, 12, 16, 17, 18, 19, 20, 21, 22, 23, 24)
PRIMARY_LAM = 0.01
SENS_LAMS: Tuple[float, ...] = (0.001, 0.1)
SENS_ARMS: Tuple[str, ...] = (
    "M0", "P0", "P1", "P2", "P4", "GL4",
    "R1", "R2", "R4", "R8", "R16",
    "T1", "T2", "T4", "T8", "T16",
)
MATCH_ARMS_R: Tuple[str, ...] = (
    "R1", "R2", "R4", "R8", "R4-Recent", "Rand4_0", "Rand4_1", "Rand4_2",
    "P2", "GL4", "Concat-1", "Concat-2", "Concat-4",
)
MATCH_ARMS_T: Tuple[str, ...] = (
    "T1", "T2", "T4", "T8", "T4-Recent", "T-Rand4_0", "T-Rand4_1", "T-Rand4_2",
)


def _resolve_cr_cache(cr_out: Path) -> Path:
    if (cr_out / "extract_f0_s7.npz").is_file():
        return cr_out
    if (cr_out / "cache" / "extract_f0_s7.npz").is_file():
        return cr_out / "cache"
    return cr_out


def _code_hash() -> str:
    h = hashlib.sha256()
    d = Path(__file__).resolve().parent
    for fn in ("cr_final_basis.py", "cr_final_replay.py", "cr_final_edf.py", "cr_final_fusion.py", "cr_final_stats.py", "run_cr_final.py"):
        h.update(fn.encode("utf-8"))
        h.update((d / fn).read_bytes())
    return h.hexdigest()


def _parse_int_list(s: str) -> List[int]:
    return [int(x) for x in str(s).split(",") if x.strip() != ""]


def _setup_v5_imports(v5_data: Path, v5_out: Path) -> Tuple[Any, Any]:
    for p in (str(v5_data), str(v5_out)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import scripts as _scripts_pkg

    v5_scripts = str(v5_data / "scripts")
    if v5_scripts not in _scripts_pkg.__path__:
        _scripts_pkg.__path__.append(v5_scripts)
    from scripts.phase_electrossm_lite import run_electrossm_lite as lite
    from v5b_models import build_v5b_model

    return lite, build_v5b_model


def _set_strict_fp32_no_tf32() -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _select_device(dev_arg: str) -> Any:
    import torch

    if dev_arg != "auto":
        d = torch.device(dev_arg)
        if d.type == "cuda":
            torch.cuda.set_device(d)
        return d
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_i, best_free = 0, -1
    for i in range(torch.cuda.device_count()):
        fb, _ = torch.cuda.mem_get_info(i)
        if fb > best_free:
            best_free = fb
            best_i = i
    d = torch.device(f"cuda:{best_i}")
    torch.cuda.set_device(d)
    return d


def _build_std_pt_all_cycles(wave: Dict[str, Any], stats_dev: Dict[str, Any], device: Any) -> Tuple[Any, Any]:
    """Exact Stage-1 14d pt_in [578, 100, 192, 14] (5*tanh + eta_flag masking)."""
    pt_in, st, _ = _build_std_pt_ref(wave, stats_dev, device)
    return pt_in, st


def _atomic_savez(path: Path, **arrays: Any) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _build_arm_blocks(
    k: int,
    sd: int,
    fit_ids: np.ndarray,
    held_ids: np.ndarray,
    tr_mac: np.ndarray,
    ev_mac: np.ndarray,
    g_fit: np.ndarray,
    g_held: np.ndarray,
    h_fit: List[str],
    rv_fit: np.ndarray,
    zex: Any,
    zba: Any,
    zrp: Optional[Any],
) -> Dict[str, Any]:
    """Build exact feature blocks & masks for every CR-Final arm inside one (fold, seed)."""
    n_fit, n_held = len(fit_ids), len(held_ids)
    avail_all = zex["avail_re"].astype(bool)
    q_self_all = zex["q_self"].astype(np.float64)
    dH_full_all = zex["dH_full"].astype(np.float64)
    dH_rec_all = zex["dH_rec"].astype(np.float64)
    dH_mid_all = zex["dH_mid"].astype(np.float64)
    F_nat_all = zex["F_nat"].astype(np.float64)
    F_pool_all = zex["F_pool"].astype(np.float64)
    F_N_no7_all = zex["F_N_no7"].astype(np.float64)

    P_all = zba["P_all"].astype(np.float64)        # [4, 5, 8, 16, 16]
    U_all = zba["U_all"].astype(np.float64)        # [4, 5, 16, 16]
    mu_all = zba["mu_all"].astype(np.float64)      # [4, 5, 16]
    vb_all = zba["valid_basis"].astype(bool)       # [4, 5]
    U_sh = zba["U_shared"].astype(np.float64)      # [4, 16, 16]
    P_sh = zba["P_shared"].astype(np.float64)      # [4, 5, 16, 16]

    mp = list(MAIN_PHASE_INDICES)
    av_f_raw = avail_all[fit_ids][:, :, mp]
    av_h_raw = avail_all[held_ids][:, :, mp]

    # Exact Stage-1 donor mask logic (keeps 100% parity with phase_cr_probe!)
    q_don_f = np.zeros((n_fit, 4, 4, 16), dtype=np.float64)
    q_don_h = np.zeros((n_held, 4, 4, 16), dtype=np.float64)
    av_f = np.zeros_like(av_f_raw)
    av_h = np.zeros_like(av_h_raw)
    for si in range(4):
        di_f, dm_f, _ = match_donors_fold(
            tr_mac[:, si, :13], tr_mac[:, si, :13], g_fit, g_fit,
            av_f_raw[:, si], av_f_raw[:, si], h_fit, is_fit_target=True,
        )
        di_h, dm_h, _ = match_donors_fold(
            tr_mac[:, si, :13], ev_mac[:, si, :13], g_fit, g_held,
            av_f_raw[:, si], av_h_raw[:, si], h_fit, is_fit_target=False,
        )
        av_f[:, si] = av_f_raw[:, si] & dm_f & vb_all[si, mp][None, :]
        av_h[:, si] = av_h_raw[:, si] & dm_h & vb_all[si, mp][None, :]
        for p_i in range(4):
            mf = dm_f[:, p_i]
            if mf.any():
                q_don_f[mf, si, p_i] = q_self_all[fit_ids[di_f[mf, p_i]], si, mp[p_i]]
            mh = dm_h[:, p_i]
            if mh.any():
                q_don_h[mh, si, p_i] = q_self_all[fit_ids[di_h[mh, p_i]], si, mp[p_i]]

    s_oh_f = np.broadcast_to(np.eye(4, dtype=np.float64)[None, :, :], (n_fit, 4, 4)).copy()
    s_oh_h = np.broadcast_to(np.eye(4, dtype=np.float64)[None, :, :], (n_held, 4, 4)).copy()
    comm_f = np.concatenate([tr_mac, s_oh_f, av_f.astype(np.float64)], axis=2).reshape(-1, 25)
    comm_h = np.concatenate([ev_mac, s_oh_h, av_h.astype(np.float64)], axis=2).reshape(-1, 25)
    dyn_mf = np.repeat(av_f.reshape(-1, 4), 128, axis=1)
    dyn_mh = np.repeat(av_h.reshape(-1, 4), 128, axis=1)
    q_mf = np.repeat(av_f.reshape(-1, 4), 16, axis=1)
    q_mh = np.repeat(av_h.reshape(-1, 4), 16, axis=1)

    qs_f = q_self_all[fit_ids][:, :, mp]
    qs_h = q_self_all[held_ids][:, :, mp]

    def _proj_dH_mu(dH_src: np.ndarray, ids: np.ndarray) -> np.ndarray:
        out = np.zeros((len(ids), 4, 512), dtype=np.float64)
        for si in range(4):
            for p_i, ph in enumerate(mp):
                out[:, si, p_i * 128 : (p_i + 1) * 128] = np.einsum(
                    "nhod,d->nho", dH_src[ids, si, ph], mu_all[si, ph]
                ).reshape(len(ids), 128)
        return out.reshape(-1, 512)

    def _proj_dH_P_self(dH_src: np.ndarray, ids: np.ndarray, q_src: np.ndarray, proj_idx: int) -> np.ndarray:
        out = np.zeros((len(ids), 4, 512), dtype=np.float64)
        for si in range(4):
            for p_i, ph in enumerate(mp):
                out[:, si, p_i * 128 : (p_i + 1) * 128] = proj_dH_with_P(
                    dH_src[ids, si, ph], q_src[:, si, p_i], P_all[si, ph, proj_idx]
                )
        return out.reshape(-1, 512)

    def _proj_dH_P_shared(dH_src: np.ndarray, ids: np.ndarray, q_src: np.ndarray, ji: int) -> np.ndarray:
        out = np.zeros((len(ids), 4, 512), dtype=np.float64)
        for si in range(4):
            for p_i, ph in enumerate(mp):
                out[:, si, p_i * 128 : (p_i + 1) * 128] = proj_dH_with_P(
                    dH_src[ids, si, ph], q_src[:, si, p_i], P_sh[p_i, ji]
                )
        return out.reshape(-1, 512)

    def _concat_dH(dH_src: np.ndarray, ids: np.ndarray, rank_k: int, shared: bool) -> Tuple[np.ndarray, np.ndarray]:
        w_ph = 128 * rank_k
        out = np.zeros((len(ids), 4, 4 * w_ph), dtype=np.float64)
        for si in range(4):
            for p_i, ph in enumerate(mp):
                Qk = U_sh[p_i, :, :rank_k] if shared else U_all[si, ph, :, :rank_k]
                out[:, si, p_i * w_ph : (p_i + 1) * w_ph] = concat_dH_with_Qk(dH_src[ids, si, ph], Qk)
        return out.reshape(-1, 4 * w_ph), np.repeat((av_f if ids is fit_ids else av_h).reshape(-1, 4), w_ph, axis=1)

    arms: Dict[str, Dict[str, Any]] = {}

    def _add(name: str, bf: List[np.ndarray], bh: List[np.ndarray], mf: List[Optional[np.ndarray]], mh: List[Optional[np.ndarray]], bins: List[Sequence[int]]) -> None:
        arms[name] = {"bf": bf, "bh": bh, "mf": mf, "mh": mh, "bins": bins}

    def _add_main(name: str, df: np.ndarray, dh: np.ndarray) -> None:
        _add(name, [comm_f, df], [comm_h, dh], [None, dyn_mf], [None, dyn_mh], [COMMON_BIN_COLS, ()])

    # Baselines & Exp 1
    z512_f = np.zeros((n_fit * 4, 512), dtype=np.float64)
    z512_h = np.zeros((n_held * 4, 512), dtype=np.float64)
    _add_main("M0", z512_f, z512_h)
    _add_main("P0", F_nat_all[fit_ids][:, :, mp].reshape(-1, 512), F_nat_all[held_ids][:, :, mp].reshape(-1, 512))
    _add_main("P0-pool", F_pool_all[fit_ids][:, :, mp].reshape(-1, 512), F_pool_all[held_ids][:, :, mp].reshape(-1, 512))
    _add_main("P1", _proj_dH_P_self(dH_full_all, fit_ids, qs_f, 4), _proj_dH_P_self(dH_full_all, held_ids, qs_h, 4))
    p2_f, p2_h = _proj_dH_mu(dH_full_all, fit_ids), _proj_dH_mu(dH_full_all, held_ids)
    _add_main("P2", p2_f, p2_h)
    _add_main("P4", _proj_dH_P_self(dH_rec_all, fit_ids, qs_f, 4), _proj_dH_P_self(dH_rec_all, held_ids, qs_h, 4))
    dH_7 = dH_rec_all + dH_mid_all
    _add_main("P5-noOld", _proj_dH_P_self(dH_7, fit_ids, qs_f, 4), _proj_dH_P_self(dH_7, held_ids, qs_h, 4))
    _add_main("N-noOld", F_N_no7_all[fit_ids][:, :, mp].reshape(-1, 512), F_N_no7_all[held_ids][:, :, mp].reshape(-1, 512))
    _add_main("GL4", _proj_dH_mu(dH_rec_all, fit_ids), _proj_dH_mu(dH_rec_all, held_ids))
    _add_main("GL7", _proj_dH_mu(dH_7, fit_ids), _proj_dH_mu(dH_7, held_ids))

    # Exp 1 2x2 info controls (A1, A3, A1-donor, A3-donor)
    q64_f, q64_h = qs_f.reshape(-1, 64), qs_h.reshape(-1, 64)
    qd64_f, qd64_h = q_don_f.reshape(-1, 64), q_don_h.reshape(-1, 64)
    _add("A1", [comm_f, z512_f, q64_f], [comm_h, z512_h, q64_h], [None, dyn_mf, q_mf], [None, dyn_mh, q_mh], [COMMON_BIN_COLS, (), ()])
    _add("A3", [comm_f, p2_f, q64_f], [comm_h, p2_h, q64_h], [None, dyn_mf, q_mf], [None, dyn_mh, q_mh], [COMMON_BIN_COLS, (), ()])
    _add("A1-donor", [comm_f, z512_f, qd64_f], [comm_h, z512_h, qd64_h], [None, dyn_mf, q_mf], [None, dyn_mh, q_mh], [COMMON_BIN_COLS, (), ()])
    _add("A3-donor", [comm_f, p2_f, qd64_f], [comm_h, p2_h, qd64_h], [None, dyn_mf, q_mf], [None, dyn_mh, q_mh], [COMMON_BIN_COLS, (), ()])

    # Exp 2 Equal-Width R-chain + R4-Recent + Rand4_0..2 + R4-shared
    for ji, rk in enumerate(RANKS):
        _add_main(f"R{rk}", _proj_dH_P_self(dH_full_all, fit_ids, qs_f, ji), _proj_dH_P_self(dH_full_all, held_ids, qs_h, ji))
    _add_main("R4-Recent", _proj_dH_P_self(dH_rec_all, fit_ids, qs_f, 2), _proj_dH_P_self(dH_rec_all, held_ids, qs_h, 2))
    for j in range(3):
        _add_main(f"Rand4_{j}", _proj_dH_P_self(dH_full_all, fit_ids, qs_f, 5 + j), _proj_dH_P_self(dH_full_all, held_ids, qs_h, 5 + j))
    _add_main("R4-shared", _proj_dH_P_shared(dH_full_all, fit_ids, qs_f, 2), _proj_dH_P_shared(dH_full_all, held_ids, qs_h, 2))

    # Exp 2 Width-Diagnostic Concat-k (per-S and cross-S shared)
    for rk in RANKS:
        cf, cmf = _concat_dH(dH_full_all, fit_ids, rk, shared=False)
        ch, cmh = _concat_dH(dH_full_all, held_ids, rk, shared=False)
        _add(f"Concat-{rk}", [comm_f, cf], [comm_h, ch], [None, cmf], [None, cmh], [COMMON_BIN_COLS, ()])
        csf, csmf = _concat_dH(dH_full_all, fit_ids, rk, shared=True)
        csh, csmh = _concat_dH(dH_full_all, held_ids, rk, shared=True)
        _add(f"Concat-{rk}-shared", [comm_f, csf], [comm_h, csh], [None, csmf], [None, csmh], [COMMON_BIN_COLS, ()])

    # R2_chg sensitivity (replace phase 1 with phase 4)
    rp = list(R2C_PHASE_INDICES)
    av_rc_f = avail_all[fit_ids][:, :, rp] & vb_all[None, :, rp]
    av_rc_h = avail_all[held_ids][:, :, rp] & vb_all[None, :, rp]
    comm_rc_f = np.concatenate([tr_mac, s_oh_f, av_rc_f.astype(np.float64)], axis=2).reshape(-1, 25)
    comm_rc_h = np.concatenate([ev_mac, s_oh_h, av_rc_h.astype(np.float64)], axis=2).reshape(-1, 25)
    dm_rc_f = np.repeat(av_rc_f.reshape(-1, 4), 128, axis=1)
    dm_rc_h = np.repeat(av_rc_h.reshape(-1, 4), 128, axis=1)
    q_rc_f = q_self_all[fit_ids][:, :, rp]
    q_rc_h = q_self_all[held_ids][:, :, rp]

    def _r2c_proj(dH_src: np.ndarray, ids: np.ndarray, q_src: Optional[np.ndarray], proj_idx: int) -> np.ndarray:
        out = np.zeros((len(ids), 4, 512), dtype=np.float64)
        for si in range(4):
            for p_i, ph in enumerate(rp):
                if q_src is None:
                    out[:, si, p_i * 128 : (p_i + 1) * 128] = np.einsum(
                        "nhod,d->nho", dH_src[ids, si, ph], mu_all[si, ph]
                    ).reshape(len(ids), 128)
                else:
                    out[:, si, p_i * 128 : (p_i + 1) * 128] = proj_dH_with_P(
                        dH_src[ids, si, ph], q_src[:, si, p_i], P_all[si, ph, proj_idx]
                    )
        return out.reshape(-1, 512)

    for nm, df, dh in (
        ("R2c_P0", F_nat_all[fit_ids][:, :, rp].reshape(-1, 512), F_nat_all[held_ids][:, :, rp].reshape(-1, 512)),
        ("R2c_P1", _r2c_proj(dH_full_all, fit_ids, q_rc_f, 4), _r2c_proj(dH_full_all, held_ids, q_rc_h, 4)),
        ("R2c_P2", _r2c_proj(dH_full_all, fit_ids, None, 4), _r2c_proj(dH_full_all, held_ids, None, 4)),
        ("R2c_P4", _r2c_proj(dH_rec_all, fit_ids, q_rc_f, 4), _r2c_proj(dH_rec_all, held_ids, q_rc_h, 4)),
        ("R2c_GL4", _r2c_proj(dH_rec_all, fit_ids, None, 4), _r2c_proj(dH_rec_all, held_ids, None, 4)),
        ("R2c_R4", _r2c_proj(dH_full_all, fit_ids, q_rc_f, 2), _r2c_proj(dH_full_all, held_ids, q_rc_h, 2)),
    ):
        _add(nm, [comm_rc_f, df], [comm_rc_h, dh], [None, dm_rc_f], [None, dm_rc_h], [COMMON_BIN_COLS, ()])

    # Exp 2 Native Pointwise T-chain & true I/E interaction (from frozen replay)
    if zrp is not None:
        T_diff = zrp["T_diff"].astype(np.float64)         # [578, 4, 5, 8, 128]
        T4rec_diff = zrp["T4rec_diff"].astype(np.float64) # [578, 4, 5, 128]
        H_ref_mu = zrp["H_ref_mu"].astype(np.float64)     # [578, 4, 512]
        for ji, rk in enumerate(RANKS):
            _add_main(
                f"T{rk}",
                T_diff[fit_ids][:, :, mp, ji].reshape(-1, 512),
                T_diff[held_ids][:, :, mp, ji].reshape(-1, 512),
            )
        _add_main("T4-Recent", T4rec_diff[fit_ids][:, :, mp].reshape(-1, 512), T4rec_diff[held_ids][:, :, mp].reshape(-1, 512))
        for j in range(3):
            _add_main(
                f"T-Rand4_{j}",
                T_diff[fit_ids][:, :, mp, 5 + j].reshape(-1, 512),
                T_diff[held_ids][:, :, mp, 5 + j].reshape(-1, 512),
            )
        _add("R2c_T4", [comm_rc_f, T_diff[fit_ids][:, :, rp, 2].reshape(-1, 512)], [comm_rc_h, T_diff[held_ids][:, :, rp, 2].reshape(-1, 512)], [None, dm_rc_f], [None, dm_rc_h], [COMMON_BIN_COLS, ()])
        _add("R2c_T16", [comm_rc_f, T_diff[fit_ids][:, :, rp, 4].reshape(-1, 512)], [comm_rc_h, T_diff[held_ids][:, :, rp, 4].reshape(-1, 512)], [None, dm_rc_f], [None, dm_rc_h], [COMMON_BIN_COLS, ()])

        # True IE exploratory interaction (standardize I, E per col on fit valid rows FIRST, then form I*E)
        I_f = H_ref_mu[fit_ids].reshape(-1, 512)
        I_h = H_ref_mu[held_ids].reshape(-1, 512)
        E_f, E_h = p2_f, p2_h
        vf_flat = rv_fit.reshape(-1)
        # Standardize I & E (unscaled by sqrt(512) for elementwise product so variance is O(1))
        def _zcol(xf: np.ndarray, xh: np.ndarray, mf: np.ndarray, mh: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            zf = np.zeros_like(xf)
            zh = np.zeros_like(xh)
            for c in range(xf.shape[1]):
                rm = vf_flat & mf[:, c]
                if not rm.any():
                    continue
                vals = xf[rm, c]
                mu_c, sd_c = float(vals.mean()), float(vals.std(ddof=0))
                if sd_c >= 1e-8 and np.isfinite(sd_c):
                    zf[:, c] = np.where(mf[:, c], (xf[:, c] - mu_c) / sd_c, 0.0)
                    zh[:, c] = np.where(mh[:, c], (xh[:, c] - mu_c) / sd_c, 0.0)
            return zf, zh

        I_fs, I_hs = _zcol(I_f, I_h, dyn_mf, dyn_mh)
        E_fs, E_hs = _zcol(E_f, E_h, dyn_mf, dyn_mh)
        prod_f = I_fs * E_fs
        prod_h = I_hs * E_hs
        # Cross-group E_perm strictly from fit (excluding self & same group; held pulls from fit)
        E_fs_3 = E_fs.reshape(n_fit, 4, 512)
        Ep_f = np.zeros_like(E_fs_3)
        Ep_h = np.zeros((n_held, 4, 512), dtype=np.float64)
        for si in range(4):
            rng_p = np.random.default_rng([202603, k, sd, si])
            for i in range(n_fit):
                elig = np.flatnonzero((g_fit != g_fit[i]) & (np.arange(n_fit) != i))
                j = int(rng_p.choice(elig))
                Ep_f[i, si] = E_fs_3[j, si]
            for i in range(n_held):
                elig = np.flatnonzero(g_fit != g_held[i])
                j = int(rng_p.choice(elig))
                Ep_h[i, si] = E_fs_3[j, si]
        prod_pf = I_fs * Ep_f.reshape(-1, 512)
        prod_ph = I_hs * Ep_h.reshape(-1, 512)

        _add_main("IE-I", I_f, I_h)
        _add_main("IE-E", E_f, E_h)
        _add("IE-IE", [comm_f, I_f, E_f], [comm_h, I_h, E_h], [None, dyn_mf, dyn_mf], [None, dyn_mh, dyn_mh], [COMMON_BIN_COLS, (), ()])
        _add("IE-IE_prod", [comm_f, I_f, E_f, prod_f], [comm_h, I_h, E_h, prod_h], [None, dyn_mf, dyn_mf, dyn_mf], [None, dyn_mh, dyn_mh, dyn_mh], [COMMON_BIN_COLS, (), (), ()])
        _add("IE-IE_perm", [comm_f, I_f, E_f, prod_pf], [comm_h, I_h, E_h, prod_ph], [None, dyn_mf, dyn_mf, dyn_mf], [None, dyn_mh, dyn_mh, dyn_mh], [COMMON_BIN_COLS, (), (), ()])

    return {"arms": arms, "av_f": av_f, "av_h": av_h, "av_f_raw": av_f_raw, "av_h_raw": av_h_raw}


def cmd_audit(args: argparse.Namespace) -> None:
    import torch

    t0 = time.time()
    v5_out = Path(args.v5_out)
    cr_cache = _resolve_cr_cache(Path(args.cr_out))
    archive_dir = Path(args.archive)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(report_dir / "preregistration.json")

    prep_p = v5_out / "prepared.json"
    pref_p = v5_out / "preflight.json"
    prep = json.loads(prep_p.read_text(encoding="utf-8"))
    pref = json.loads(pref_p.read_text(encoding="utf-8"))
    assert prep["order"] == EXPECTED_ORDER_SHA and prep["train_only"] is True
    assert sha256_file(prep_p) == pref["prepared"]
    lock = sha256_file(pref_p)
    assert lock == EXPECTED_LOCK
    assert sha256_file(v5_out / "assignment.csv") == prep["files"]["assignment.csv"]
    assert sha256_file(archive_dir / "assignment.csv") == prep["files"]["assignment.csv"]

    rec_list = json.loads((archive_dir / "summaries" / "receipts.json").read_text(encoding="utf-8"))
    rec_map = {(r["fold"], r["seed"], r["arm"]): r for r in rec_list}

    rows: List[Dict[str, Any]] = []
    for fn, exp_sha in prep["files"].items():
        fp = v5_out / fn
        ok = fp.is_file() and sha256_file(fp) == exp_sha
        rows.append({"kind": "v5b_data", "unit": fn, "file": fn, "expected_sha": exp_sha, "status": "ok" if ok else "missing_or_mismatch", "reusable": ok})
        assert ok, f"V5b data check failed: {fn}"

    # Verify all 75 V5b e60.pt (G7, Local, A0) + 25 A0 resume.pt
    v5b_e60_ok = 0
    a0_res_ok = 0
    for k in range(5):
        for sd in SEEDS:
            for arm in ("A0", "G7", "Local"):
                rec = rec_map[(k, sd, arm)]
                d = v5_out / f"f{k}_s{sd}_{arm}"
                dp = d / "done.json"
                ep = d / "e60.pt"
                d_ok = dp.is_file() and json.loads(dp.read_text(encoding="utf-8"))["lock"] == lock
                e_ok = ep.is_file() and sha256_file(ep) == rec["files"]["e60.pt"]
                if d_ok and e_ok:
                    v5b_e60_ok += 1
                rows.append({"kind": f"v5b_{arm}", "unit": f"f{k}_s{sd}_{arm}", "file": "e60.pt", "expected_sha": rec["files"]["e60.pt"], "status": "ok" if (d_ok and e_ok) else "fail", "reusable": d_ok and e_ok})
                if arm == "A0":
                    rp = d / "resume.pt"
                    r_ok = rp.is_file() and sha256_file(rp) == rec["files"]["resume.pt"]
                    if r_ok:
                        a0_res_ok += 1
                    rows.append({"kind": "v5b_A0_ckpt", "unit": f"f{k}_s{sd}_A0", "file": "resume.pt", "expected_sha": rec["files"]["resume.pt"], "status": "ok" if r_ok else "fail", "reusable": r_ok})

    # Verify 25 Stage-1 extract NPZs + 25 fit NPZs
    need_shapes = {
        "avail_re": (578, 4, 5),
        "q_self": (578, 4, 5, 16),
        "dH_full": (578, 4, 5, 8, 16, 16),
        "dH_rec": (578, 4, 5, 8, 16, 16),
        "dH_mid": (578, 4, 5, 8, 16, 16),
        "dH_old7": (578, 4, 5, 8, 16, 16),
        "F_nat": (578, 4, 5, 128),
        "F_pool": (578, 4, 5, 128),
        "F_N_no7": (578, 4, 5, 128),
    }
    ex_ok = 0
    fit_ok = 0
    for k in range(5):
        for sd in SEEDS:
            ep = cr_cache / f"extract_f{k}_s{sd}.npz"
            em = cr_cache / f"extract_f{k}_s{sd}.json"
            mj = json.loads(em.read_text(encoding="utf-8"))
            sha_ok = sha256_file(ep) == mj["npz_sha256"] and mj["fold"] == k and mj["seed"] == sd and mj["e60_check"]["e60_delta_max_abs"] <= 1e-5
            sh_ok = True
            with np.load(ep, allow_pickle=False) as ar:
                for key, shp in need_shapes.items():
                    if ar[key].shape != shp or not np.all(np.isfinite(ar[key])):
                        sh_ok = False
            ok = sha_ok and sh_ok
            if ok:
                ex_ok += 1
            rows.append({"kind": "cr_probe_extract", "unit": f"f{k}_s{sd}", "file": ep.name, "expected_sha": mj["npz_sha256"], "status": "ok" if ok else "fail", "reusable": ok})

            fp = cr_cache / f"fit_f{k}_s{sd}.npz"
            fm = cr_cache / f"fit_f{k}_s{sd}.json"
            fok = fp.is_file() and fm.is_file()
            fsha = ""
            if fok:
                fj = json.loads(fm.read_text(encoding="utf-8"))
                fsha = fj["npz_sha256"]
                fok = sha256_file(fp) == fsha and fj["max_rel_res"] <= 1e-6
            if fok:
                fit_ok += 1
            rows.append({"kind": "cr_probe_fit", "unit": f"f{k}_s{sd}", "file": fp.name, "expected_sha": fsha, "status": "ok" if fok else "fail", "reusable": fok})

    # Verify group/fold counts & zero overlap in train.pt
    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)
    groups = np.asarray(data["groups"], dtype=np.int64)
    folds = np.asarray(data["fold"], dtype=np.int64)
    assert len(groups) == 578 and len(np.unique(groups)) == 271
    assert np.bincount(folds).tolist() == EXPECTED_FOLDS
    for k in range(5):
        assert not (set(groups[folds == k].tolist()) & set(groups[folds != k].tolist()))

    write_csv(report_dir / "cache_audit.csv", rows)
    checks_p = report_dir / "checks.json"
    checks = {
        "audit_status": "PASS" if (v5b_e60_ok == 75 and a0_res_ok == 25 and ex_ok == 25 and fit_ok == 25) else "FAIL",
        "preregistration_sha256": prereg_sha,
        "code_sha256": _code_hash(),
        "git_head": "220fa391561292e877bf0d82977230db679f040e",
        "v5b_base": "3abf27c498d915f23182c2d151b2a33c0530772c",
        "train_order_sha256": EXPECTED_ORDER_SHA,
        "v5b_preflight_lock": lock,
        "v5b_e60_verified": v5b_e60_ok,
        "a0_resume_verified": a0_res_ok,
        "cr_probe_extract_verified": ex_ok,
        "cr_probe_fit_verified": fit_ok,
        "agents_md_present": False,
        "val_accessed": False,
        "test_accessed": False,
        "backbone_retrained": False,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "audit_elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_json(checks_p, checks)
    print(f"[AUDIT] {checks['audit_status']} | v5b_e60={v5b_e60_ok}/75 | a0_res={a0_res_ok}/25 | extract={ex_ok}/25 | fit={fit_ok}/25 | {checks['audit_elapsed_sec']}s", flush=True)
    if checks["audit_status"] != "PASS":
        raise SystemExit(2)


def cmd_features(args: argparse.Namespace) -> None:
    import torch

    t0 = time.time()
    v5_out = Path(args.v5_out)
    v5_data = Path(args.v5_data)
    cr_cache = _resolve_cr_cache(Path(args.cr_out))
    out_cache = Path(args.cr_final_out) / "cache"
    out_cache.mkdir(parents=True, exist_ok=True)
    code_sha = _code_hash()

    _set_strict_fp32_no_tf32()
    device = _select_device(args.device)
    lite, build_v5b_model = _setup_v5_imports(v5_data, v5_out)

    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)
    y_all = data["labels"]["soh_target"].numpy().astype(np.float64)
    v_all = data["labels"]["soh_label_valid"].numpy().astype(bool)
    eol_all = data["labels"]["eol_cycle_number"].numpy().astype(np.int64)
    M_B3 = lite.build_b3_interp_matrix_fp64()
    gram_all = precompute_change_target_gram(y_all, v_all, eol_all, M_B3, PREFIXES)

    st_np = data["wave"]["step_id"].numpy()
    z_np = data["wave"]["x9"][:, :, :, 2].numpy().astype(np.float64)
    cv_np = data["wave"]["cyc_valid"].numpy().astype(bool)
    weights_all, pvalid_all, _ = compute_phase_weights_np(st_np.reshape(-1, 192), z_np.reshape(-1, 192))
    weights_all = weights_all.reshape(578, 100, N_PHASES, 192)
    pvalid_all = pvalid_all.reshape(578, 100, N_PHASES)
    R_idx, E_idx, avail_re = compute_re_cycle_indices_np(cv_np, pvalid_all, PREFIXES)

    need_cyc = np.zeros((578, 100), dtype=bool)
    for i in range(578):
        for si in range(4):
            for p in range(N_PHASES):
                if avail_re[i, si, p]:
                    need_cyc[i, R_idx[i, si, p]] = True
                    need_cyc[i, E_idx[i, si, p]] = True
    cell_ids_n, cyc_ids_n = np.nonzero(need_cyc)
    n_needed = int(cell_ids_n.size)
    cyc_pos_map = np.full((578, 100), -1, dtype=np.int32)
    cyc_pos_map[cell_ids_n, cyc_ids_n] = np.arange(n_needed, dtype=np.int32)

    sel_folds = _parse_int_list(args.folds)
    sel_seeds = _parse_int_list(args.seeds)
    batch_cyc = int(args.cycle_batch)
    done_n = 0
    reused_n = 0
    max_vram_mb = 0.0

    for k in sel_folds:
        f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
        fit_ids = np.asarray(f_pt["fit"], dtype=np.int64)
        rv_fit = gram_all["row_valid"][fit_ids]
        stats_dev = {nm: v.to(device) for nm, v in f_pt["stats"].items()}
        pt_all, st_all = _build_std_pt_all_cycles(data["wave"], stats_dev, device)
        w_t_all = torch.from_numpy(weights_all)

        for sd in sel_seeds:
            b_npz = out_cache / f"basis_f{k}_s{sd}.npz"
            b_json = out_cache / f"basis_f{k}_s{sd}.json"
            r_npz = out_cache / f"replay_f{k}_s{sd}.npz"
            r_json = out_cache / f"replay_f{k}_s{sd}.json"
            ex_npz = cr_cache / f"extract_f{k}_s{sd}.npz"
            ex_meta = json.loads((cr_cache / f"extract_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            fkey = f"{ex_meta['npz_sha256']}_{code_sha}"

            if b_npz.is_file() and b_json.is_file() and r_npz.is_file() and r_json.is_file():
                if json.loads(r_json.read_text(encoding="utf-8")).get("key") == fkey:
                    reused_n += 1
                    done_n += 1
                    continue

            tu = time.time()
            with np.load(ex_npz, allow_pickle=False) as zex:
                av_ex = zex["avail_re"].astype(bool)
                assert np.array_equal(av_ex, avail_re), "avail_re mismatch vs extract"
                q_self_all = zex["q_self"].astype(np.float64)
                f_nat_all = zex["F_nat"].astype(np.float64)
                dh_full_ex = zex["dH_full"].astype(np.float64)

            bases = build_fold_seed_bases(q_self_all, av_ex, fit_ids, rv_fit, k, sd, ranks=RANKS)
            _atomic_savez(
                b_npz,
                P_all=bases["P_all"],
                U_all=bases["U_all"],
                mu_all=bases["mu_all"],
                valid_basis=bases["valid_basis"],
                U_shared=bases["U_shared"],
                P_shared=bases["P_shared"],
                shared_valid=bases["shared_valid"],
            )
            _atomic_json(b_json, {
                "fold": k, "seed": sd, "key": fkey,
                "basis_rows": bases["basis_rows"],
                "merged_ranks": bases["merged_ranks"],
                "npz_sha256": sha256_file(b_npz),
            })

            # Frozen A0 Layer-0 GPU replay
            model = build_v5b_model("A0", sd, device)
            ckpt = torch.load(v5_out / f"f{k}_s{sd}_A0" / "resume.pt", map_location="cpu", weights_only=False)
            assert int(ckpt["epoch"]) == 60
            model.load_state_dict(ckpt["model"], strict=True)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            p_hash_before = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()

            P_dev = torch.from_numpy(bases["P_all"]).to(device=device, dtype=torch.float64)
            T_cyc_buf = np.zeros((n_needed, 4, 5, 8, 128), dtype=np.float32)
            T4rec_buf = np.zeros((n_needed, 4, 5, 128), dtype=np.float32)
            H_bar_buf = np.zeros((n_needed, 5, 8, 16, 16), dtype=np.float32)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            with torch.inference_mode():
                for st_i in range(0, n_needed, batch_cyc):
                    ed_i = min(n_needed, st_i + batch_cyc)
                    ci_t = torch.from_numpy(cell_ids_n[st_i:ed_i]).long().to(device)
                    cy_t = torch.from_numpy(cyc_ids_n[st_i:ed_i]).long().to(device)
                    pt_b = pt_all[ci_t, cy_t]
                    st_b = st_all[ci_t, cy_t]
                    L_t = max(1, int((st_b < 3).sum(dim=1).max().item()))
                    w_b = w_t_all[cell_ids_n[st_i:ed_i], cyc_ids_n[st_i:ed_i], :, :L_t].to(device)
                    pre = extract_layer0_pre_scan_tensors(model, pt_b[:, :L_t], st_b[:, :L_t])
                    out = replay_layer0_hc_batch_torch(
                        pre["x_h"], pre["B_g"][:, :, 0, :], pre["C_g"][:, :, 0, :],
                        pre["d_fp64"], pre["A_fp64"], w_b, P_dev,
                    )
                    T_cyc_buf[st_i:ed_i] = out["T_cyc"].cpu().numpy().astype(np.float32)
                    T4rec_buf[st_i:ed_i] = out["T4rec_cyc"].cpu().numpy().astype(np.float32)
                    H_bar_buf[st_i:ed_i] = out["H_bar"].cpu().numpy().astype(np.float32)

            p_hash_after = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
            assert p_hash_before == p_hash_after, "Frozen model parameters mutated!"
            if device.type == "cuda":
                max_vram_mb = max(max_vram_mb, float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)))

            red = reduce_replay_to_re(T_cyc_buf, T4rec_buf, H_bar_buf, cyc_pos_map, R_idx, E_idx, av_ex, bases["mu_all"])
            # Hard parity checks vs Stage-1 extract
            t16_diff = float(np.max(np.abs(red["T_diff"][:, :, :, 4] - f_nat_all)))
            dh_diff = float(np.max(np.abs(red["dH_chk"] - dh_full_ex)))
            assert t16_diff < 1e-5, f"T16 vs F_nat mismatch: {t16_diff} (dh_diff={dh_diff})"
            assert dh_diff < 1e-5, f"H_bar diff vs dH_full mismatch: {dh_diff}"

            _atomic_savez(
                r_npz,
                T_diff=red["T_diff"],
                T4rec_diff=red["T4rec_diff"],
                H_ref_mu=red["H_ref_mu"],
            )
            rmeta = {
                "fold": k, "seed": sd, "key": fkey,
                "t16_vs_fnat_max_abs": t16_diff,
                "dh_vs_extract_max_abs": dh_diff,
                "params_immutable": True,
                "elapsed_sec": round(time.time() - tu, 2),
                "size_mb": round(r_npz.stat().st_size / (1024 ** 2), 2),
                "npz_sha256": sha256_file(r_npz),
            }
            _atomic_json(r_json, rmeta)
            done_n += 1
            print(f"[FEATURES] ({done_n:2d}/25) f{k}_s{sd} done in {rmeta['elapsed_sec']}s | T16-Fnat={t16_diff:.2e} | dH-diff={dh_diff:.2e} | {rmeta['size_mb']} MB", flush=True)
            del model, ckpt
            torch.cuda.empty_cache()

        del pt_all, st_all
        torch.cuda.empty_cache()

    print(f"[FEATURES] Complete: done={done_n}, reused={reused_n}, peak_vram_mb={max_vram_mb:.1f}, elapsed={time.time()-t0:.2f}s", flush=True)


def cmd_fit(args: argparse.Namespace) -> None:
    import torch

    t0 = time.time()
    v5_out = Path(args.v5_out)
    v5_data = Path(args.v5_data)
    cr_cache = _resolve_cr_cache(Path(args.cr_out))
    out_cache = Path(args.cr_final_out) / "cache"
    out_cache.mkdir(parents=True, exist_ok=True)
    code_sha = _code_hash()
    lite, _ = _setup_v5_imports(v5_data, v5_out)

    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)
    y_all = data["labels"]["soh_target"].numpy().astype(np.float64)
    v_all = data["labels"]["soh_label_valid"].numpy().astype(bool)
    eol_all = data["labels"]["eol_cycle_number"].numpy().astype(np.int64)
    groups_all = np.asarray(data["groups"], dtype=np.int64)
    M_B3 = lite.build_b3_interp_matrix_fp64()
    gram_all = precompute_change_target_gram(y_all, v_all, eol_all, M_B3, PREFIXES)
    with (v5_out / "assignment.csv").open(encoding="utf-8", newline="") as f:
        hmap = {int(r["index"]): r["name_sha256"] for r in csv.DictReader(f)}
    hashes_all = [hmap[i] for i in range(578)]

    def _fit_one(spec: Dict[str, Any], vf_flat: np.ndarray, G_f: np.ndarray, rhs_f: np.ndarray, rw_f: np.ndarray, held_ids: np.ndarray, lam: float, arm_nm: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        zf, zh, sc = fit_apply_block_scaler(spec["bf"], spec["bh"], spec["mf"], spec["mh"], spec["bins"], vf_flat)
        W, b, info = solve_ridge_knots_pcg(zf[vf_flat], G_f, rhs_f, rw_f, lam=lam, tol=1e-9, max_iter=3000)
        assert info["converged"], f"PCG failed on {arm_nm} lam={lam}: rel_res={info['rel_res']}"
        knots_h = (zh @ W + b[None, :]).reshape(len(held_ids), 4, 36)
        preds_h = knots_h @ M_B3
        mse_h = np.full((len(held_ids), 4), np.nan, dtype=np.float64)
        for ri, ci in enumerate(held_ids):
            for si, S in enumerate(PREFIXES):
                st = compute_traj_band_stats_np(y_all[ci], v_all[ci], int(eol_all[ci]), S, preds_h[ri, si])
                if st is not None:
                    mse_h[ri, si] = st["mse"]
        # Record active cols & meta
        act_cols = int(np.sum(np.max(np.abs(zf[vf_flat]), axis=0) > 1e-12))
        meta = {
            "rel_res": info["rel_res"], "iters": info["iters"],
            "d_total": int(zf.shape[1]), "d_active": act_cols,
            "scaler_meta": sc["meta"],
        }
        return knots_h, mse_h, meta

    sel_folds = _parse_int_list(args.folds)
    sel_seeds = _parse_int_list(args.seeds)
    done_n = 0
    reused_n = 0

    for k in sel_folds:
        f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
        fit_ids = np.asarray(f_pt["fit"], dtype=np.int64)
        held_ids = np.asarray(f_pt["held"], dtype=np.int64)
        tr_mac = f_pt["tr"].numpy().astype(np.float64)[:, :, :17]
        ev_mac = f_pt["ev"].numpy().astype(np.float64)[:, :, :17]
        rv_fit = gram_all["row_valid"][fit_ids]
        rw_mat = compute_row_weights(rv_fit)
        vf_flat = rv_fit.reshape(-1)
        G_f = gram_all["G"][fit_ids].reshape(-1, 36, 36)[vf_flat]
        rhs_f = gram_all["rhs"][fit_ids].reshape(-1, 36)[vf_flat]
        rw_f = rw_mat.reshape(-1)[vf_flat]
        g_fit, g_held = groups_all[fit_ids], groups_all[held_ids]
        h_fit = [hashes_all[i] for i in fit_ids]

        for sd in sel_seeds:
            out_npz = out_cache / f"fit_f{k}_s{sd}.npz"
            out_meta = out_cache / f"fit_f{k}_s{sd}.json"
            ex_meta = json.loads((cr_cache / f"extract_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            rp_meta = json.loads((out_cache / f"replay_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            fkey = f"{ex_meta['npz_sha256']}_{rp_meta['npz_sha256']}_{code_sha}"
            if out_npz.is_file() and out_meta.is_file():
                if json.loads(out_meta.read_text(encoding="utf-8")).get("key") == fkey:
                    reused_n += 1
                    done_n += 1
                    continue

            tu = time.time()
            with (
                np.load(cr_cache / f"extract_f{k}_s{sd}.npz", allow_pickle=False) as zex,
                np.load(out_cache / f"basis_f{k}_s{sd}.npz", allow_pickle=False) as zba,
                np.load(out_cache / f"replay_f{k}_s{sd}.npz", allow_pickle=False) as zrp,
            ):
                built = _build_arm_blocks(k, sd, fit_ids, held_ids, tr_mac, ev_mac, g_fit, g_held, h_fit, rv_fit, zex, zba, zrp)

            arms = built["arms"]
            arm_names = sorted(arms.keys())
            knots_main: Dict[str, np.ndarray] = {}
            mse_main: Dict[str, np.ndarray] = {}
            arm_meta: Dict[str, Any] = {}
            for anm in arm_names:
                kh, mh, am = _fit_one(arms[anm], vf_flat, G_f, rhs_f, rw_f, held_ids, PRIMARY_LAM, anm)
                knots_main[anm] = kh
                mse_main[anm] = mh
                arm_meta[anm] = am

            # Hard identity assertions
            r16_p1 = float(np.nanmax(np.abs(knots_main["R16"] - knots_main["P1"])))
            t16_p0 = float(np.nanmax(np.abs(knots_main["T16"] - knots_main["P0"])))
            assert r16_p1 < 1e-8, f"R16 != P1 knots diff={r16_p1}"
            assert t16_p0 < 1e-5, f"T16 != P0 knots diff={t16_p0}"

            # Stage-1 exact refit parity check
            stage1_max_diff = 0.0
            with np.load(cr_cache / f"fit_f{k}_s{sd}.npz", allow_pickle=False) as zf1:
                s1_names = [str(x) for x in zf1["arm_names"]]
                for nm in ("M0", "P0", "P0-pool", "P1", "P2", "P4", "P5-noOld", "N-noOld"):
                    if nm in s1_names:
                        s1_m = zf1["mse_stack"][s1_names.index(nm)]
                        d = float(np.nanmax(np.abs(mse_main[nm] - s1_m)))
                        stage1_max_diff = max(stage1_max_diff, d)
            assert stage1_max_diff < 1e-3, f"Stage-1 refit parity diff too high: {stage1_max_diff}"

            # Lambda sensitivities (0.001, 0.1)
            sens_keys: List[str] = []
            sens_knots: List[np.ndarray] = []
            sens_meta: Dict[str, Any] = {}
            for lam_v in SENS_LAMS:
                ltag = "lam0001" if lam_v < 0.01 else "lam01"
                for anm in SENS_ARMS:
                    snm = f"{ltag}__{anm}"
                    kh, _, am = _fit_one(arms[anm], vf_flat, G_f, rhs_f, rw_f, held_ids, lam_v, snm)
                    sens_keys.append(snm)
                    sens_knots.append(kh)
                    sens_meta[snm] = {"rel_res": am["rel_res"], "iters": am["iters"], "d_active": am["d_active"]}

            _atomic_savez(
                out_npz,
                held_ids=held_ids,
                arm_names=np.array(arm_names),
                knots_main=np.stack([knots_main[a] for a in arm_names], axis=0),
                sens_names=np.array(sens_keys),
                knots_sens=np.stack(sens_knots, axis=0),
            )
            fm = {
                "fold": k, "seed": sd, "key": fkey,
                "n_main_arms": len(arm_names),
                "n_sens_arms": len(sens_keys),
                "max_rel_res": max([v["rel_res"] for v in arm_meta.values()] + [v["rel_res"] for v in sens_meta.values()]),
                "r16_vs_p1_knots_max": r16_p1,
                "t16_vs_p0_knots_max": t16_p0,
                "stage1_mse_max_diff": stage1_max_diff,
                "arm_meta": arm_meta,
                "sens_meta": sens_meta,
                "elapsed_sec": round(time.time() - tu, 2),
                "npz_sha256": sha256_file(out_npz),
            }
            _atomic_json(out_meta, fm)
            done_n += 1
            print(f"[FIT] ({done_n:2d}/25) f{k}_s{sd} done in {fm['elapsed_sec']}s | max_res={fm['max_rel_res']:.2e} | R16-P1={r16_p1:.2e} | T16-P0={t16_p0:.2e} | s1_diff={stage1_max_diff:.2e}", flush=True)

    print(f"[FIT] Complete: done={done_n}, reused={reused_n}, elapsed={time.time()-t0:.2f}s", flush=True)


def cmd_edf(args: argparse.Namespace) -> None:
    import torch

    t0 = time.time()
    v5_out = Path(args.v5_out)
    v5_data = Path(args.v5_data)
    cr_cache = _resolve_cr_cache(Path(args.cr_out))
    out_cache = Path(args.cr_final_out) / "cache"
    code_sha = _code_hash()
    lite, _ = _setup_v5_imports(v5_data, v5_out)

    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)
    y_all = data["labels"]["soh_target"].numpy().astype(np.float64)
    v_all = data["labels"]["soh_label_valid"].numpy().astype(bool)
    eol_all = data["labels"]["eol_cycle_number"].numpy().astype(np.int64)
    groups_all = np.asarray(data["groups"], dtype=np.int64)
    M_B3 = lite.build_b3_interp_matrix_fp64()
    gram_all = precompute_change_target_gram(y_all, v_all, eol_all, M_B3, PREFIXES)
    with (v5_out / "assignment.csv").open(encoding="utf-8", newline="") as f:
        hmap = {int(r["index"]): r["name_sha256"] for r in csv.DictReader(f)}
    hashes_all = [hmap[i] for i in range(578)]

    sel_folds = _parse_int_list(args.folds)
    sel_seeds = _parse_int_list(args.seeds)
    done_n = 0
    reused_n = 0

    for k in sel_folds:
        f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
        fit_ids = np.asarray(f_pt["fit"], dtype=np.int64)
        held_ids = np.asarray(f_pt["held"], dtype=np.int64)
        tr_mac = f_pt["tr"].numpy().astype(np.float64)[:, :, :17]
        ev_mac = f_pt["ev"].numpy().astype(np.float64)[:, :, :17]
        rv_fit = gram_all["row_valid"][fit_ids]
        rw_mat = compute_row_weights(rv_fit)
        vf_flat = rv_fit.reshape(-1)
        G_f = gram_all["G"][fit_ids].reshape(-1, 36, 36)[vf_flat]
        rhs_f = gram_all["rhs"][fit_ids].reshape(-1, 36)[vf_flat]
        rw_f = rw_mat.reshape(-1)[vf_flat]
        g_fit, g_held = groups_all[fit_ids], groups_all[held_ids]
        h_fit = [hashes_all[i] for i in fit_ids]

        # Precompute symmetric R_sym = sqrt(w_m) G_m^(1/2) ONCE per fold for dual SLQ
        R_sym = np.zeros_like(G_f)
        for m in range(G_f.shape[0]):
            ev_m, U_m = np.linalg.eigh(0.5 * (G_f[m] + G_f[m].T))
            s_m = np.sqrt(np.maximum(ev_m, 0.0) * rw_f[m])
            R_sym[m] = (U_m * s_m[None, :]) @ U_m.T

        for sd in sel_seeds:
            out_npz = out_cache / f"edf_f{k}_s{sd}.npz"
            out_json = out_cache / f"edf_f{k}_s{sd}.json"
            fit_meta = json.loads((out_cache / f"fit_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            ekey = f"{fit_meta['npz_sha256']}_{code_sha}"
            if out_npz.is_file() and out_json.is_file():
                if json.loads(out_json.read_text(encoding="utf-8")).get("key") == ekey:
                    reused_n += 1
                    done_n += 1
                    continue

            tu = time.time()
            with (
                np.load(cr_cache / f"extract_f{k}_s{sd}.npz", allow_pickle=False) as zex,
                np.load(out_cache / f"basis_f{k}_s{sd}.npz", allow_pickle=False) as zba,
                np.load(out_cache / f"replay_f{k}_s{sd}.npz", allow_pickle=False) as zrp,
            ):
                built = _build_arm_blocks(k, sd, fit_ids, held_ids, tr_mac, ev_mac, g_fit, g_held, h_fit, rv_fit, zex, zba, zrp)
            arms = built["arms"]

            # Compute EDF for all main arms (skip exact R16->P1 & T16->P0 duplication; copy!)
            edf_objs: Dict[str, Any] = {}
            edf_rows: List[Dict[str, Any]] = []
            scaled_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for anm in sorted(arms.keys()):
                if anm == "R16" and "P1" in edf_objs:
                    edf_objs["R16"] = edf_objs["P1"]
                    if "P1" in scaled_cache:
                        scaled_cache["R16"] = scaled_cache["P1"]
                    eo = edf_objs["P1"]
                elif anm == "T16" and "P0" in edf_objs:
                    edf_objs["T16"] = edf_objs["P0"]
                    if "P0" in scaled_cache:
                        scaled_cache["T16"] = scaled_cache["P0"]
                    eo = edf_objs["P0"]
                else:
                    spec = arms[anm]
                    zf, zh, _ = fit_apply_block_scaler(spec["bf"], spec["bh"], spec["mf"], spec["mh"], spec["bins"], vf_flat)
                    zf_v = zf[vf_flat]
                    act = np.max(np.abs(zf_v), axis=0) > 1e-12
                    Z_act = zf_v[:, act]
                    d_act = int(Z_act.shape[1])
                    lams_req = (0.001, 0.01, 0.1) if anm in SENS_ARMS else (0.01,)
                    if d_act <= 32:
                        eo = compute_edf_exact_small(Z_act, G_f, rw_f, lams_req)
                    else:
                        # Shared probe RNG by (fold, seed, d_act) so equal-width arms share identical Rademacher probes
                        p_seed = 202609 + k * 100000 + sd * 10 + (d_act % 97)
                        eo = compute_edf_slq(
                            Z_act, G_f, rw_f, lams_req, rng_seed=p_seed,
                            primary_lam=PRIMARY_LAM, target_rel_se=0.02, min_abs_se=1.0,
                            m_step_init=60, m_step_ext=100, trunc_tol=0.5, probe_schedule=(16, 32, 64),
                            R_sym_precomp=R_sym if d_act > Z_act.shape[0] else None,
                        )
                    edf_objs[anm] = eo
                    if anm in MATCH_ARMS_R or anm in MATCH_ARMS_T:
                        scaled_cache[anm] = (zf_v, zh)

                for lam_v, edf_v in eo["edf"].items():
                    edf_rows.append({
                        "fold": k, "seed": sd, "arm": anm, "lam": lam_v,
                        "method": eo["method"], "d_total": int(sum(b.shape[1] for b in arms[anm]["bf"])),
                        "d_act": eo["d_act"], "rank_abb": eo["rank_abb"],
                        "edf": edf_v, "mc_se": eo["mc_se"][lam_v], "trunc_err": eo["trunc_err"][lam_v],
                        "n_probes": eo["n_probes"], "m_step": eo["m_step"], "se_met": eo["se_met"],
                    })

            # Fit-only bisection EDF matching -> R16@0.01 (R-chain) and T16@0.01 (T-chain)
            target_R = edf_objs["R16"]["edf"][PRIMARY_LAM]
            target_T = edf_objs["T16"]["edf"][PRIMARY_LAM]
            match_rows: List[Dict[str, Any]] = []
            match_keys: List[str] = []
            match_knots: List[np.ndarray] = []

            for chain_nm, m_arms, tgt in (("R", MATCH_ARMS_R, target_R), ("T", MATCH_ARMS_T, target_T)):
                for anm in m_arms:
                    mr = match_lambda_to_edf(edf_objs[anm], tgt, log10_lo=-6.0, log10_hi=2.0, rel_tol=0.05)
                    row = {"fold": k, "seed": sd, "chain": chain_nm, "arm": anm, **mr}
                    if mr["status"] == "MATCHED":
                        zf_v, zh = scaled_cache[anm]
                        W, b, sinfo = solve_ridge_knots_pcg(zf_v, G_f, rhs_f, rw_f, lam=mr["matched_lambda"], tol=1e-9, max_iter=3000)
                        assert sinfo["converged"], f"EDF-match PCG failed {anm} lam={mr['matched_lambda']}"
                        kh = (zh @ W + b[None, :]).reshape(len(held_ids), 4, 36)
                        row["rel_res"] = sinfo["rel_res"]
                        match_keys.append(anm)
                        match_knots.append(kh)
                    else:
                        row["rel_res"] = float("nan")
                    match_rows.append(row)

            # Save matched knots (atomic) + strip big Ritz arrays before JSON
            _atomic_savez(
                out_npz,
                held_ids=held_ids,
                match_names=np.array(match_keys),
                knots_match=np.stack(match_knots, axis=0) if match_knots else np.zeros((0, len(held_ids), 4, 36)),
            )
            _atomic_json(out_json, {
                "fold": k, "seed": sd, "key": ekey,
                "target_edf_R16": target_R, "target_edf_T16": target_T,
                "edf_rows": edf_rows, "match_rows": match_rows,
                "elapsed_sec": round(time.time() - tu, 2),
                "npz_sha256": sha256_file(out_npz),
            })
            done_n += 1
            n_m = sum(1 for r in match_rows if r["status"] == "MATCHED")
            n_se = sum(1 for r in edf_rows if r["lam"] == PRIMARY_LAM and not r["se_met"])
            print(f"[EDF] ({done_n:2d}/25) f{k}_s{sd} done in {time.time()-tu:.1f}s | tgtR={target_R:.1f} tgtT={target_T:.1f} | matched={n_m}/{len(match_rows)} | se_unmet={n_se}", flush=True)

    print(f"[EDF] Complete: done={done_n}, reused={reused_n}, elapsed={time.time()-t0:.2f}s", flush=True)


def cmd_fuse(args: argparse.Namespace) -> None:
    import torch

    t0 = time.time()
    v5_out = Path(args.v5_out)
    v5_data = Path(args.v5_data)
    out_cache = Path(args.cr_final_out) / "cache"
    code_sha = _code_hash()
    lite, _ = _setup_v5_imports(v5_data, v5_out)

    data = torch.load(v5_out / "train.pt", map_location="cpu", weights_only=False)
    y_all = data["labels"]["soh_target"].numpy().astype(np.float64)
    v_all = data["labels"]["soh_label_valid"].numpy().astype(bool)
    eol_all = data["labels"]["eol_cycle_number"].numpy().astype(np.int64)
    M_B3 = lite.build_b3_interp_matrix_fp64()
    w_dict = build_weight_dict(5000)

    sel_folds = _parse_int_list(args.folds)
    sel_seeds = _parse_int_list(args.seeds)
    done_n = 0
    max_id_err = 0.0

    for k in sel_folds:
        f_pt = torch.load(v5_out / f"fold{k}.pt", map_location="cpu", weights_only=False)
        held_ids = np.asarray(f_pt["held"], dtype=np.int64)
        y_h, v_h, e_h = y_all[held_ids], v_all[held_ids], eol_all[held_ids]
        for sd in sel_seeds:
            tu = time.time()
            out_npz = out_cache / f"fuse_f{k}_s{sd}.npz"
            out_json = out_cache / f"fuse_f{k}_s{sd}.json"
            fit_meta = json.loads((out_cache / f"fit_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            edf_meta = json.loads((out_cache / f"edf_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            fukey = f"{fit_meta['npz_sha256']}_{edf_meta['npz_sha256']}_{code_sha}"
            if out_npz.is_file() and out_json.is_file():
                if json.loads(out_json.read_text(encoding="utf-8")).get("key") == fukey:
                    done_n += 1
                    continue

            g7_d = torch.load(v5_out / f"f{k}_s{sd}_G7" / "e60.pt", map_location="cpu", weights_only=False)["delta"].astype(np.float64)
            loc_d = torch.load(v5_out / f"f{k}_s{sd}_Local" / "e60.pt", map_location="cpu", weights_only=False)["delta"].astype(np.float64)
            a0_d = torch.load(v5_out / f"f{k}_s{sd}_A0" / "e60.pt", map_location="cpu", weights_only=False)["delta"].astype(np.float64)

            with np.load(out_cache / f"fit_f{k}_s{sd}.npz", allow_pickle=False) as zf:
                assert np.array_equal(zf["held_ids"], held_ids)
                m_names = [str(x) for x in zf["arm_names"]]
                k_main = zf["knots_main"]
                s_names = [str(x) for x in zf["sens_names"]]
                k_sens = zf["knots_sens"]
            m0_d = k_main[m_names.index("M0")] @ M_B3

            # All main probe branches + Local + A0
            branches: Dict[str, np.ndarray] = {"Local": loc_d, "A0": a0_d}
            for ai, anm in enumerate(m_names):
                if anm != "M0":
                    branches[anm] = k_main[ai] @ M_B3

            res = score_fusion_unit(y_h, v_h, e_h, g7_d, m0_d, branches, w_dict, PREFIXES, decompose_weights=("smooth", "w25", "w50", "w75"))
            assert res["max_point_identity_err_x1e6"] < 1e-4, f"Net identity err {res['max_point_identity_err_x1e6']}"
            max_id_err = max(max_id_err, res["max_point_identity_err_x1e6"])

            # Sensitivity lambda fusion (paired with SAME-lambda M0!)
            sens_res_bsq = {}
            for ltag in ("lam0001", "lam01"):
                m0_s = k_sens[s_names.index(f"{ltag}__M0")] @ M_B3
                br_s = {anm: k_sens[s_names.index(f"{ltag}__{anm}")] @ M_B3 for anm in SENS_ARMS if anm != "M0"}
                rs = score_fusion_unit(y_h, v_h, e_h, g7_d, m0_s, br_s, {"w100": w_dict["w100"], "smooth": w_dict["smooth"]}, PREFIXES, decompose_weights=())
                sens_res_bsq[ltag] = (list(rs["branch_names"]), rs["m0_fuse_bsq"], rs["br_fuse_bsq"])

            # EDF-matched fusion (paired with primary M0, explicitly labeled different lambda!)
            with np.load(out_cache / f"edf_f{k}_s{sd}.npz", allow_pickle=False) as ze:
                em_names = [str(x) for x in ze["match_names"]]
                k_em = ze["knots_match"]
            em_br = {nm: k_em[i] @ M_B3 for i, nm in enumerate(em_names)}
            em_res = score_fusion_unit(y_h, v_h, e_h, g7_d, m0_d, em_br, {"w100": w_dict["w100"], "smooth": w_dict["smooth"]}, PREFIXES, decompose_weights=())

            _atomic_savez(
                out_npz,
                held_ids=held_ids,
                valid_cp=res["valid_cp"],
                b_n=res["b_n"],
                weight_names=np.array(res["weight_names"]),
                branch_names=np.array(res["branch_names"]),
                dec_weight_names=np.array(res["dec_weight_names"]),
                g7_bsq=res["g7_bsq"],
                m0_fuse_bsq=res["m0_fuse_bsq"],
                br_fuse_bsq=res["br_fuse_bsq"],
                net_t1_bsq=res["net_t1_bsq"],
                net_t2_bsq=res["net_t2_bsq"],
                s0001_names=np.array(sens_res_bsq["lam0001"][0]),
                s0001_m0=sens_res_bsq["lam0001"][1],
                s0001_br=sens_res_bsq["lam0001"][2],
                s01_names=np.array(sens_res_bsq["lam01"][0]),
                s01_m0=sens_res_bsq["lam01"][1],
                s01_br=sens_res_bsq["lam01"][2],
                em_names=np.array(em_res["branch_names"]),
                em_br=em_res["br_fuse_bsq"],
            )
            _atomic_json(out_json, {
                "fold": k, "seed": sd, "key": fukey,
                "max_point_identity_err_x1e6": res["max_point_identity_err_x1e6"],
                "elapsed_sec": round(time.time() - tu, 2),
                "npz_sha256": sha256_file(out_npz),
            })
            done_n += 1
            print(f"[FUSE] ({done_n:2d}/25) f{k}_s{sd} done in {time.time()-tu:.1f}s | id_err={res['max_point_identity_err_x1e6']:.2e}", flush=True)

    print(f"[FUSE] Complete: done={done_n}, max_id_err={max_id_err:.2e}, elapsed={time.time()-t0:.2f}s", flush=True)


def cmd_analyze(args: argparse.Namespace) -> None:
    t0 = time.time()
    v5_out = Path(args.v5_out)
    out_cache = Path(args.cr_final_out) / "cache"
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    prereg = json.loads((report_dir / "preregistration.json").read_text(encoding="utf-8"))

    with (v5_out / "assignment.csv").open(encoding="utf-8", newline="") as f:
        assign = {int(r["index"]): (r["domain"], int(r["group"]), int(r["fold"])) for r in csv.DictReader(f)}
    domains = np.array([assign[i][0] for i in range(578)])
    groups = np.array([assign[i][1] for i in range(578)], dtype=np.int64)
    folds = np.array([assign[i][2] for i in range(578)], dtype=np.int64)

    # Assemble all 25 fusion units
    g7_bsq = np.zeros((578, 5, 4, 4), dtype=np.float64)
    b_n = np.zeros((578, 4, 4), dtype=np.int32)
    row_valid = np.zeros((578, 4), dtype=bool)
    m0_bsq = None
    br_bsq = None
    t1_bsq = None
    t2_bsq = None
    s0001_m0 = s0001_br = s01_m0 = s01_br = em_br = None
    w_names = b_names = d_names = s0001_names = s01_names = em_names = None
    seen = np.zeros((578, 5), dtype=np.int32)

    edf_rows_all: List[Dict[str, Any]] = []
    match_rows_all: List[Dict[str, Any]] = []
    basis_rows_all: List[Dict[str, Any]] = []
    merged_rows_all: List[Dict[str, Any]] = []
    em_avail = {}
    replay_t16_max = 0.0
    replay_dh_max = 0.0
    fit_res_max = 0.0
    fit_s1_max = 0.0
    fuse_id_max = 0.0

    for k in range(5):
        for zi, sd in enumerate(SEEDS):
            bj = json.loads((out_cache / f"basis_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            rj = json.loads((out_cache / f"replay_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            fj = json.loads((out_cache / f"fit_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            ej = json.loads((out_cache / f"edf_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            uj = json.loads((out_cache / f"fuse_f{k}_s{sd}.json").read_text(encoding="utf-8"))
            replay_t16_max = max(replay_t16_max, rj["t16_vs_fnat_max_abs"])
            replay_dh_max = max(replay_dh_max, rj["dh_vs_extract_max_abs"])
            fit_res_max = max(fit_res_max, fj["max_rel_res"])
            fit_s1_max = max(fit_s1_max, fj["stage1_mse_max_diff"])
            fuse_id_max = max(fuse_id_max, uj["max_point_identity_err_x1e6"])
            basis_rows_all.extend(bj["basis_rows"])
            for rk, sd_m in bj["merged_ranks"]["per_s"].items():
                for s_str, info in sd_m.items():
                    merged_rows_all.append({"fold": k, "seed": sd, "kind": "cross_phase_per_S", "k": rk, "S": s_str, "num_rank": info["num_rank"], "cols": info["cols"], "sv_top4": ",".join(f"{x:.3f}" for x in info["sv"][:4])})
            for rk, info in bj["merged_ranks"]["across_s"].items():
                merged_rows_all.append({"fold": k, "seed": sd, "kind": "cross_phase_and_S", "k": rk, "S": "ALL", "num_rank": info["num_rank"], "cols": info["cols"], "sv_top4": ",".join(f"{x:.3f}" for x in info["sv"][:4])})
            edf_rows_all.extend(ej["edf_rows"])
            match_rows_all.extend(ej["match_rows"])

            with np.load(out_cache / f"fuse_f{k}_s{sd}.npz", allow_pickle=False) as z:
                h_ids = z["held_ids"]
                assert np.array_equal(h_ids, np.flatnonzero(folds == k))
                seen[h_ids, zi] += 1
                if w_names is None:
                    w_names = [str(x) for x in z["weight_names"]]
                    b_names = [str(x) for x in z["branch_names"]]
                    d_names = [str(x) for x in z["dec_weight_names"]]
                    s0001_names = [str(x) for x in z["s0001_names"]]
                    s01_names = [str(x) for x in z["s01_names"]]
                    m0_bsq = np.zeros((len(w_names), 578, 5, 4, 4), dtype=np.float64)
                    br_bsq = np.zeros((len(b_names), len(w_names), 578, 5, 4, 4), dtype=np.float64)
                    t1_bsq = np.zeros((len(b_names), len(d_names), 578, 5, 4, 4), dtype=np.float64)
                    t2_bsq = np.zeros((len(b_names), len(d_names), 578, 5, 4, 4), dtype=np.float64)
                    s0001_m0 = np.zeros((2, 578, 5, 4, 4), dtype=np.float64)
                    s0001_br = np.zeros((len(s0001_names), 2, 578, 5, 4, 4), dtype=np.float64)
                    s01_m0 = np.zeros((2, 578, 5, 4, 4), dtype=np.float64)
                    s01_br = np.zeros((len(s01_names), 2, 578, 5, 4, 4), dtype=np.float64)
                if zi == 0:
                    b_n[h_ids] = z["b_n"]
                    row_valid[h_ids] = z["valid_cp"]
                g7_bsq[h_ids, zi] = z["g7_bsq"]
                m0_bsq[:, h_ids, zi] = z["m0_fuse_bsq"]
                br_bsq[:, :, h_ids, zi] = z["br_fuse_bsq"]
                t1_bsq[:, :, h_ids, zi] = z["net_t1_bsq"]
                t2_bsq[:, :, h_ids, zi] = z["net_t2_bsq"]
                s0001_m0[:, h_ids, zi] = z["s0001_m0"]
                s0001_br[:, :, h_ids, zi] = z["s0001_br"]
                s01_m0[:, h_ids, zi] = z["s01_m0"]
                s01_br[:, :, h_ids, zi] = z["s01_br"]
                cur_em_names = [str(x) for x in z["em_names"]]
                for ei, enm in enumerate(cur_em_names):
                    if enm not in em_avail:
                        em_avail[enm] = (np.zeros((2, 578, 5, 4, 4), dtype=np.float64), np.zeros((578, 5), dtype=bool))
                    em_avail[enm][0][:, h_ids, zi] = z["em_br"][ei]
                    em_avail[enm][1][h_ids, zi] = True

    assert bool((seen == 1).all()) and int(row_valid.sum()) == 2309
    assert [int(row_valid[:, i].sum()) for i in range(4)] == [578, 578, 575, 578]
    n_tot = np.maximum(b_n.sum(axis=-1), 1)
    cnt_p = row_valid.sum(axis=1)

    def _cs_from_bsq(bsq: np.ndarray) -> np.ndarray:
        c = np.where(row_valid[:, None, :, None], bsq / n_tot[:, None, :, None], 0.0)
        return c.sum(axis=(2, 3)) / cnt_p[:, None]

    def _csp_from_bsq(bsq: np.ndarray) -> np.ndarray:
        c = np.where(row_valid[:, None, :, None], bsq / n_tot[:, None, :, None], 0.0)
        return c.sum(axis=3)  # [578, 5, 4]

    def _band_contrib_cs(bsq: np.ndarray) -> np.ndarray:
        c = np.where(row_valid[:, None, :, None], bsq / n_tot[:, None, :, None], 0.0)
        return c.sum(axis=2) / cnt_p[:, None, None]  # [578, 5, 4]

    wi_map = {w: i for i, w in enumerate(w_names)}
    bi_map = {b: i for i, b in enumerate(b_names)}
    di_map = {w: i for i, w in enumerate(d_names)}

    g7_cs = _cs_from_bsq(g7_bsq)
    m0_cs = {w: _cs_from_bsq(m0_bsq[wi]) for w, wi in wi_map.items()}
    br_cs = {(b, w): _cs_from_bsq(br_bsq[bi, wi]) for b, bi in bi_map.items() for w, wi in wi_map.items()}

    # Verify exact V5b / V5c / Stage-1 historical benchmarks!
    hist = prereg["historical_references"]
    np.testing.assert_allclose(g7_cs.mean(), hist["v5b_full_net_train578_mse_x1e6"]["G7"], atol=1e-4)
    np.testing.assert_allclose(br_cs[("Local", "w100")].mean(), hist["v5b_full_net_train578_mse_x1e6"]["Local"], atol=1e-4)
    np.testing.assert_allclose(br_cs[("A0", "w100")].mean(), hist["v5b_full_net_train578_mse_x1e6"]["A0"], atol=1e-4)
    np.testing.assert_allclose(br_cs[("A0", "smooth")].mean(), hist["v5c_smooth_train578_mse_x1e6"]["A0_smooth"], atol=1e-4)
    np.testing.assert_allclose(br_cs[("Local", "smooth")].mean(), hist["v5c_smooth_train578_mse_x1e6"]["Local_smooth"], atol=1e-4)
    for nm, ref in hist["phase_cr_probe_train578_mse_x1e6"].items():
        if nm != "P3":
            got = m0_cs["w100"].mean() if nm == "M0" else br_cs[(nm, "w100")].mean()
            np.testing.assert_allclose(got, ref, atol=1e-3, err_msg=f"Stage-1 {nm} mismatch: {got} vs {ref}")

    # Shared 10,000-draw paired cluster x seed bootstrap
    bw = make_shared_bootstrap_weights(groups, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, n_seeds=5)

    def _raw(b: str) -> np.ndarray:
        return m0_cs["w100"] if b == "M0" else (g7_cs if b == "G7" else br_cs[(b, "w100")])

    def _sm(b: str) -> np.ndarray:
        return m0_cs["smooth"] if b == "M0" else (g7_cs if b == "G7" else br_cs[(b, "smooth")])

    # Aggregate EDF by (arm, lam)
    edf_by_arm_lam: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    for r in edf_rows_all:
        edf_by_arm_lam.setdefault((r["arm"], float(r["lam"])), []).append(r)
    edf_csv_rows = []
    m0_edf_01 = float(np.mean([r["edf"] for r in edf_by_arm_lam[("M0", PRIMARY_LAM)]]))
    for (anm, lv), lst in sorted(edf_by_arm_lam.items()):
        em = float(np.mean([r["edf"] for r in lst]))
        esd = float(np.std([r["edf"] for r in lst], ddof=1))
        edf_csv_rows.append({
            "arm": anm, "lam": lv, "method": lst[0]["method"],
            "d_total": lst[0]["d_total"], "d_act_mean": float(np.mean([r["d_act"] for r in lst])),
            "rank_abb": lst[0]["rank_abb"],
            "edf_mean": em, "edf_sd": esd, "edf_minus_M0_01": em - m0_edf_01,
            "mc_se_max": float(max(r["mc_se"] for r in lst)),
            "trunc_err_max": float(max(r["trunc_err"] for r in lst)),
            "n_probes_max": int(max(r["n_probes"] for r in lst)),
            "m_step_max": int(max(r["m_step"] for r in lst)),
            "se_met_count": int(sum(1 for r in lst if r["se_met"])),
            "units": len(lst),
            "raw_mse_x1e6": float(_raw(anm).mean()) if lv == PRIMARY_LAM and (anm in bi_map or anm == "M0") else float("nan"),
        })
    write_csv(report_dir / "edf.csv", edf_csv_rows)

    # Basis CSV (mean across 25 units + merged ranks)
    basis_summary = []
    for si, S in enumerate(PREFIXES):
        for p_i in range(5):
            sub = [r for r in basis_rows_all if r["S"] == S and r["phase_idx"] == p_i]
            if not sub:
                continue
            basis_summary.append({
                "kind": "per_S_phase", "S": S, "phase_idx": p_i,
                "n_fit_mean": float(np.mean([r["n_fit"] for r in sub])),
                "num_rank_min": int(min(r["num_rank"] for r in sub)),
                "mean_energy_frac": float(np.mean([r["mean_energy_frac"] for r in sub])),
                "cum_e_1": float(np.mean([r["cum_e_1"] for r in sub])),
                "cum_e_2": float(np.mean([r["cum_e_2"] for r in sub])),
                "cum_e_4": float(np.mean([r["cum_e_4"] for r in sub])),
                "cum_e_8": float(np.mean([r["cum_e_8"] for r in sub])),
                "gap_rel_1_min": float(min(r["gap_rel_1"] for r in sub)),
                "gap_rel_2_min": float(min(r["gap_rel_2"] for r in sub)),
                "gap_rel_4_min": float(min(r["gap_rel_4"] for r in sub)),
                "gap_rel_8_min": float(min(r["gap_rel_8"] for r in sub)),
                "deg_1_units": int(sum(1 for r in sub if r["deg_1"])),
                "deg_2_units": int(sum(1 for r in sub if r["deg_2"])),
                "deg_4_units": int(sum(1 for r in sub if r["deg_4"])),
                "deg_8_units": int(sum(1 for r in sub if r["deg_8"])),
            })
    write_csv(report_dir / "basis.csv", basis_summary + [
        {"kind": r["kind"], "S": r["S"], "phase_idx": r["k"], "n_fit_mean": r["cols"], "num_rank_min": r["num_rank"], "mean_energy_frac": float("nan"), "cum_e_1": float("nan"), "cum_e_2": float("nan"), "cum_e_4": float("nan"), "cum_e_8": float("nan"), "gap_rel_1_min": float("nan"), "gap_rel_2_min": float("nan"), "gap_rel_4_min": float("nan"), "gap_rel_8_min": float("nan"), "deg_1_units": 0, "deg_2_units": 0, "deg_4_units": 0, "deg_8_units": 0}
        for r in merged_rows_all if r["fold"] == 0 and r["seed"] == 7
    ])

    # Families A, B, C, D, Joint ABC, Grid (176 items)
    rand4_raw = (_raw("Rand4_0") + _raw("Rand4_1") + _raw("Rand4_2")) / 3.0
    rand4_sm = (_sm("Rand4_0") + _sm("Rand4_1") + _sm("Rand4_2")) / 3.0
    trand4_raw = (_raw("T-Rand4_0") + _raw("T-Rand4_1") + _raw("T-Rand4_2")) / 3.0
    trand4_sm = (_sm("T-Rand4_0") + _sm("T-Rand4_1") + _sm("T-Rand4_2")) / 3.0

    def _mk_items(defs: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Dict[str, Any]]:
        return {nm: paired_stat_summary(c - x, c, bw) for nm, (c, x) in defs.items()}

    famA = _mk_items({
        "E1a": (_raw("GL4"), _raw("P2")),
        "E2a": (_raw("R16"), _raw("R4")),
        "E2b": (rand4_raw, _raw("R4")),
    })
    famA["E1b"] = paired_stat_summary(
        (_raw("GL4") - _raw("P2")) - (_raw("P4") - _raw("P1")),
        _raw("P1"),
        bw,
    )
    famA = {k: famA[k] for k in ("E1a", "E1b", "E2a", "E2b")}
    famB = _mk_items({
        **{f"Net_{b}_smooth": (_sm("M0"), _sm(b)) for b in ("P2", "GL4", "P0", "Local", "R4", "A0")},
        **{f"Abs_{b}_smooth": (_sm("G7"), _sm(b)) for b in ("P2", "GL4", "P0", "Local", "R4", "A0")},
    })
    famC = _mk_items({
        "smooth_P2_vs_GL4": (_sm("GL4"), _sm("P2")),
        "smooth_P2_vs_P0": (_sm("P0"), _sm("P2")),
        "smooth_R4_vs_R16": (_sm("R16"), _sm("R4")),
        "smooth_R4_vs_R4Recent": (_sm("R4-Recent"), _sm("R4")),
        "smooth_R4_vs_Rand4mean": (rand4_sm, _sm("R4")),
    })
    famD = _mk_items({
        "raw_T4_vs_T16": (_raw("T16"), _raw("T4")),
        "raw_T4_vs_TRand4mean": (trand4_raw, _raw("T4")),
        "Net_T4_smooth": (_sm("M0"), _sm("T4")),
        "Abs_T4_smooth": (_sm("G7"), _sm("T4")),
        "smooth_T4_vs_T16": (_sm("T16"), _sm("T4")),
        "smooth_T4_vs_T4Recent": (_sm("T4-Recent"), _sm("T4")),
        "smooth_T4_vs_TRand4mean": (trand4_sm, _sm("T4")),
    })
    cA, sA = compute_family_max_t(famA)
    cB, sB = compute_family_max_t(famB)
    cC, sC = compute_family_max_t(famC)
    cD, sD = compute_family_max_t(famD)
    famABC = {**famA, **famB, **famC}
    cABC, sABC = compute_family_max_t(famABC)

    # Grid family (8 non-endpoint weights x 22 required non-duplicate branches = 176 Net comparisons)
    famGrid_defs = {}
    for wn in NON_ENDPOINT_WEIGHTS:
        for bn in REQUIRED_GRID_BRANCHES:
            famGrid_defs[f"{bn}__{wn}"] = (m0_cs[wn], br_cs[(bn, wn)])
    famGrid = _mk_items(famGrid_defs)
    cGrid, sGrid = compute_family_max_t(famGrid)

    # Extra paired comparisons (Exp 1 info controls, IE, secondary structural contrasts)
    famExtra = _mk_items({
        "P4_minus_GL4": (_raw("P4"), _raw("GL4")),
        "P1_minus_P2": (_raw("P1"), _raw("P2")),
        "GL7_minus_P2": (_raw("GL7"), _raw("P2")),
        "P0_minus_P2": (_raw("P0"), _raw("P2")),
        "M0_minus_P2": (_raw("M0"), _raw("P2")),
        "A1_minus_A3": (_raw("A1"), _raw("A3")),
        "P2_minus_A3": (_raw("P2"), _raw("A3")),
        "A1don_minus_A3don": (_raw("A1-donor"), _raw("A3-donor")),
        "A3don_minus_A3": (_raw("A3-donor"), _raw("A3")),
        "IE_I_minus_IE": (_raw("IE-I"), _raw("IE-IE")),
        "IE_IE_minus_prod": (_raw("IE-IE"), _raw("IE-IE_prod")),
        "IE_perm_minus_prod": (_raw("IE-IE_perm"), _raw("IE-IE_prod")),
        "R4_minus_R4Recent": (_raw("R4-Recent"), _raw("R4")),
        "T4_minus_T4Recent": (_raw("T4-Recent"), _raw("T4")),
        "smooth_GL4_vs_P4": (_sm("P4"), _sm("GL4")),
        "smooth_P2_vs_P1": (_sm("P1"), _sm("P2")),
        "smooth_P2_vs_Local": (_sm("Local"), _sm("P2")),
        "smooth_P2_vs_A0": (_sm("A0"), _sm("P2")),
        "smooth_R4_vs_Local": (_sm("Local"), _sm("R4")),
        "smooth_R4_vs_A0": (_sm("A0"), _sm("R4")),
        "smooth_T4_vs_Local": (_sm("Local"), _sm("T4")),
        "smooth_T4_vs_A0": (_sm("A0"), _sm("T4")),
    })

    def _emit_paired(fam_name: str, raw_d: Dict[str, Any], sim_d: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out_r = []
        for k, v in raw_d.items():
            sr = sim_d[k] if sim_d is not None else {"sim95_lo": v["ci95_lo"], "sim95_hi": v["ci95_hi"], "p_adj": float("nan"), "c_crit": float("nan"), "classification": "EXPLORATORY"}
            out_r.append({
                "family": fam_name, "comparison": k, "cells": v["n_cells"],
                "gain": v["gain"], "rel_drop_pct": v["rel_drop_pct"],
                "ci95_lo": v["ci95_lo"], "ci95_hi": v["ci95_hi"],
                "sim95_lo": sr["sim95_lo"], "sim95_hi": sr["sim95_hi"],
                "p_adj": sr["p_adj"], "c_crit": sr["c_crit"],
                "seeds_positive": v["seeds_positive"], "cells_positive": v["cells_positive"],
                "cell_gain_median": v["cell_gain_median"],
                "s7": v["s7"], "s42": v["s42"], "s123": v["s123"], "s2024": v["s2024"], "s3407": v["s3407"],
                "classification": sr["classification"],
            })
        return out_r

    paired_rows = (
        _emit_paired("A", famA, sA) + _emit_paired("B", famB, sB)
        + _emit_paired("C", famC, sC) + _emit_paired("D", famD, sD)
        + _emit_paired("ABC_joint", famABC, sABC)
        + _emit_paired("Extra", famExtra, None)
    )
    write_csv(report_dir / "paired.csv", paired_rows)

    # Interaction CSV (Exp 1 2x2 + info 2x2 + IE)
    inter_rows = []
    for nm in ("M0", "P1", "P4", "P2", "GL4", "GL7", "P0", "P0-pool", "P5-noOld", "N-noOld", "A1", "A3", "A1-donor", "A3-donor", "IE-I", "IE-E", "IE-IE", "IE-IE_prod", "IE-IE_perm"):
        ps = _raw(nm).mean(axis=0)
        ed = float(np.mean([r["edf"] for r in edf_by_arm_lam[(nm, PRIMARY_LAM)]]))
        inter_rows.append({"arm": nm, "mse_x1e6": float(ps.mean()), "sd_seeds": float(ps.std(ddof=1)), "edf_mean": ed, "lam": PRIMARY_LAM})
    write_csv(report_dir / "interaction.csv", inter_rows)

    # Equal-width rank & Concat rank CSVs
    eq_rows = []
    for nm in ("R1", "R2", "R4", "R8", "R16", "R4-Recent", "Rand4_0", "Rand4_1", "Rand4_2", "R4-shared", "T1", "T2", "T4", "T8", "T16", "T4-Recent", "T-Rand4_0", "T-Rand4_1", "T-Rand4_2", "P2", "GL4", "P0", "P1", "M0"):
        ps = _raw(nm).mean(axis=0)
        ed_list = edf_by_arm_lam[(nm, PRIMARY_LAM)]
        eq_rows.append({
            "arm": nm, "dyn_dim": 512, "d_act_mean": float(np.mean([r["d_act"] for r in ed_list])),
            "lam": PRIMARY_LAM, "edf_mean": float(np.mean([r["edf"] for r in ed_list])),
            "mse_x1e6": float(ps.mean()), "sd_seeds": float(ps.std(ddof=1)),
        })
    write_csv(report_dir / "rank_equal_width.csv", eq_rows)

    cc_rows = []
    for rk in RANKS:
        for suf in ("", "-shared"):
            nm = f"Concat-{rk}{suf}"
            ps = _raw(nm).mean(axis=0)
            ed_list = edf_by_arm_lam[(nm, PRIMARY_LAM)]
            cc_rows.append({
                "arm": nm, "k": rk, "shared_basis": bool(suf),
                "dyn_dim": 512 * rk, "d_act_mean": float(np.mean([r["d_act"] for r in ed_list])),
                "lam": PRIMARY_LAM, "edf_mean": float(np.mean([r["edf"] for r in ed_list])),
                "mse_x1e6": float(ps.mean()), "sd_seeds": float(ps.std(ddof=1)),
            })
    write_csv(report_dir / "rank_concat.csv", cc_rows)

    # EDF-match CSV (common matched cells/units only!)
    em_csv_rows = []
    edf_match_dir_ok: Dict[str, bool] = {}
    for chain_nm, ref_arm, m_arms in (("R", "R16", MATCH_ARMS_R), ("T", "T16", MATCH_ARMS_T)):
        ref_cs = _raw(ref_arm)
        for anm in m_arms:
            sub = [r for r in match_rows_all if r["chain"] == chain_nm and r["arm"] == anm]
            n_match = sum(1 for r in sub if r["status"] == "MATCHED")
            arr, av_m = em_avail.get(anm, (None, None))
            if arr is not None and av_m.all():
                cs_w100 = _cs_from_bsq(arr[0])
                cs_sm = _cs_from_bsq(arr[1])
                gain_vs_ref = float((ref_cs - cs_w100).mean())
                mse_w100 = float(cs_w100.mean())
                mse_sm = float(cs_sm.mean())
                net_sm = float((m0_cs["smooth"] - cs_sm).mean())
                status = "ALL_25_MATCHED"
                if anm in ("R4", "T4"):
                    edf_match_dir_ok[anm] = bool(gain_vs_ref > 0.0)
            elif arr is not None and av_m.any():
                cs_w100 = _cs_from_bsq(arr[0])
                cs_sm = _cs_from_bsq(arr[1])
                mse_w100 = float(cs_w100[av_m].mean())
                gain_vs_ref = float((ref_cs[av_m] - cs_w100[av_m]).mean())
                mse_sm = float(cs_sm[av_m].mean())
                net_sm = float((m0_cs["smooth"][av_m] - cs_sm[av_m]).mean())
                status = f"PARTIAL_{n_match}_of_25"
                if anm in ("R4", "T4"):
                    edf_match_dir_ok[anm] = False
            else:
                gain_vs_ref = mse_w100 = mse_sm = net_sm = float("nan")
                status = f"UNMATCHED_{n_match}_of_25"
                if anm in ("R4", "T4"):
                    edf_match_dir_ok[anm] = False
            em_csv_rows.append({
                "chain": chain_nm, "arm": anm, "target_ref": ref_arm,
                "matched_units": n_match, "status": status,
                "matched_lambda_med": float(np.median([r["matched_lambda"] for r in sub if r["status"] == "MATCHED"])) if n_match else float("nan"),
                "matched_edf_mean": float(np.mean([r["matched_edf"] for r in sub if r["status"] == "MATCHED"])) if n_match else float("nan"),
                "max_rel_gap": float(max(r["rel_gap"] for r in sub if r["status"] == "MATCHED")) if n_match else float("nan"),
                "mse_w100_matched": mse_w100, "gain_vs_ref_matched": gain_vs_ref,
                "mse_smooth_vs_primary_M0": mse_sm, "net_smooth_vs_primary_M0": net_sm,
            })
    write_csv(report_dir / "edf_match.csv", em_csv_rows)

    # Full fusion_grid.csv (all 10 weights x required 22 branches + M0 + G7 + duplicate/exploratory rows)
    extra_dup_branches = ("R16", "T16")
    extra_exp_branches = ("T-Rand4_0", "T-Rand4_1", "T-Rand4_2", "A1", "A3", "A1-donor", "A3-donor")
    fg_rows = []
    for wn in w_names:
        fg_rows.append({"weight": wn, "branch": "G7", "mse_x1e6": float(g7_cs.mean()), "m0_mse_x1e6": float(m0_cs[wn].mean()), "g7_mse_x1e6": float(g7_cs.mean()), "net_vs_m0": float((m0_cs[wn] - g7_cs).mean()), "abs_vs_g7": 0.0, "grid_sim95_lo": float("nan"), "grid_sim95_hi": float("nan"), "grid_cls": ""})
        fg_rows.append({"weight": wn, "branch": "M0", "mse_x1e6": float(m0_cs[wn].mean()), "m0_mse_x1e6": float(m0_cs[wn].mean()), "g7_mse_x1e6": float(g7_cs.mean()), "net_vs_m0": 0.0, "abs_vs_g7": float((g7_cs - m0_cs[wn]).mean()), "grid_sim95_lo": float("nan"), "grid_sim95_hi": float("nan"), "grid_cls": "IDENTITY"})
        for bn in REQUIRED_GRID_BRANCHES:
            gkey = f"{bn}__{wn}"
            sr = sGrid[gkey] if wn in NON_ENDPOINT_WEIGHTS else {"sim95_lo": float("nan"), "sim95_hi": float("nan"), "classification": "ENDPOINT"}
            fg_rows.append({
                "weight": wn, "branch": bn,
                "mse_x1e6": float(br_cs[(bn, wn)].mean()),
                "m0_mse_x1e6": float(m0_cs[wn].mean()),
                "g7_mse_x1e6": float(g7_cs.mean()),
                "net_vs_m0": float((m0_cs[wn] - br_cs[(bn, wn)]).mean()),
                "abs_vs_g7": float((g7_cs - br_cs[(bn, wn)]).mean()),
                "grid_sim95_lo": sr["sim95_lo"], "grid_sim95_hi": sr["sim95_hi"], "grid_cls": sr["classification"],
            })
        for bn, lbl in [(x, "DUPLICATE_VERIFY") for x in extra_dup_branches] + [(x, "EXPLORATORY") for x in extra_exp_branches]:
            if (bn, wn) in br_cs:
                fg_rows.append({
                    "weight": wn, "branch": bn,
                    "mse_x1e6": float(br_cs[(bn, wn)].mean()),
                    "m0_mse_x1e6": float(m0_cs[wn].mean()),
                    "g7_mse_x1e6": float(g7_cs.mean()),
                    "net_vs_m0": float((m0_cs[wn] - br_cs[(bn, wn)]).mean()),
                    "abs_vs_g7": float((g7_cs - br_cs[(bn, wn)]).mean()),
                    "grid_sim95_lo": float("nan"), "grid_sim95_hi": float("nan"), "grid_cls": lbl,
                })
    write_csv(report_dir / "fusion_grid.csv", fg_rows)

    # net_vs_m0.csv (with exact pointwise Net decomposition terms on smooth & w25/w50/w75)
    nm_branches = list(REQUIRED_GRID_BRANCHES) + [x for x in extra_dup_branches + extra_exp_branches if x in bi_map]
    nm_rows = []
    for wn in d_names:
        dwi = di_map[wn]
        for bn in nm_branches:
            bi = bi_map[bn]
            t1_cs = _cs_from_bsq(t1_bsq[bi, dwi])
            t2_cs = _cs_from_bsq(t2_bsq[bi, dwi])
            net_v = float((m0_cs[wn] - br_cs[(bn, wn)]).mean())
            abs_v = float((g7_cs - br_cs[(bn, wn)]).mean())
            np.testing.assert_allclose(float(t1_cs.mean() + t2_cs.mean()), net_v, atol=1e-4)
            nm_rows.append({
                "weight": wn, "branch": bn,
                "g7_mse_x1e6": float(g7_cs.mean()), "m0_mse_x1e6": float(m0_cs[wn].mean()),
                "cand_mse_x1e6": float(br_cs[(bn, wn)].mean()),
                "net_vs_m0": net_v, "abs_vs_g7": abs_v,
                "term1_direction": float(t1_cs.mean()), "term2_magnitude": float(t2_cs.mean()),
                "identity_err": abs(float(t1_cs.mean() + t2_cs.mean()) - net_v),
            })
    write_csv(report_dir / "net_vs_m0.csv", nm_rows)

    # Domains, Seeds, Bands (4-band + fixed-115 cohort)
    dom_rows = []
    seed_rows = []
    scope_defs = [
        ("Train_578", False, np.ones(578, dtype=bool)),
        ("10_domains", True, np.ones(578, dtype=bool)),
        ("core7_cell", False, np.isin(domains, CORE_7)),
        ("core7_domain", True, np.isin(domains, CORE_7)),
        ("other6_cell", False, np.isin(domains, OTHER_6)),
        ("other6_domain", True, np.isin(domains, OTHER_6)),
    ] + [(d, False, domains == d) for d in sorted(set(domains.tolist()))]
    rep_arms = ("G7", "M0", "P0", "P0-pool", "P1", "P2", "P4", "GL4", "GL7", "R4", "R4-Recent", "T4", "T4-Recent", "Local", "A0")
    for sc_nm, eq_d, msk in scope_defs:
        def _agg(arr: np.ndarray) -> np.ndarray:
            sub = arr[msk]
            if eq_d:
                return np.mean([sub[domains[msk] == d].mean(axis=0) for d in np.unique(domains[msk])], axis=0)
            return sub.mean(axis=0)
        for anm in rep_arms:
            r_ps = _agg(_raw(anm))
            s_ps = _agg(_sm(anm))
            dom_rows.append({"scope": sc_nm, "cells": int(msk.sum()), "groups": int(len(np.unique(groups[msk]))), "arm": anm, "mse_raw": float(r_ps.mean()), "mse_smooth": float(s_ps.mean()), "net_smooth_vs_m0": float((_agg(m0_cs["smooth"]) - s_ps).mean()), "abs_smooth_vs_g7": float((_agg(g7_cs) - s_ps).mean())})
            if sc_nm == "Train_578":
                for zi, sd in enumerate(SEEDS):
                    seed_rows.append({"arm": anm, "seed": sd, "mse_raw": float(r_ps[zi]), "mse_smooth": float(s_ps[zi]), "net_smooth_vs_m0": float(_agg(m0_cs["smooth"])[zi] - s_ps[zi])})
    write_csv(report_dir / "domains.csv", dom_rows)
    write_csv(report_dir / "seeds.csv", seed_rows)

    # 4-band breakdown + fixed 115-cell cohort
    band_rows = []
    sm_wi = wi_map["smooth"]
    w100_wi = wi_map["w100"]
    for label, ctrl_bsq, cand_bsq in (
        ("E1a(GL4-P2)_raw", br_bsq[bi_map["GL4"], w100_wi], br_bsq[bi_map["P2"], w100_wi]),
        ("E2a(R16-R4)_raw", br_bsq[bi_map["R16"], w100_wi], br_bsq[bi_map["R4"], w100_wi]),
        ("Net_P2_smooth", m0_bsq[sm_wi], br_bsq[bi_map["P2"], sm_wi]),
        ("Net_GL4_smooth", m0_bsq[sm_wi], br_bsq[bi_map["GL4"], sm_wi]),
        ("Net_R4_smooth", m0_bsq[sm_wi], br_bsq[bi_map["R4"], sm_wi]),
        ("Net_T4_smooth", m0_bsq[sm_wi], br_bsq[bi_map["T4"], sm_wi]),
        ("Abs_P2_smooth", g7_bsq, br_bsq[bi_map["P2"], sm_wi]),
        ("Abs_A0_smooth", g7_bsq, br_bsq[bi_map["A0"], sm_wi]),
        ("Abs_Local_smooth", g7_bsq, br_bsq[bi_map["Local"], sm_wi]),
    ):
        cc = _band_contrib_cs(ctrl_bsq) - _band_contrib_cs(cand_bsq)
        for bi_i, bn_s in enumerate(BAND_NAMES):
            cov = b_n[:, :, bi_i].sum(axis=1) > 0
            if cov.any():
                c_den = np.maximum(b_n[cov, :, bi_i], 1)
                c_v = (b_n[cov, :, bi_i] > 0)
                c_ctrl = ((np.where(c_v[:, None, :], ctrl_bsq[cov, :, :, bi_i] / c_den[:, None, :], 0.0).sum(axis=2)) / c_v.sum(axis=1)[:, None]).mean()
                c_cand = ((np.where(c_v[:, None, :], cand_bsq[cov, :, :, bi_i] / c_den[:, None, :], 0.0).sum(axis=2)) / c_v.sum(axis=1)[:, None]).mean()
            else:
                c_ctrl = c_cand = float("nan")
            band_rows.append({
                "comparison": label, "band": bn_s,
                "cells_covered": int(cov.sum()), "groups_covered": int(len(np.unique(groups[cov]))) if cov.any() else 0,
                "contribution": float(cc[:, :, bi_i].mean()),
                "ctrl_cond_mse": float(c_ctrl), "cand_cond_mse": float(c_cand),
            })
    write_csv(report_dir / "bands.csv", band_rows)

    # Sensitivity CSV: domain drops (all 10 LODO + group 89), R2_chg, lambda=0.001/0.1, per-S, fixed-115
    sens_rows: List[Dict[str, Any]] = []
    all_doms = sorted(set(domains.tolist()))
    drop_defs = [("no_group_89", groups != 89)] + [(f"no_{d}", domains != d) for d in all_doms]
    key_contrasts = (
        ("E1a", _raw("GL4") - _raw("P2")),
        ("E1b", (_raw("GL4") - _raw("P2")) - (_raw("P4") - _raw("P1"))),
        ("E2a", _raw("R16") - _raw("R4")),
        ("E2b", rand4_raw - _raw("R4")),
        ("Net_P2_smooth", _sm("M0") - _sm("P2")),
        ("Net_GL4_smooth", _sm("M0") - _sm("GL4")),
        ("Net_R4_smooth", _sm("M0") - _sm("R4")),
        ("Net_T4_smooth", _sm("M0") - _sm("T4")),
        ("Abs_P2_smooth", _sm("G7") - _sm("P2")),
        ("Abs_A0_smooth", _sm("G7") - _sm("A0")),
    )
    for dnm, dm in drop_defs:
        for cnm, mat in key_contrasts:
            ps = mat[dm].mean(axis=0)
            sens_rows.append({"kind": "diagnostic_drop", "label": dnm, "comparison": cnm, "cells": int(dm.sum()), "groups": int(len(np.unique(groups[dm]))), "gain": float(ps.mean()), "seeds_positive": int((ps > 0).sum())})
    for cnm, mat in key_contrasts[:5]:
        lodo_vals = [float(mat[domains != d].mean()) for d in all_doms]
        sens_rows.append({"kind": "lodo_range", "label": f"LODO[{min(lodo_vals):.2f},{max(lodo_vals):.2f}]", "comparison": cnm, "cells": 578, "groups": 271, "gain": float(mat.mean()), "seeds_positive": int((mat.mean(axis=0) > 0).sum())})

    # Per-prefix S
    for si, S in enumerate(PREFIXES):
        vm = row_valid[:, si]
        for cnm, b_c, b_x, wi in (
            ("E1a", "GL4", "P2", w100_wi), ("E2a", "R16", "R4", w100_wi),
            ("Net_P2_smooth", "M0", "P2", sm_wi), ("Net_T4_smooth", "M0", "T4", sm_wi),
        ):
            cb = m0_bsq[wi] if b_c == "M0" else br_bsq[bi_map[b_c], wi]
            xb = br_bsq[bi_map[b_x], wi]
            g_s = (_csp_from_bsq(cb)[vm, :, si] - _csp_from_bsq(xb)[vm, :, si]).mean(axis=0)
            sens_rows.append({"kind": "per_prefix", "label": f"S={S}", "comparison": cnm, "cells": int(vm.sum()), "groups": int(len(np.unique(groups[vm]))), "gain": float(g_s.mean()), "seeds_positive": int((g_s > 0).sum())})

    # R2_chg
    for cnm, b_c, b_x in (("R2c_P0-P2", "R2c_P0", "R2c_P2"), ("R2c_GL4-P2", "R2c_GL4", "R2c_P2"), ("R2c_R16-R4", "R2c_P1", "R2c_R4"), ("R2c_T16-T4", "R2c_T16", "R2c_T4")):
        ps = (_raw(b_c) - _raw(b_x)).mean(axis=0)
        sens_rows.append({"kind": "R2_chg", "label": "phase_0_4_2_3", "comparison": cnm, "cells": 578, "groups": 271, "gain": float(ps.mean()), "seeds_positive": int((ps > 0).sum())})

    # Lambda sensitivities (same-lambda M0!)
    for ltag, m0_a, br_a, nm_l in (("lam0001", s0001_m0, s0001_br, s0001_names), ("lam01", s01_m0, s01_br, s01_names)):
        s_map = {n: i for i, n in enumerate(nm_l)}
        for anm in ("P0", "P1", "P2", "P4", "GL4", "R4", "T4"):
            r_m = _cs_from_bsq(br_a[s_map[anm], 0]).mean(axis=0)
            sm_m = (_cs_from_bsq(m0_a[1]) - _cs_from_bsq(br_a[s_map[anm], 1])).mean(axis=0)
            sens_rows.append({"kind": "lambda_sens", "label": ltag, "comparison": f"{anm}_raw_mse", "cells": 578, "groups": 271, "gain": float(r_m.mean()), "seeds_positive": 0})
            sens_rows.append({"kind": "lambda_sens", "label": ltag, "comparison": f"Net_{anm}_smooth", "cells": 578, "groups": 271, "gain": float(sm_m.mean()), "seeds_positive": int((sm_m > 0).sum())})

    # Fixed 115-cell cohort (1-500 vs 1001+)
    fc_mask = row_valid & np.all(b_n > 0, axis=2)
    fc_cells = np.any(fc_mask, axis=1)
    fc_info = {"cells": int(fc_cells.sum()), "groups": int(len(np.unique(groups[fc_cells]))), "domains": int(len(np.unique(domains[fc_cells]))), "prefix_pairs": int(fc_mask.sum())}
    fc_idx = np.flatnonzero(fc_cells)
    for cnm, cb, xb in (("E1a_raw", br_bsq[bi_map["GL4"], w100_wi], br_bsq[bi_map["P2"], w100_wi]), ("E2a_raw", br_bsq[bi_map["R16"], w100_wi], br_bsq[bi_map["R4"], w100_wi]), ("Net_P2_w50", m0_bsq[wi_map["w50"]], br_bsq[bi_map["P2"], wi_map["w50"]])):
        for tag, sl in (("1-500", slice(0, 2)), ("1001+", slice(3, 4))):
            def _fc(arr: np.ndarray) -> np.ndarray:
                sq = arr[:, :, :, sl].sum(axis=3)
                nn = np.maximum(b_n[:, :, sl].sum(axis=2), 1)
                vals = np.where(fc_mask[:, None, :], sq / nn[:, None, :], 0.0)
                return vals[fc_idx].sum(axis=2) / fc_mask[fc_idx].sum(axis=1)[:, None]
            ps = (_fc(cb) - _fc(xb)).mean(axis=0)
            sens_rows.append({"kind": "fixed_cohort_115", "label": tag, "comparison": cnm, "cells": fc_info["cells"], "groups": fc_info["groups"], "gain": float(ps.mean()), "seeds_positive": int((ps > 0).sum())})
    # LOCO/LOSO on Family A + Net_P2_smooth
    for cnm, mat in (("E1a", _raw("GL4") - _raw("P2")), ("E1b", (_raw("GL4") - _raw("P2")) - (_raw("P4") - _raw("P1"))), ("E2a", _raw("R16") - _raw("R4")), ("E2b", rand4_raw - _raw("R4")), ("Net_P2_smooth", _sm("M0") - _sm("P2"))):
        lo_s, hi_s, lo_g, hi_g = loso_loco_ranges(mat, groups)
        sens_rows.append({"kind": "loso_loco", "label": f"LOSO[{lo_s:.2f},{hi_s:.2f}]_LOCO[{lo_g:.2f},{hi_g:.2f}]", "comparison": cnm, "cells": 578, "groups": 271, "gain": float(mat.mean()), "seeds_positive": int((mat.mean(axis=0) > 0).sum())})
    write_csv(report_dir / "sensitivity.csv", sens_rows)

    # Save compact anonymous verification artifacts (NO raw IDs, waveforms, or weights!)
    anon_grid_arms = ["G7", "M0"] + list(REQUIRED_GRID_BRANCHES) + ["R16", "T16", "T-Rand4_0", "T-Rand4_1", "T-Rand4_2"]
    with gzip.open(report_dir / "anon_cr_final_grid.csv.gz", "wt", encoding="utf-8", newline="") as gf:
        w = csv.writer(gf)
        w.writerow(["anon_cell", "seed", "branch", "weight", "mse_x1e6"])
        for bn in anon_grid_arms:
            for wn in ("w0", "w100", "smooth"):
                arr = g7_cs if bn == "G7" else (m0_cs[wn] if bn == "M0" else br_cs[(bn, wn)])
                for ci in range(578):
                    for zi, sd in enumerate(SEEDS):
                        w.writerow([ci, sd, bn, wn, f"{arr[ci, zi]:.6f}"])

    band_series = {
        "G7": g7_bsq,
        "M0": m0_bsq[w100_wi],
        "P2": br_bsq[bi_map["P2"], w100_wi],
        "P2_smooth": br_bsq[bi_map["P2"], sm_wi],
    }
    with gzip.open(report_dir / "anon_cr_final_bands.csv.gz", "wt", encoding="utf-8", newline="") as gf:
        w = csv.writer(gf)
        w.writerow(["series", "anon_cell", "seed", "S", "b0_sq", "b1_sq", "b2_sq", "b3_sq", "b0_n", "b1_n", "b2_n", "b3_n"])
        for snm, arr in band_series.items():
            for ci in range(578):
                for zi, sd in enumerate(SEEDS):
                    for si, S in enumerate(PREFIXES):
                        if not row_valid[ci, si]:
                            continue
                        bs = arr[ci, zi, si]
                        bn = b_n[ci, si]
                        w.writerow([snm, ci, sd, S, f"{bs[0]:.6f}", f"{bs[1]:.6f}", f"{bs[2]:.6f}", f"{bs[3]:.6f}", int(bn[0]), int(bn[1]), int(bn[2]), int(bn[3])])

    # Render 3 SVG figures
    raw_stats = {
        nm: {"mse": float(_raw(nm).mean()), "edf": float(np.mean([r["edf"] for r in edf_by_arm_lam[(nm, PRIMARY_LAM)]]))}
        for nm in ("M0", "P0", "P1", "P2", "P4", "GL4", "R1", "R2", "R4", "R8", "R16", "T1", "T2", "T4", "T8", "T16")
    }
    render_cr_final_svgs(report_dir, raw_stats, {**famA, **{k: {**famA[k], **sA[k]} for k in famA}}, {**famB, **{k: {**famB[k], **sB[k]} for k in famB}}, {**famD, **{k: {**famD[k], **sD[k]} for k in famD}})

    # Decision JSON
    dec = classify_verdicts(sA, sB, sC, sD, edf_match_dir_ok, [], t_available=True)
    dec["critical_values"] = {"A": cA, "B": cB, "C": cC, "D": cD, "ABC_joint": cABC, "Grid_176": cGrid}
    dec["fixed_cohort_info"] = fc_info
    dec["parity_checks"] = {
        "replay_t16_vs_fnat_max_abs": replay_t16_max,
        "replay_dh_vs_extract_max_abs": replay_dh_max,
        "fit_max_rel_res": fit_res_max,
        "fit_stage1_mse_max_diff": fit_s1_max,
        "fuse_pointwise_net_identity_max_err_x1e6": fuse_id_max,
    }
    dec["elapsed_analyze_sec"] = round(time.time() - t0, 2)
    _atomic_json(report_dir / "decision.json", dec)

    # Merge parity_checks, edf_summary, and fixed_cohort_info into checks.json (preserving audit fields)
    checks_p = report_dir / "checks.json"
    checks_obj = json.loads(checks_p.read_text(encoding="utf-8")) if checks_p.is_file() else {}
    edf_001 = [r for r in edf_rows_all if abs(float(r["lam"]) - PRIMARY_LAM) < 1e-12]
    checks_obj["parity_checks"] = dec["parity_checks"]
    checks_obj["edf_summary"] = {
        "se_unmet_count": int(sum(1 for r in edf_001 if not r["se_met"])),
        "se_total_rows": len(edf_001),
        "max_trunc_err_001": float(max(r["trunc_err"] for r in edf_001)) if edf_001 else 0.0,
        "matched_total": int(sum(1 for r in match_rows_all if r["status"] == "MATCHED")),
        "matched_expected": len(match_rows_all),
        "match_max_rel_gap": float(max((r["rel_gap"] for r in match_rows_all if r["status"] == "MATCHED"), default=0.0)),
    }
    checks_obj["fixed_cohort_info"] = fc_info
    checks_obj["val_accessed"] = False
    checks_obj["test_accessed"] = False
    checks_obj["backbone_retrained"] = False
    _atomic_json(checks_p, checks_obj)

    # Manifest
    files_sha = {p.name: sha256_file(p) for p in sorted(report_dir.iterdir()) if p.is_file() and p.name != "manifest.json"}
    _atomic_json(report_dir / "manifest.json", {
        "experiment": "CR-Final",
        "git_head": "220fa391561292e877bf0d82977230db679f040e",
        "v5b_base": "3abf27c498d915f23182c2d151b2a33c0530772c",
        "code_sha256": _code_hash(),
        "val_accessed": False,
        "test_accessed": False,
        "backbone_retrained": False,
        "files": files_sha,
    })
    print(f"[ANALYZE] Complete | overall={dec['overall_status']} | sq={dec['shared_query_memory']} | R={dec['low_rank_R_chain']} | T={dec['low_rank_T_chain']} | {dec['elapsed_analyze_sec']}s", flush=True)


def cmd_verify(args: argparse.Namespace) -> None:
    syn = run_all_tests()
    ver = verify_from_anonymous_artifacts(Path(args.report_dir), Path(args.archive) / "assignment.csv")
    print(json.dumps({"synthetic": syn, "offline_recompute": ver}, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["selftest", "audit", "features", "fit", "edf", "fuse", "analyze", "verify", "all"])
    ap.add_argument("--v5-out", default=os.environ.get("V5_OUT", "/data1/chen_home/phase6_v5b_3abf27c"))
    ap.add_argument("--v5-data", default=os.environ.get("V5_DATA", "/data1/chen_home/phase6_ce_mamba"))
    ap.add_argument("--cr-out", default=os.environ.get("CR_OUT", "/data1/chen_home/phase_cr_probe_8f8ec17"))
    ap.add_argument("--cr-final-out", default=os.environ.get("CR_FINAL_OUT", "/data1/chen_home/phase_cr_final_220fa39"))
    ap.add_argument("--archive", default=str(REPO_ROOT / "reports" / "phase_v5b"))
    ap.add_argument("--report-dir", default=str(REPO_ROOT / "reports" / "phase_cr_final"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cycle-batch", type=int, default=64)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="7,42,123,2024,3407")
    args = ap.parse_args()

    if args.cmd == "selftest":
        print(json.dumps(run_all_tests(), indent=2))
    elif args.cmd == "audit":
        cmd_audit(args)
    elif args.cmd == "features":
        cmd_features(args)
    elif args.cmd == "fit":
        cmd_fit(args)
    elif args.cmd == "edf":
        cmd_edf(args)
    elif args.cmd == "fuse":
        cmd_fuse(args)
    elif args.cmd == "analyze":
        cmd_analyze(args)
    elif args.cmd == "verify":
        cmd_verify(args)
    elif args.cmd == "all":
        cmd_audit(args)
        cmd_features(args)
        cmd_fit(args)
        cmd_edf(args)
        cmd_fuse(args)
        cmd_analyze(args)
        cmd_verify(args)


if __name__ == "__main__":
    main()
