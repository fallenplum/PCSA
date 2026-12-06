"""Phase B causal multi-cutoff static fixed-grid dataset builder (zero target leakage)."""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.psc_mamba2_v4 import common as v4c
from scripts.cd_mamba_v5_gate import common as vc
from scripts.cd_mamba_v5_gate import diff_fields as dfld

PHASE_B_DOMAINS: Tuple[str, ...] = ("MATR", "ISU_ILCC", "HUST")
PHASE_B_SEEDS: Tuple[int, ...] = (2024, 1234)
CUTOFFS: Tuple[int, ...] = (40, 60, 80, 100)
PHASE_B_CACHE = vc.CACHE_DIR / "phase_b"
PHASE_B_FITS = PHASE_B_CACHE / "fits"


def extract_cell_static_multicutoff(
    phys_cell: np.ndarray,
    pm_cell: np.ndarray,
    *,
    grid_n: int = dfld.GRID_N,
) -> Dict[str, Any]:
    """Extract causal static fixed-grid X_ref [4, 64] and X_obs[K] [4, 64] for K in (40, 60, 80, 100).

    Channels:
      0: charge V(q)
      1: discharge V(q)
      2: charge q_filt(V)
      3: discharge q_filt(V)
    Reference curves built ONLY from records 6..15 (Q* from 1..20).
    For cutoff K, X_obs[K] averages strictly records 21..K (indices 20..K-1).
    """
    traces: Dict[Tuple[int, int], Optional[Dict[str, Any]]] = {}
    for k in range(dfld.OBS_END):
        for ph in (0, 1):
            if np.sum(pm_cell[k, ph]) >= 10:
                traces[(k, ph)] = dfld.clean_cycle_trace(
                    phys_cell[k, ph, :, 0],
                    phys_cell[k, ph, :, 1],
                    phys_cell[k, ph, :, 2],
                    pm_cell[k, ph],
                )
            else:
                traces[(k, ph)] = None

    q_star = dfld.compute_cell_q_star(traces)
    x_ref = np.zeros((4, grid_n), dtype=np.float32)
    m_ref = np.zeros((4, grid_n), dtype=bool)
    raw_rec = np.full((dfld.OBS_END - dfld.OBS_START, 4, grid_n), np.nan, dtype=np.float32)
    raw_mask = np.zeros((dfld.OBS_END - dfld.OBS_START, 4, grid_n), dtype=bool)

    for ph in (0, 1):
        ref_trs = [traces[(k, ph)] for k in range(dfld.REF_START, dfld.REF_END) if traces[(k, ph)] is not None]
        if len(ref_trs) < 2:
            continue

        # 1. Fixed q_grid -> V(q) (channels 0, 1)
        q_mins = [float(tr["q"][0] / q_star) for tr in ref_trs]
        q_maxs = [float(tr["q"][-1] / q_star) for tr in ref_trs]
        q_lo = float(np.clip(np.median(q_mins), 0.0, 1.0))
        q_hi = float(np.clip(np.median(q_maxs), 0.05, 1.25))
        if q_hi - q_lo >= 0.05:
            q_grid = np.linspace(q_lo, q_hi, grid_n)
            v_refs, m_refs = [], []
            for tr in ref_trs:
                vq_k, mk_k = dfld.eval_vq_on_grid(tr, q_star, q_grid)
                v_refs.append(vq_k); m_refs.append(mk_k)
            min_cnt = max(2, len(ref_trs) // 2)
            cnt_v = np.sum(np.stack(m_refs, axis=0), axis=0)
            ok_vref = cnt_v >= min_cnt
            if np.any(ok_vref):
                v_ref_c = np.nanmedian(np.stack(v_refs, axis=0)[:, ok_vref], axis=0)
                x_ref[ph, ok_vref] = v_ref_c.astype(np.float32)
                m_ref[ph, ok_vref] = True
                for idx_t, k in enumerate(range(dfld.OBS_START, dfld.OBS_END)):
                    vq_k, mk_k = dfld.eval_vq_on_grid(traces[(k, ph)], q_star, q_grid)
                    mk = mk_k & ok_vref & np.isfinite(vq_k)
                    if np.any(mk):
                        raw_rec[idx_t, ph, mk] = vq_k[mk].astype(np.float32)
                        raw_mask[idx_t, ph, mk] = True

        # 2. Fixed V_grid -> q_filt(V) (channels 2, 3)
        v_lo_list, v_hi_list = [], []
        for tr in ref_trs:
            qn = tr["q"] / q_star
            info = dfld._analyze_monotonic_voltage_branches(tr["v"], qn, tr["idx"], ph)
            ab, bb = info["seg_basic"]
            if bb - ab >= 5:
                v_seg = tr["v"][ab:bb]
                v_lo_list.append(float(np.min(v_seg)))
                v_hi_list.append(float(np.max(v_seg)))
        if len(v_lo_list) >= 2:
            v_lo = float(np.median(v_lo_list))
            v_hi = float(np.median(v_hi_list))
            if v_hi - v_lo >= 0.05:
                v_grid = np.linspace(v_lo, v_hi, grid_n)
                qf_refs, mf_refs = [], []
                for tr in ref_trs:
                    res = dfld.eval_qv_with_stability(tr, q_star, ph, v_grid)
                    qf_refs.append(res["q_filt"]); mf_refs.append(res["m_filt"])
                min_cnt = max(2, len(ref_trs) // 2)
                ok_qf_ref = np.sum(np.stack(mf_refs, axis=0), axis=0) >= min_cnt
                if np.any(ok_qf_ref):
                    qf_ref_c = np.nanmedian(np.stack(qf_refs, axis=0)[:, ok_qf_ref], axis=0)
                    x_ref[2 + ph, ok_qf_ref] = qf_ref_c.astype(np.float32)
                    m_ref[2 + ph, ok_qf_ref] = True
                    for idx_t, k in enumerate(range(dfld.OBS_START, dfld.OBS_END)):
                        res = dfld.eval_qv_with_stability(traces[(k, ph)], q_star, ph, v_grid)
                        mk = res["m_filt"] & ok_qf_ref & np.isfinite(res["q_filt"])
                        if np.any(mk):
                            raw_rec[idx_t, 2 + ph, mk] = res["q_filt"][mk].astype(np.float32)
                            raw_mask[idx_t, 2 + ph, mk] = True

    x_obs_by_cut = np.zeros((len(CUTOFFS), 4, grid_n), dtype=np.float32)
    m_common_by_cut = np.zeros((len(CUTOFFS), 4, grid_n), dtype=bool)
    for c_i, K in enumerate(CUTOFFS):
        t_end = K - dfld.OBS_START  # 20, 40, 60, 80
        sub_val = raw_rec[:t_end]
        sub_msk = raw_mask[:t_end]
        cnt = np.sum(sub_msk, axis=0)
        ok = (cnt >= 2) & m_ref
        if np.any(ok):
            sums = np.sum(np.where(sub_msk, sub_val, 0.0), axis=0)
            x_obs_by_cut[c_i, ok] = (sums[ok] / cnt[ok]).astype(np.float32)
            m_common_by_cut[c_i, ok] = True

    return {
        "x_ref": np.where(m_ref, x_ref, 0.0).astype(np.float32),
        "m_ref": m_ref,
        "x_obs": x_obs_by_cut,
        "m_common": m_common_by_cut,
        "q_star": np.float32(q_star),
    }


def extract_split_static_cache(pack: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Extract batched [N, 4, 64] / [N, 4_cutoffs, 4, 64] static tensors for one split pack."""
    phys = pack["physical"]
    pm = pack["point_mask"]
    n = phys.shape[0]
    x_ref = np.zeros((n, 4, dfld.GRID_N), dtype=np.float32)
    m_ref = np.zeros((n, 4, dfld.GRID_N), dtype=bool)
    x_obs = np.zeros((n, len(CUTOFFS), 4, dfld.GRID_N), dtype=np.float32)
    m_common = np.zeros((n, len(CUTOFFS), 4, dfld.GRID_N), dtype=bool)
    q_stars = np.zeros((n,), dtype=np.float32)

    for i in range(n):
        res = extract_cell_static_multicutoff(phys[i], pm[i])
        x_ref[i] = res["x_ref"]
        m_ref[i] = res["m_ref"]
        x_obs[i] = res["x_obs"]
        m_common[i] = res["m_common"]
        q_stars[i] = res["q_star"]

    return {
        "x_ref": x_ref,
        "m_ref": m_ref,
        "x_obs": x_obs,
        "m_common": m_common,
        "q_star": q_stars,
    }


def calibrate_static_scales(train_cache: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """Calibrate per-channel mean/std strictly on source_train valid M_common[K=100] points."""
    x_obs = train_cache["x_obs"][:, -1]       # [N, 4, 64] at K=100
    x_ref = train_cache["x_ref"]             # [N, 4, 64]
    m_com = train_cache["m_common"][:, -1]   # [N, 4, 64]

    mu = []
    sd = []
    d_mu = []
    d_sd = []
    cnts = []
    for ch in range(4):
        mc = m_com[:, ch]
        n_ok = int(np.sum(mc))
        cnts.append(n_ok)
        if n_ok >= 10:
            vals = x_obs[:, ch][mc].astype(np.float64)
            refs = x_ref[:, ch][mc].astype(np.float64)
            mu.append(float(np.mean(vals)))
            sd.append(float(max(np.std(vals, ddof=0), 1e-4)))
            dv = vals - refs
            d_mu.append(float(np.mean(dv)))
            d_sd.append(float(max(np.std(dv, ddof=0), 1e-4)))
        else:
            mu.append(0.0); sd.append(1.0); d_mu.append(0.0); d_sd.append(1.0)
    return {
        "mu_obs": mu,
        "std_obs": sd,
        "mu_delta": d_mu,
        "std_delta": d_sd,
        "valid_counts_k100": cnts,
    }


def load_fold_pack(fold: str, role: str, *, allow_target: bool = False) -> Dict[str, np.ndarray]:
    if fold not in PHASE_B_DOMAINS:
        raise ValueError(f"Unsupported fold {fold!r}; expected {PHASE_B_DOMAINS}")
    if role not in ("train", "val", "test"):
        raise ValueError(f"Unsupported role {role!r}")
    if role == "test" and not allow_target:
        raise RuntimeError("TARGET_READ_GUARD: test.npz blocked unless allow_target=True")
    p = v4c.DATA_DIR / fold / f"{role}.npz"
    with np.load(p, allow_pickle=False) as zf:
        return {k: zf[k] for k in zf.files}


def _build_domain_split(args: Tuple[str, str]) -> Tuple[str, str, str]:
    fold, role = args
    allow_target = role == "test"
    pack = load_fold_pack(fold, role, allow_target=allow_target)
    cache = extract_split_static_cache(pack)
    out_npz = PHASE_B_CACHE / f"{fold}_{role}_static.npz"
    v4c.atomic_npz_save(out_npz, **cache)
    if role == "train":
        scales = calibrate_static_scales(cache)
        v4c.write_strict_json_atomic(PHASE_B_CACHE / f"scales_{fold}.json", scales)
    return fold, role, str(out_npz)


def build_phase_b_caches(*, include_test: bool = False) -> None:
    PHASE_B_CACHE.mkdir(parents=True, exist_ok=True)
    roles = ("train", "val", "test") if include_test else ("train", "val")
    jobs = [
        (fold, role)
        for fold in PHASE_B_DOMAINS
        for role in roles
        if not (PHASE_B_CACHE / f"{fold}_{role}_static.npz").is_file()
        or (role == "train" and not (PHASE_B_CACHE / f"scales_{fold}.json").is_file())
    ]
    if not jobs:
        print(f"All static caches already present for roles={roles}.")
        return
    with ProcessPoolExecutor(max_workers=min(6, len(jobs))) as ex:
        for fold, role, path in ex.map(_build_domain_split, jobs):
            print(f"[PhaseBData] Built {fold}/{role} -> {path}", flush=True)


def load_static_cache(fold: str, role: str) -> Dict[str, np.ndarray]:
    if role == "test":
        pass
    p = PHASE_B_CACHE / f"{fold}_{role}_static.npz"
    with np.load(p, allow_pickle=False) as zf:
        return {k: zf[k] for k in zf.files}


def load_static_scales(fold: str) -> Dict[str, Any]:
    return v4c.read(PHASE_B_CACHE / f"scales_{fold}.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-test", action="store_true", help="Only use AFTER preflight & training complete.")
    args = parser.parse_args()
    build_phase_b_caches(include_test=args.include_test)


if __name__ == "__main__":
    main()
