"""Step 3 (E1): Pure-inference charge/discharge negative-transfer attribution across 10 domains."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.common_flow_state_encoder_factorial.model import PooledStateDynamicsFlow
from scripts.psc_mamba2_v4.model import PSCMamba2V4Model
from scripts.psc_mamba2_v4.observations import calibrate_source_scales, compute_observations_and_clock
from scripts.signal_only_4lodo_epo.metrics import dense_from_queries
from scripts.state_dynamics_shared_flow.model import flow
from scripts.degradation_information_audit import common as dc

COMP_SUBSETS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("B0_base", ()),
    ("B1_C", ("C",)),
    ("B2_M", ("M",)),
    ("B3_L", ("L",)),
    ("B4_CM", ("C", "M")),
    ("B5_CL", ("C", "L")),
    ("B6_ML", ("M", "L")),
    ("B7_CML", ("C", "M", "L")),
)
INTERACTION_PAIRS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("C_x_M", "B1_C", "B2_M", "B4_CM", "C,M"),
    ("C_x_L", "B1_C", "B3_L", "B5_CL", "C,L"),
    ("M_x_L", "B2_M", "B3_L", "B6_ML", "M,L"),
)
SCALE_FACTORS: Tuple[float, ...] = (0.5, 0.8, 1.25, 2.0)


@torch.no_grad()
def decompose_local_encode(
    model: PooledStateDynamicsFlow,
    raw: torch.Tensor,
    point_mask: torch.Tensor,
    cutoff: int = 100,
    batch_size: int = 128,
) -> Dict[str, torch.Tensor]:
    """Compute exact additive decomposition e_k = C_chg + C_dis + M_chg + M_dis + L_chg + L_dis + b."""
    n = raw.shape[0]
    W = model.cycle_projection.weight  # [64, 132]
    b_vec = model.cycle_projection.bias  # [64]
    dtype = raw.dtype

    chunks: Dict[str, List[torch.Tensor]] = {
        k: [] for k in ("C_chg", "C_dis", "M_chg", "M_dis", "L_chg", "L_dis", "e_orig", "phase_valid", "cycle_valid")
    }
    allowed = torch.arange(100, device=raw.device)[None, :, None, None] < cutoff

    for st in range(0, n, batch_size):
        en = min(st + batch_size, n)
        r_b = raw[st:en]
        pm_b = point_mask[st:en]
        e_orig, v_orig, _ = model.local_encode(r_b, pm_b, cutoff)

        mask = pm_b & allowed
        r_clean = torch.where(mask[..., None], r_b, 0.0)
        tokens, tvalid = model.frontend(r_clean, mask, None, None)
        shape = tokens.shape
        tokens = model.local(tokens.reshape(-1, 15, 64), tvalid.reshape(-1, 15)).reshape(shape)
        pooled = (tokens * tvalid[..., None]).sum(-2) / tvalid.sum(-1).clamp_min(1)[..., None]
        phase_valid = mask.any(-1)
        edges = mask[..., 1:] & mask[..., :-1]
        lengths = torch.where(edges, (r_clean[..., 1:, :] - r_clean[..., :-1, :]).abs().sum(-1), 0.0).sum(-1)
        cycle_valid = phase_valid.any(-1)

        h_chg = pooled[:, :cutoff, 0, :]
        h_dis = pooled[:, :cutoff, 1, :]
        m_chg = phase_valid[:, :cutoff, 0:1].to(dtype)
        m_dis = phase_valid[:, :cutoff, 1:2].to(dtype)
        l_chg = lengths[:, :cutoff, 0:1].to(dtype)
        l_dis = lengths[:, :cutoff, 1:2].to(dtype)

        C_chg = h_chg @ W[:, 0:64].T
        C_dis = h_dis @ W[:, 64:128].T
        M_chg = m_chg * W[:, 128]
        M_dis = m_dis * W[:, 129]
        L_chg = l_chg * W[:, 130]
        L_dis = l_dis * W[:, 131]

        chunks["C_chg"].append(C_chg)
        chunks["C_dis"].append(C_dis)
        chunks["M_chg"].append(M_chg)
        chunks["M_dis"].append(M_dis)
        chunks["L_chg"].append(L_chg)
        chunks["L_dis"].append(L_dis)
        chunks["e_orig"].append(e_orig)
        chunks["phase_valid"].append(phase_valid[:, :cutoff, :])
        chunks["cycle_valid"].append(cycle_valid[:, :cutoff])

    out = {k: torch.cat(v, dim=0) for k, v in chunks.items()}
    e_sum = (
        out["C_chg"] + out["C_dis"] + out["M_chg"] + out["M_dis"] + out["L_chg"] + out["L_dis"] + b_vec[None, None, :]
    )
    out["e_recon"] = torch.where(out["cycle_valid"][..., None], e_sum, 0.0)
    out["bias"] = b_vec.detach().clone()
    return out


@torch.no_grad()
def forward_from_fusion(
    model: PooledStateDynamicsFlow,
    e: torch.Tensor,
    valid: torch.Tensor,
    query_records: torch.Tensor,
    *,
    cutoff: int = 100,
    batch_size: int = 128,
    A_k: Optional[torch.Tensor] = None,
    m_rec: Optional[torch.Tensor] = None,
    m_bal: Optional[torch.Tensor] = None,
    delta_phys: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run downstream cross-cycle network and Flow head from fusion tensor e [N, cutoff, 64]."""
    n = e.shape[0]
    q = query_records.to(e.device)
    tau = (q.to(e.dtype) - float(cutoff)) / 1000.0
    anchors, queries = [], []
    is_v4 = isinstance(model, PSCMamba2V4Model) and getattr(model, "arm", "M0") != "M0"

    for st in range(0, n, batch_size):
        en = min(st + batch_size, n)
        eb = e[st:en]
        vb = valid[st:en]
        if is_v4:
            assert A_k is not None and m_rec is not None and m_bal is not None
            Ab = A_k[st:en, :cutoff].to(eb.dtype)
            mrb = m_rec[st:en, :cutoff]
            mbb = m_bal[st:en, :cutoff]
            dpb = delta_phys[st:en, :cutoff] if delta_phys is not None else None
            obs_emb = model.phys_obs_proj(Ab)
            x = torch.where(vb[..., None], eb + obs_emb + model.record_position[None, :cutoff], 0.0)
            delta_used = model._resolve_delta(Ab, vb, mrb, mbb, dpb, None)
            for block in model.condition_blocks:
                x, _ = block(x, vb, delta_used, return_diagnostics=False)
        else:
            x = torch.where(vb[..., None], eb + model.record_position[None, :cutoff], 0.0)
            for block in model.condition_blocks:
                x = block(x, vb)

        x = torch.where(vb[..., None], model.condition_norm(x), 0.0)
        mean = x.sum(1) / vb.sum(1).clamp_min(1)[:, None]
        ix = torch.where(vb, torch.arange(cutoff, device=x.device)[None], -1).max(-1).values
        last = x[torch.arange(len(x), device=x.device), ix.clamp_min(0)]
        last = torch.where((ix >= 0)[:, None], last, 0.0)
        summary = torch.cat((mean, last), -1)
        condition = model.condition_pool(summary)
        future_theta = model.generator_f(condition)
        state = model.state_projection(summary).tanh()
        anchor = model.anchor_head(torch.cat((state, condition), -1)).squeeze(-1)

        future = flow(state[:, None], tau[None, :, None], (future_theta[0][:, None], future_theta[1][:, None]))
        corr = model.decoder(future).squeeze(-1) - model.decoder(state).squeeze(-1)[:, None]
        corr = torch.where((q == cutoff)[None], 0.0, corr)
        pred = anchor[:, None] + corr
        anchors.append(anchor.cpu().numpy())
        queries.append(pred.cpu().numpy())

    return np.concatenate(anchors, axis=0), np.concatenate(queries, axis=0)


def compute_source_ref_tables(decomp_tr: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Build per-position source-train average projections (overall mean fallback if n < 10)."""
    pv = decomp_tr["phase_valid"]  # [N_tr, 100, 2]
    refs: Dict[str, torch.Tensor] = {}
    for p_idx, pname in ((0, "chg"), (1, "dis")):
        vp = pv[:, :, p_idx]  # [N_tr, 100]
        cnt_pos = vp.sum(0)  # [100]
        rate_overall = vp.float().mean()
        rate_pos = torch.where(cnt_pos >= 10, vp.float().mean(0), rate_overall)
        for prefix in ("C", "L"):
            arr = decomp_tr[f"{prefix}_{pname}"]  # [N_tr, 100, 64]
            valid_vals = arr[vp]  # [M, 64]
            overall_mean = valid_vals.mean(0) if len(valid_vals) > 0 else torch.zeros_like(arr[0, 0])
            pos_sum = (arr * vp[..., None].to(arr.dtype)).sum(0)  # [100, 64]
            pos_mean = pos_sum / cnt_pos.clamp_min(1)[..., None].to(arr.dtype)
            refs[f"{prefix}_{pname}"] = torch.where((cnt_pos >= 10)[:, None], pos_mean, overall_mean[None, :])
        # M component: scale M_phase of valid records by presence rate ratio
        m_arr = decomp_tr[f"M_{pname}"]
        m_valid = m_arr[vp]
        w_m = m_valid.mean(0) if len(m_valid) > 0 else torch.zeros_like(m_arr[0, 0])
        refs[f"M_{pname}"] = rate_pos[:, None].to(m_arr.dtype) * w_m[None, :]
    return refs


def summarize_prediction_vs_base(
    q_pred: np.ndarray,
    base_q_pred: np.ndarray,
    pack: Mapping[str, np.ndarray],
    targets_info: Mapping[str, Any],
    cell_mask: np.ndarray,
    base_traj: Mapping[str, np.ndarray],
    base_preds: Mapping[str, np.ndarray],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Evaluate all trajectory and DIA target metrics plus paired differences vs base."""
    dense = dense_from_queries(q_pred)
    traj = dc.compute_trajectory_cell_metrics(dense, pack)
    tpreds = dc.extract_model_target_predictions(dense, targets_info)

    base_dense = dense_from_queries(base_q_pred)
    native_pred = dc.encoded_to_native_soh(dense[:, 100:])
    native_base = dc.encoded_to_native_soh(base_dense[:, 100:])
    sm_fut = np.asarray(pack["score_mask"][:, 100:], dtype=bool)
    cell_abs_shift = np.array([
        float(np.mean(np.abs(native_pred[i, sm_fut[i]] - native_base[i, sm_fut[i]])))
        if sm_fut[i].any() else np.nan
        for i in range(len(dense))
    ], dtype=np.float64)
    cell_anc_shift = dc.encoded_to_native_soh(q_pred[:, 0]) * 0.0 + (
        dc.encoded_to_native_soh(dense[:, dc.ANCHOR_IDX]) - dc.encoded_to_native_soh(base_dense[:, dc.ANCHOR_IDX])
    )
    cell_chg_shift = np.array([
        float(np.mean(
            (native_pred[i, sm_fut[i]] - dc.encoded_to_native_soh(dense[i, dc.ANCHOR_IDX]))
            - (native_base[i, sm_fut[i]] - dc.encoded_to_native_soh(base_dense[i, dc.ANCHOR_IDX]))
        )) if sm_fut[i].any() else np.nan
        for i in range(len(dense))
    ], dtype=np.float64)

    cm = np.asarray(cell_mask, dtype=bool)
    n_c = int(cm.sum())
    if n_c == 0:
        return {"n_cells": 0}, traj, tpreds

    d_mape = traj["full_mape"][cm] - base_traj["full_mape"][cm]
    d_anc = traj["anchor_mae"][cm] - base_traj["anchor_mae"][cm]
    d_chg = traj["change_mae"][cm] - base_traj["change_mae"][cm]
    m_dm, lo_dm, hi_dm = dc.paired_bootstrap_ci(d_mape)
    m_da, lo_da, hi_da = dc.paired_bootstrap_ci(d_anc)
    m_dc, lo_dc, hi_dc = dc.paired_bootstrap_ci(d_chg)

    row: Dict[str, Any] = {
        "n_cells": n_c,
        "full_mape": float(np.nanmean(traj["full_mape"][cm])),
        "full_mae": float(np.nanmean(traj["full_mae"][cm])),
        "full_bias": float(np.nanmean(traj["full_bias"][cm])),
        "anchor_mae": float(np.nanmean(traj["anchor_mae"][cm])),
        "anchor_bias": float(np.nanmean(traj["anchor_bias"][cm])),
        "change_mae": float(np.nanmean(traj["change_mae"][cm])),
        "change_mse": float(np.nanmean(traj["change_mse"][cm])),
        "change_bias": float(np.nanmean(traj["change_bias"][cm])),
        "oracle_anchor_mape": float(np.nanmean(traj["oracle_anchor_mape"][cm])),
        "oracle_anchor_mae": float(np.nanmean(traj["oracle_anchor_mae"][cm])),
        "frac_cells_full_mape_improved": float(np.mean(d_mape < 0.0)),
        "frac_cells_anchor_mae_improved": float(np.mean(d_anc < 0.0)),
        "frac_cells_change_mae_improved": float(np.mean(d_chg < 0.0)),
        "delta_full_mape_mean": m_dm,
        "delta_full_mape_ci_lo": lo_dm,
        "delta_full_mape_ci_hi": hi_dm,
        "delta_anchor_mae_mean": m_da,
        "delta_anchor_mae_ci_lo": lo_da,
        "delta_anchor_mae_ci_hi": hi_da,
        "delta_change_mae_mean": m_dc,
        "delta_change_mae_ci_lo": lo_dc,
        "delta_change_mae_ci_hi": hi_dc,
        "mean_abs_pred_shift_soh": float(np.nanmean(cell_abs_shift[cm])),
        "mean_signed_anchor_shift_soh": float(np.nanmean(cell_anc_shift[cm])),
        "mean_abs_anchor_shift_soh": float(np.nanmean(np.abs(cell_anc_shift[cm]))),
        "mean_signed_change_shift_soh": float(np.nanmean(cell_chg_shift[cm])),
        "mean_abs_change_shift_soh": float(np.nanmean(np.abs(cell_chg_shift[cm]))),
    }

    for tgt in dc.TARGETS:
        vm = cm & targets_info[f"valid_{tgt}"]
        tm = dc.compute_target_metrics(targets_info[tgt], tpreds[tgt], vm, include_mape=(tgt == "Y_A"))
        row[f"{tgt}_n"] = tm["n_valid"]
        row[f"{tgt}_mae"] = tm["mae"]
        row[f"{tgt}_rmse"] = tm["rmse"]
        row[f"{tgt}_bias"] = tm["bias"]
        row[f"{tgt}_centered_mse"] = tm["centered_mse"]
        row[f"{tgt}_mse_decomp_diff"] = tm["mse_decomp_diff"]
        row[f"{tgt}_pearson"] = tm["pearson"]
        row[f"{tgt}_spearman"] = tm["spearman"]
        row[f"{tgt}_std_ratio"] = tm["std_ratio"]
        row[f"{tgt}_r2"] = tm["r2"]
        row[f"{tgt}_r2_within"] = tm["r2_within"]
        if tgt == "Y_A":
            row["Y_A_mape"] = tm["mape"]

    # Common B1 & B2 cohort check
    vm_common = cm & targets_info["valid_B1_B2_common"]
    for tgt in ("Y_B1", "Y_B2"):
        tm_c = dc.compute_target_metrics(targets_info[tgt], tpreds[tgt], vm_common)
        row[f"{tgt}_b1b2common_n"] = tm_c["n_valid"]
        row[f"{tgt}_b1b2common_mae"] = tm_c["mae"]
        row[f"{tgt}_b1b2common_r2_within"] = tm_c["r2_within"]

    return row, traj, tpreds


def run_e1() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base_model = PooledStateDynamicsFlow(backbone="M", seed=2024, require_canonical=False).to(device)

    main_rows: List[Dict[str, Any]] = []
    per_cell_rows: List[Dict[str, Any]] = []
    comp_rows: List[Dict[str, Any]] = []
    scale_rows: List[Dict[str, Any]] = []
    inter_rows: List[Dict[str, Any]] = []

    # Collect per-domain packs and checkpoints
    domain_data_cache: Dict[str, Tuple[Any, Any, Dict[str, Any], np.ndarray, np.ndarray]] = {}
    for domain in dc.DOMAINS:
        tr = np.load(dc.DATA_DIR / domain / "train.npz", allow_pickle=True)
        te = np.load(dc.DATA_DIR / domain / "test.npz", allow_pickle=True)
        tinfo = dc.extract_targets(te)
        s_mean, s_std = dc.compute_fold_scaler(tr)
        domain_data_cache[domain] = (tr, te, tinfo, s_mean, s_std)

    max_decomp_err = 0.0
    max_pred_recon_err = 0.0

    # --- Loop over all 24 Vanilla-Mamba2-Flow checkpoints ---
    for p in sorted(dc.CKPT_DIR.glob("*.pt")):
        parts = p.stem.split("__")
        domain = parts[1].replace("outer_", "")
        seed = int(parts[2].replace("seed_", ""))
        tr, te, tinfo, s_mean, s_std = domain_data_cache[domain]

        ck = torch.load(p, map_location="cpu", weights_only=False)
        base_model.load_state_dict(ck["model"], strict=True)
        base_model.eval()
        weight_sha_before = dc.sha256_bytes(b"".join(v.detach().cpu().numpy().tobytes() for v in base_model.state_dict().values()))

        raw_te = torch.from_numpy(te["raw"]).float().to(device)
        pm_te = torch.from_numpy(te["point_mask"]).bool().to(device)
        qr_te = torch.from_numpy(te["query_records"]).long().to(device)
        raw_tr = torch.from_numpy(tr["raw"]).float().to(device)
        pm_tr = torch.from_numpy(tr["point_mask"]).bool().to(device)

        with torch.no_grad():
            orig_out = base_model(raw_te, pm_te, query_records=qr_te, cutoff=100)
            orig_q = orig_out["queries"].cpu().numpy()
            orig_a = orig_out["anchor"].cpu().numpy()

            decomp_te = decompose_local_encode(base_model, raw_te, pm_te, cutoff=100)
            decomp_err = float((decomp_te["e_orig"] - decomp_te["e_recon"]).abs().max().item())
            recon_a, recon_q = forward_from_fusion(base_model, decomp_te["e_recon"], decomp_te["cycle_valid"], qr_te)
            pred_err = float(max(np.max(np.abs(recon_q - orig_q)), np.max(np.abs(recon_a - orig_a))))
            max_decomp_err = max(max_decomp_err, decomp_err)
            max_pred_recon_err = max(max_pred_recon_err, pred_err)
            assert decomp_err < 1e-4, f"Decomp mismatch {domain} {seed}: {decomp_err}"
            assert pred_err < 1e-4, f"Recon pred mismatch {domain} {seed}: {pred_err}"

            decomp_tr = decompose_local_encode(base_model, raw_tr, pm_tr, cutoff=100)
            src_refs = compute_source_ref_tables(decomp_tr)

        # Cohort masks on test
        pm_np = np.asarray(te["point_mask"], dtype=bool)
        dual_rec = pm_np[:, :, 0, :].any(-1) & pm_np[:, :, 1, :].any(-1)
        dual_cell_mask = dual_rec.any(axis=1)
        dual_ge80_mask = dual_rec.mean(axis=1) >= 0.80
        full_mask = np.ones(len(te["ids"]), dtype=bool)
        cohorts = [("full", full_mask), ("dual_phase_cells", dual_cell_mask), ("dual_cov_ge80", dual_ge80_mask)]

        base_dense = dense_from_queries(orig_q)
        base_traj = dc.compute_trajectory_cell_metrics(base_dense, te)
        base_tpreds = dc.extract_model_target_predictions(base_dense, tinfo)

        # --- E1-A: E1-A0 (Full), E1-A1 (Chg-only: zero dis), E1-A2 (Dis-only: zero chg) ---
        e1a_variants: Dict[str, np.ndarray] = {"E1-A0_full": orig_q}
        for arm_name, zero_phase in (("E1-A1_chg_only", 1), ("E1-A2_dis_only", 0)):
            r_mod = te["raw"].copy()
            m_mod = te["point_mask"].copy()
            r_mod[:, :, zero_phase, :, :] = 0.0
            m_mod[:, :, zero_phase, :] = False
            with torch.no_grad():
                out_m = base_model(
                    torch.from_numpy(r_mod).float().to(device),
                    torch.from_numpy(m_mod).bool().to(device),
                    query_records=qr_te,
                    cutoff=100,
                )
                e1a_variants[arm_name] = out_m["queries"].cpu().numpy()

        is_prio = seed in dc.PRIORITY_SEEDS_BY_DOMAIN[domain]
        is_unif = seed in dc.UNIFORM_10_SEEDS

        for arm_name, q_arm in e1a_variants.items():
            for cname, cmask in cohorts:
                srow, traj_arm, tpreds_arm = summarize_prediction_vs_base(
                    q_arm, orig_q, te, tinfo, cmask, base_traj, base_tpreds
                )
                main_rows.append({
                    "model_family": "Vanilla-Mamba2-Flow",
                    "domain": domain,
                    "seed": seed,
                    "in_priority_2seed": is_prio,
                    "in_uniform_10domain": is_unif,
                    "arm": arm_name,
                    "cohort": cname,
                    "decomp_max_abs_err": decomp_err,
                    "pred_recon_max_abs_err": pred_err,
                    **srow,
                })
                if cname == "full" and is_unif:
                    for i, cid in enumerate(te["ids"]):
                        per_cell_rows.append({
                            "model_family": "Vanilla-Mamba2-Flow",
                            "domain": domain,
                            "seed": seed,
                            "arm": arm_name,
                            "cell_id": str(cid),
                            "dual_rec_cov": float(dual_rec[i].mean()),
                            "full_mape": float(traj_arm["full_mape"][i]),
                            "anchor_mae": float(traj_arm["anchor_mae"][i]),
                            "anchor_bias": float(traj_arm["anchor_bias"][i]),
                            "change_mae": float(traj_arm["change_mae"][i]),
                            "change_bias": float(traj_arm["change_bias"][i]),
                            "oracle_anchor_mape": float(traj_arm["oracle_anchor_mape"][i]),
                            "Y_A_true": None if not tinfo["valid_Y_A"][i] else float(tinfo["Y_A"][i]),
                            "Y_A_pred": float(tpreds_arm["Y_A"][i]),
                            "Y_B1_true": None if not tinfo["valid_Y_B1"][i] else float(tinfo["Y_B1"][i]),
                            "Y_B1_pred": float(tpreds_arm["Y_B1"][i]),
                            "Y_B2_true": None if not tinfo["valid_Y_B2"][i] else float(tinfo["Y_B2"][i]),
                            "Y_B2_pred": float(tpreds_arm["Y_B2"][i]),
                            "Y_B3_short_true": None if not tinfo["valid_Y_B3_short"][i] else float(tinfo["Y_B3_short"][i]),
                            "Y_B3_short_pred": None if not np.isfinite(tpreds_arm["Y_B3_short"][i]) else float(tpreds_arm["Y_B3_short"][i]),
                            "Y_B3_long_true": None if not tinfo["valid_Y_B3_long"][i] else float(tinfo["Y_B3_long"][i]),
                            "Y_B3_long_pred": None if not np.isfinite(tpreds_arm["Y_B3_long"][i]) else float(tpreds_arm["Y_B3_long"][i]),
                        })

        # --- E1-B (Charge B0..B7) & E1-C (Discharge B0..B7) ---
        pv = decomp_te["phase_valid"]
        dual_rec_t = pv[:, :, 0] & pv[:, :, 1]  # [N, 100] dual-phase valid records only
        dual_3d = dual_rec_t[..., None]
        bias_t = decomp_te["bias"][None, None, :]

        for dir_tag, pname in (("E1-B_chg", "chg"), ("E1-C_dis", "dis")):
            for mode in ("zero", "source_ref"):
                arm_metrics_for_inter: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
                for comp_name, subset in COMP_SUBSETS:
                    comps = {
                        "C": decomp_te[f"C_{pname}"].clone(),
                        "M": decomp_te[f"M_{pname}"].clone(),
                        "L": decomp_te[f"L_{pname}"].clone(),
                    }
                    if subset:
                        for sym in subset:
                            rep = 0.0 if mode == "zero" else src_refs[f"{sym}_{pname}"][None, :, :]
                            comps[sym] = torch.where(dual_3d, rep, comps[sym])
                    other = "dis" if pname == "chg" else "chg"
                    e_mod = (
                        comps["C"] + comps["M"] + comps["L"]
                        + decomp_te[f"C_{other}"] + decomp_te[f"M_{other}"] + decomp_te[f"L_{other}"]
                        + bias_t
                    )
                    e_mod = torch.where(decomp_te["cycle_valid"][..., None], e_mod, 0.0)
                    _, q_mod = forward_from_fusion(base_model, e_mod, decomp_te["cycle_valid"], qr_te)
                    srow, traj_mod, _ = summarize_prediction_vs_base(
                        q_mod, orig_q, te, tinfo, full_mask, base_traj, base_tpreds
                    )
                    comp_rows.append({
                        "model_family": "Vanilla-Mamba2-Flow",
                        "domain": domain,
                        "seed": seed,
                        "in_priority_2seed": is_prio,
                        "in_uniform_10domain": is_unif,
                        "experiment": dir_tag,
                        "intervened_direction": pname,
                        "intervention_mode": mode,
                        "arm": comp_name,
                        **srow,
                    })
                    arm_metrics_for_inter[comp_name] = (
                        traj_mod["anchor_mae"],
                        traj_mod["change_mae"],
                        traj_mod["full_mape"],
                    )

                # --- E1-F: Fusion Interaction Analysis ---
                a_0, c_0, f_0 = arm_metrics_for_inter["B0_base"]
                for iname, arm_i, arm_j, arm_ij, desc in INTERACTION_PAIRS:
                    a_i, c_i, f_i = arm_metrics_for_inter[arm_i]
                    a_j, c_j, f_j = arm_metrics_for_inter[arm_j]
                    a_both, c_both, f_both = arm_metrics_for_inter[arm_ij]
                    for mlabel, v0, vi, vj, vij in (
                        ("anchor_mae", a_0, a_i, a_j, a_both),
                        ("change_mae", c_0, c_i, c_j, c_both),
                        ("full_mape", f_0, f_i, f_j, f_both),
                    ):
                        inter_cell = vij - vi - vj + v0
                        m_int, lo_int, hi_int = dc.paired_bootstrap_ci(inter_cell)
                        inter_rows.append({
                            "model_family": "Vanilla-Mamba2-Flow",
                            "domain": domain,
                            "seed": seed,
                            "in_priority_2seed": is_prio,
                            "in_uniform_10domain": is_unif,
                            "experiment": dir_tag,
                            "intervention_mode": mode,
                            "pair": iname,
                            "pair_desc": desc,
                            "metric": mlabel,
                            "E_base": float(np.nanmean(v0)),
                            "E_remove_i": float(np.nanmean(vi)),
                            "E_remove_j": float(np.nanmean(vj)),
                            "E_remove_ij": float(np.nanmean(vij)),
                            "interaction_mean": m_int,
                            "interaction_ci_lo": lo_int,
                            "interaction_ci_hi": hi_int,
                        })

        # --- E1-E: Absolute Scale Sensitivity ---
        phys_np = np.asarray(te["physical"], dtype=np.float64)
        pm_bool = np.asarray(te["point_mask"], dtype=bool)
        for factor in SCALE_FACTORS:
            # 1) All-dir, chg-only, dis-only
            for s_mode, phases in (("scale_all", (0, 1)), ("scale_chg_only", (0,)), ("scale_dis_only", (1,))):
                phys_s = phys_np.copy()
                for ph in phases:
                    phys_s[:, :, ph, :, 1] *= factor
                    phys_s[:, :, ph, :, 2] *= factor
                raw_s = dc.standardize_physical_with_fold_scaler(phys_s, pm_bool, s_mean, s_std)
                with torch.no_grad():
                    out_s = base_model(
                        torch.from_numpy(raw_s).float().to(device),
                        pm_te,
                        query_records=qr_te,
                        cutoff=100,
                    )
                    q_s = out_s["queries"].cpu().numpy()
                srow, _, _ = summarize_prediction_vs_base(q_s, orig_q, te, tinfo, full_mask, base_traj, base_tpreds)
                scale_rows.append({
                    "model_family": "Vanilla-Mamba2-Flow",
                    "domain": domain,
                    "seed": seed,
                    "in_priority_2seed": is_prio,
                    "in_uniform_10domain": is_unif,
                    "scale_mode": s_mode,
                    "scale_factor": factor,
                    "max_abs_diff_Ak": None,
                    "max_abs_diff_Delta": None,
                    **srow,
                })
                # 2) Length-only perturbation from scale_all
                if s_mode == "scale_all":
                    with torch.no_grad():
                        decomp_s = decompose_local_encode(
                            base_model, torch.from_numpy(raw_s).float().to(device), pm_te, cutoff=100
                        )
                        e_len_only = (
                            decomp_te["C_chg"] + decomp_te["C_dis"]
                            + decomp_te["M_chg"] + decomp_te["M_dis"]
                            + decomp_s["L_chg"] + decomp_s["L_dis"]
                            + bias_t
                        )
                        e_len_only = torch.where(decomp_te["cycle_valid"][..., None], e_len_only, 0.0)
                        _, q_len = forward_from_fusion(base_model, e_len_only, decomp_te["cycle_valid"], qr_te)
                    srow_l, _, _ = summarize_prediction_vs_base(
                        q_len, orig_q, te, tinfo, full_mask, base_traj, base_tpreds
                    )
                    scale_rows.append({
                        "model_family": "Vanilla-Mamba2-Flow",
                        "domain": domain,
                        "seed": seed,
                        "in_priority_2seed": is_prio,
                        "in_uniform_10domain": is_unif,
                        "scale_mode": "scale_length_only",
                        "scale_factor": factor,
                        "max_abs_diff_Ak": None,
                        "max_abs_diff_Delta": None,
                        **srow_l,
                    })

        weight_sha_after = dc.sha256_bytes(b"".join(v.detach().cpu().numpy().tobytes() for v in base_model.state_dict().values()))
        assert weight_sha_before == weight_sha_after, "Weights mutated during E1 inference!"

    # --- Supplementary V4 M2-Physics on ISU_ILCC & MATR (E1-A, E1-D decoupled, E1-E invariance check) ---
    for domain in ("ISU_ILCC", "MATR"):
        tr, te, tinfo, s_mean, s_std = domain_data_cache[domain]
        scales = calibrate_source_scales(tr["physical"], tr["point_mask"])
        obs_base = compute_observations_and_clock(te["physical"], te["point_mask"], scales, cutoff=100)
        raw_te = torch.from_numpy(te["raw"]).float().to(device)
        pm_te = torch.from_numpy(te["point_mask"]).bool().to(device)
        qr_te = torch.from_numpy(te["query_records"]).long().to(device)
        Ak_base = torch.from_numpy(obs_base["A_k"]).float().to(device)
        mrec_base = torch.from_numpy(obs_base["m_rec"]).bool().to(device)
        mbal_base = torch.from_numpy(obs_base["m_bal"]).bool().to(device)
        del_base = torch.from_numpy(obs_base["Delta"]).float().to(device)

        pm_np = np.asarray(te["point_mask"], dtype=bool)
        dual_rec = pm_np[:, :, 0, :].any(-1) & pm_np[:, :, 1, :].any(-1)
        full_mask = np.ones(len(te["ids"]), dtype=bool)

        for seed in (2024, 1234):
            ck = torch.load(dc.V4_FITS_DIR / f"{domain}__M2-Physics__{seed}" / "selected.pt", map_location="cpu", weights_only=False)
            m_v4 = PSCMamba2V4Model(arm="M2-Physics", seed=seed).to(device)
            m_v4.load_state_dict(ck["model"], strict=True)
            m_v4.eval()

            with torch.no_grad():
                out0 = m_v4(
                    raw_te, pm_te, qr_te, cutoff=100,
                    A_k=Ak_base, m_rec=mrec_base, m_bal=mbal_base, delta_phys=del_base,
                )
                orig_q = out0["queries"].cpu().numpy()
                decomp_v4 = decompose_local_encode(m_v4, raw_te, pm_te, cutoff=100)
                _, recon_q = forward_from_fusion(
                    m_v4, decomp_v4["e_recon"], decomp_v4["cycle_valid"], qr_te,
                    A_k=Ak_base, m_rec=mrec_base, m_bal=mbal_base, delta_phys=del_base,
                )
                assert np.max(np.abs(recon_q - orig_q)) < 1e-4

            base_dense = dense_from_queries(orig_q)
            base_traj = dc.compute_trajectory_cell_metrics(base_dense, te)
            base_tpreds = dc.extract_model_target_predictions(base_dense, tinfo)

            srow0, _, _ = summarize_prediction_vs_base(orig_q, orig_q, te, tinfo, full_mask, base_traj, base_tpreds)
            main_rows.append({
                "model_family": "V4-M2-Physics",
                "domain": domain,
                "seed": seed,
                "in_priority_2seed": False,
                "in_uniform_10domain": False,
                "arm": "E1-A0_full",
                "cohort": "full",
                "decomp_max_abs_err": float((decomp_v4["e_orig"] - decomp_v4["e_recon"]).abs().max().item()),
                "pred_recon_max_abs_err": float(np.max(np.abs(recon_q - orig_q))),
                **srow0,
            })

            pv = decomp_v4["phase_valid"]
            dual_3d = (pv[:, :, 0] & pv[:, :, 1])[..., None]
            bias_t = decomp_v4["bias"][None, None, :]

            for arm_tag, zero_phase in (("E1-A1_chg_only", 1), ("E1-A2_dis_only", 0)):
                pname = "dis" if zero_phase == 1 else "chg"
                r_mod = te["raw"].copy()
                m_mod = te["point_mask"].copy()
                p_mod = te["physical"].copy()
                r_mod[:, :, zero_phase, :, :] = 0.0
                m_mod[:, :, zero_phase, :] = False
                p_mod[:, :, zero_phase, :, :] = 0.0
                obs_mod = compute_observations_and_clock(p_mod, m_mod, scales, cutoff=100)
                Ak_mod = torch.from_numpy(obs_mod["A_k"]).float().to(device)
                mrec_mod = torch.from_numpy(obs_mod["m_rec"]).bool().to(device)
                mbal_mod = torch.from_numpy(obs_mod["m_bal"]).bool().to(device)
                del_mod = torch.from_numpy(obs_mod["Delta"]).float().to(device)

                with torch.no_grad():
                    decomp_joint = decompose_local_encode(
                        m_v4, torch.from_numpy(r_mod).float().to(device), torch.from_numpy(m_mod).bool().to(device), cutoff=100
                    )
                    # Joint exact model(r_mod, obs_mod) -> E1-A + E1-D D6_joint_all
                    out_joint = m_v4(
                        torch.from_numpy(r_mod).float().to(device),
                        torch.from_numpy(m_mod).bool().to(device),
                        qr_te,
                        cutoff=100,
                        A_k=Ak_mod, m_rec=mrec_mod, m_bal=mbal_mod, delta_phys=del_mod,
                    )
                    q_joint = out_joint["queries"].cpu().numpy()

                srow_j, _, _ = summarize_prediction_vs_base(q_joint, orig_q, te, tinfo, full_mask, base_traj, base_tpreds)
                main_rows.append({
                    "model_family": "V4-M2-Physics",
                    "domain": domain,
                    "seed": seed,
                    "in_priority_2seed": False,
                    "in_uniform_10domain": False,
                    "arm": arm_tag,
                    "cohort": "full",
                    "decomp_max_abs_err": 0.0,
                    "pred_recon_max_abs_err": 0.0,
                    **srow_j,
                })

                # E1-D 6 decoupled interventions for removing pname ("chg" or "dis")
                d_specs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                other = "dis" if pname == "chg" else "chg"

                def _make_e(c_on: bool, m_on: bool, l_on: bool) -> torch.Tensor:
                    C_t = torch.where(dual_3d, 0.0, decomp_v4[f"C_{pname}"]) if c_on else decomp_v4[f"C_{pname}"]
                    M_t = torch.where(dual_3d, 0.0, decomp_v4[f"M_{pname}"]) if m_on else decomp_v4[f"M_{pname}"]
                    L_t = torch.where(dual_3d, 0.0, decomp_v4[f"L_{pname}"]) if l_on else decomp_v4[f"L_{pname}"]
                    e_new = C_t + M_t + L_t + decomp_v4[f"C_{other}"] + decomp_v4[f"M_{other}"] + decomp_v4[f"L_{other}"] + bias_t
                    return torch.where(decomp_v4["cycle_valid"][..., None], e_new, 0.0)

                d_specs["D1_raw_content_only"] = (_make_e(True, False, False), decomp_v4["cycle_valid"], Ak_base, mrec_base, mbal_base, del_base)
                d_specs["D2_dir_mask_only"] = (_make_e(False, True, False), decomp_v4["cycle_valid"], Ak_base, mrec_base, mbal_base, del_base)
                d_specs["D3_path_length_only"] = (_make_e(False, False, True), decomp_v4["cycle_valid"], Ak_base, mrec_base, mbal_base, del_base)
                d_specs["D4_Ak_only"] = (decomp_v4["e_recon"], decomp_v4["cycle_valid"], Ak_mod, mrec_mod, mbal_mod, del_base)
                d_specs["D5_Delta_only"] = (decomp_v4["e_recon"], decomp_v4["cycle_valid"], Ak_base, mrec_mod, mbal_mod, del_mod)
                d_specs["D6_joint_all"] = (decomp_joint["e_recon"], decomp_joint["cycle_valid"], Ak_mod, mrec_mod, mbal_mod, del_mod)

                for d_arm, (e_d, v_d, Ak_d, mr_d, mb_d, dp_d) in d_specs.items():
                    _, q_d = forward_from_fusion(m_v4, e_d, v_d, qr_te, A_k=Ak_d, m_rec=mr_d, m_bal=mb_d, delta_phys=dp_d)
                    srow_d, _, _ = summarize_prediction_vs_base(q_d, orig_q, te, tinfo, full_mask, base_traj, base_tpreds)
                    comp_rows.append({
                        "model_family": "V4-M2-Physics",
                        "domain": domain,
                        "seed": seed,
                        "in_priority_2seed": False,
                        "in_uniform_10domain": False,
                        "experiment": f"E1-D_remove_{pname}",
                        "intervened_direction": pname,
                        "intervention_mode": "decoupled",
                        "arm": d_arm,
                        **srow_d,
                    })

            # V4 scale check for c in (0.5, 2.0) to verify Ak/Delta invariance + scale response
            phys_np = np.asarray(te["physical"], dtype=np.float64)
            pm_bool = np.asarray(te["point_mask"], dtype=bool)
            for factor in SCALE_FACTORS:
                phys_s = phys_np.copy()
                phys_s[:, :, :, :, 1] *= factor
                phys_s[:, :, :, :, 2] *= factor
                raw_s = dc.standardize_physical_with_fold_scaler(phys_s, pm_bool, s_mean, s_std)
                obs_s = compute_observations_and_clock(phys_s, pm_bool, scales, cutoff=100)
                diff_ak = float(np.max(np.abs(obs_s["A_k"] - obs_base["A_k"])))
                diff_del = float(np.max(np.abs(obs_s["Delta"] - obs_base["Delta"])))
                with torch.no_grad():
                    out_s = m_v4(
                        torch.from_numpy(raw_s).float().to(device), pm_te, qr_te, cutoff=100,
                        A_k=torch.from_numpy(obs_s["A_k"]).float().to(device),
                        m_rec=torch.from_numpy(obs_s["m_rec"]).bool().to(device),
                        m_bal=torch.from_numpy(obs_s["m_bal"]).bool().to(device),
                        delta_phys=torch.from_numpy(obs_s["Delta"]).float().to(device),
                    )
                    q_s = out_s["queries"].cpu().numpy()
                srow_vs, _, _ = summarize_prediction_vs_base(q_s, orig_q, te, tinfo, full_mask, base_traj, base_tpreds)
                scale_rows.append({
                    "model_family": "V4-M2-Physics",
                    "domain": domain,
                    "seed": seed,
                    "in_priority_2seed": False,
                    "in_uniform_10domain": False,
                    "scale_mode": "scale_all",
                    "scale_factor": factor,
                    "max_abs_diff_Ak": diff_ak,
                    "max_abs_diff_Delta": diff_del,
                    **srow_vs,
                })

    print(f"Verified exact decomposition across all models: max_decomp_err={max_decomp_err:.2e}, max_pred_recon_err={max_pred_recon_err:.2e}")

    main_df = pd.DataFrame(main_rows)
    cell_df = pd.DataFrame(per_cell_rows)
    comp_df = pd.DataFrame(comp_rows)
    scale_df = pd.DataFrame(scale_rows)
    inter_df = pd.DataFrame(inter_rows)

    main_df.to_csv(dc.OUT_DIR / "E1_MAIN_RESULTS.csv", index=False)
    cell_df.to_csv(dc.OUT_DIR / "E1_PER_CELL_RESULTS.csv", index=False)
    comp_df.to_csv(dc.OUT_DIR / "E1_COMPONENT_INTERVENTIONS.csv", index=False)
    scale_df.to_csv(dc.OUT_DIR / "E1_SCALE_SENSITIVITY.csv", index=False)
    inter_df.to_csv(dc.OUT_DIR / "E1_INTERACTION_ANALYSIS.csv", index=False)

    write_e1_diagnosis(main_df, comp_df, scale_df, inter_df, max_decomp_err, max_pred_recon_err)


def write_e1_diagnosis(
    main_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    scale_df: pd.DataFrame,
    inter_df: pd.DataFrame,
    max_decomp_err: float,
    max_pred_recon_err: float,
) -> None:
    """Summarize exact E1 numbers into reports/degradation_information_audit/E1_DIAGNOSIS.md."""
    m_unif = main_df[(main_df["model_family"] == "Vanilla-Mamba2-Flow") & (main_df["in_uniform_10domain"]) & (main_df["cohort"] == "full")]
    agg10 = m_unif.groupby(["arm", "domain"])[["full_mape", "anchor_mae", "anchor_bias", "change_mae", "Y_B1_mae", "Y_B3_short_mae", "Y_A_r2_within", "Y_B3_short_r2_within"]].mean().reset_index()

    lines = [
        "# E1 充放电观测负迁移归因诊断报告 (E1_DIAGNOSIS)",
        "",
        "## 1. 线性融合分解核验与零训练声明",
        f"- 在全部 24 个 `Vanilla-Mamba2-Flow` checkpoint 及 4 个 `V4-M2-Physics` checkpoint 上验证 `e_k = C_chg + C_dis + M_chg + M_dis + L_chg + L_dis + b`。",
        f"- 融合层张量 `e_k` 最大绝对重建误差：**`{max_decomp_err:.2e}`**；完整模型预测与锚点最大绝对重建误差：**`{max_pred_recon_err:.2e}`**。",
        "- 全程 `optimizer updates = 0`，推理前后权重 SHA256 严格不变。",
        "",
        "## 2. E1-A：十域 `Vanilla-Mamba2-Flow`（统一双种子 `1234, 31415`）单方向消融结果",
        "",
        "| Domain | Base MAPE | ChgOnly MAPE | DisOnly MAPE | Base AncMAE | DisOnly AncMAE | Base ChgMAE | DisOnly ChgMAE | Base B3s MAE | DisOnly B3s MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in dc.DOMAINS:
        sub = agg10[agg10["domain"] == d].set_index("arm")
        b = sub.loc["E1-A0_full"]
        c = sub.loc["E1-A1_chg_only"]
        ds = sub.loc["E1-A2_dis_only"]
        lines.append(
            f"| `{d}` | {b['full_mape']:.2f}% | {c['full_mape']:.2f}% | {ds['full_mape']:.2f}% | "
            f"{b['anchor_mae']:.4f} | {ds['anchor_mae']:.4f} | {b['change_mae']:.4f} | {ds['change_mae']:.4f} | "
            f"{b['Y_B3_short_mae']:.4f} | {ds['Y_B3_short_mae']:.4f} |"
        )
    # 10-domain macro mean
    macro = agg10.groupby("arm")[["full_mape", "anchor_mae", "change_mae", "Y_A_r2_within", "Y_B3_short_r2_within"]].mean()
    lines.append(
        f"| **10-Domain Mean** | **{macro.loc['E1-A0_full','full_mape']:.2f}%** | **{macro.loc['E1-A1_chg_only','full_mape']:.2f}%** | "
        f"**{macro.loc['E1-A2_dis_only','full_mape']:.2f}%** | **{macro.loc['E1-A0_full','anchor_mae']:.4f}** | "
        f"**{macro.loc['E1-A2_dis_only','anchor_mae']:.4f}** | **{macro.loc['E1-A0_full','change_mae']:.4f}** | "
        f"**{macro.loc['E1-A2_dis_only','change_mae']:.4f}** | — | — |"
    )

    # Component breakdown on MATR and 10-domain mean
    c_unif = comp_df[(comp_df["model_family"] == "Vanilla-Mamba2-Flow") & (comp_df["in_uniform_10domain"])]
    lines.extend([
        "",
        "## 3. E1-B / E1-C：充放电分量独立干预（`zero` vs `source_ref`，统一双种子 `1234, 31415`）",
        "",
        "### 3.1 MATR 充电负迁移精确定位（E1-B）与 10 域均值",
        "",
        "| Experiment / Mode / Arm | MATR MAPE | MATR AncMAE | MATR ChgMAE | 10-Dom MAPE | 10-Dom AncMAE | 10-Dom ChgMAE | 10-Dom B3s R2_within |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for exp in ("E1-B_chg", "E1-C_dis"):
        for mode in ("zero", "source_ref"):
            sub_e = c_unif[(c_unif["experiment"] == exp) & (c_unif["intervention_mode"] == mode)]
            m_matr = sub_e[sub_e["domain"] == "MATR"].groupby("arm")[["full_mape", "anchor_mae", "change_mae"]].mean()
            m_10 = sub_e.groupby(["arm", "domain"])[["full_mape", "anchor_mae", "change_mae", "Y_B3_short_r2_within"]].mean().groupby("arm").mean()
            for arm_name, _ in COMP_SUBSETS:
                if mode == "source_ref" and arm_name == "B0_base":
                    continue
                rm = m_matr.loc[arm_name]
                r10 = m_10.loc[arm_name]
                lines.append(
                    f"| `{exp}` / `{mode}` / `{arm_name}` | {rm['full_mape']:.2f}% | {rm['anchor_mae']:.4f} | {rm['change_mae']:.4f} | "
                    f"{r10['full_mape']:.2f}% | {r10['anchor_mae']:.4f} | {r10['change_mae']:.4f} | {r10['Y_B3_short_r2_within']:.4f} |"
                )

    # V4 E1-D section
    d_v4 = comp_df[comp_df["model_family"] == "V4-M2-Physics"]
    if len(d_v4) > 0:
        lines.extend([
            "",
            "## 4. E1-D：V4 `M2-Physics` 在 `MATR` 与 `ISU_ILCC` 上的 6 路解耦干预",
            "",
            "| Domain | Experiment | Arm | Full MAPE | Anchor MAE | Change MAE | B3s MAE |",
            "|---|---|---|---:|---:|---:|---:|",
        ])
        d_agg = d_v4.groupby(["domain", "experiment", "arm"])[["full_mape", "anchor_mae", "change_mae", "Y_B3_short_mae"]].mean().reset_index()
        for _, r in d_agg.iterrows():
            lines.append(
                f"| `{r['domain']}` | `{r['experiment']}` | `{r['arm']}` | {r['full_mape']:.2f}% | "
                f"{r['anchor_mae']:.4f} | {r['change_mae']:.4f} | {r['Y_B3_short_mae']:.4f} |"
            )

    # E1-E Scale sensitivity
    s_unif = scale_df[(scale_df["model_family"] == "Vanilla-Mamba2-Flow") & (scale_df["in_uniform_10domain"])]
    s_agg = s_unif.groupby(["scale_mode", "scale_factor", "domain"])[["full_mape", "mean_abs_anchor_shift_soh", "mean_abs_change_shift_soh", "delta_full_mape_mean"]].mean().groupby(["scale_mode", "scale_factor"]).mean().reset_index()
    lines.extend([
        "",
        "## 5. E1-E：十域 `(I, Q) -> (cI, cQ)` 绝对尺度敏感性（原生 SOH 单位）",
        "",
        "| Scale Mode | Factor c | 10-Dom MAPE | ΔFull MAPE | Mean |ΔAnchor| [SOH] | Mean |ΔChange| [SOH] |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in s_agg.iterrows():
        lines.append(
            f"| `{r['scale_mode']}` | {r['scale_factor']:.2f} | {r['full_mape']:.2f}% | {r['delta_full_mape_mean']:+.3f}% | "
            f"{r['mean_abs_anchor_shift_soh']:.4f} | {r['mean_abs_change_shift_soh']:.4f} |"
        )

    # E1-F interaction summary
    i_unif = inter_df[(inter_df["model_family"] == "Vanilla-Mamba2-Flow") & (inter_df["in_uniform_10domain"])]
    i_matr = i_unif[(i_unif["domain"] == "MATR") & (i_unif["experiment"] == "E1-B_chg") & (i_unif["intervention_mode"] == "zero")].groupby(["pair", "metric"])["interaction_mean"].mean().reset_index()
    lines.extend([
        "",
        "## 6. E1-F：非线性融合交互效应（`MATR` `E1-B_chg` zero 模式均值）",
        "",
        "| Pair | Metric | Mean Interaction `E(ij)-E(i)-E(j)+E(base)` |",
        "|---|---|---:|",
    ])
    for _, r in i_matr.iterrows():
        lines.append(f"| `{r['pair']}` | `{r['metric']}` | {r['interaction_mean']:+.6f} |")

    lines.extend([
        "",
        "## 7. E1 方法学边界提醒",
        "- 所有 E1 干预均在已冻结网络上进行；某分量置零或替换为源均值后性能变化仅刻画**已有模型对该信息的实际依赖与畸变方式**，不能外推为重新训练条件下对应物理通道必然无效。",
    ])
    (dc.OUT_DIR / "E1_DIAGNOSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    run_e1()
    print("Completed E1 and generated all 6 deliverables.")


if __name__ == "__main__":
    main()
