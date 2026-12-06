"""Step 5 (E3): Hierarchical frozen representation probes, PCA dim control, collapse diagnostics & head comparison."""
from __future__ import annotations

import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.signal_only_4lodo_epo.metrics import dense_from_queries
from scripts.degradation_information_audit import common as dc
from scripts.degradation_information_audit import probe_engine as pe

# Layer registry definition
LAYER_SPECS: Tuple[Tuple[str, str, str, int], ...] = (
    # (layer_id, probe_group, description, raw_feature_dim)
    ("L1_h_chg", "Probe1_IntraCycle", "Intra-cycle charge pooled embedding h_chg", 64),
    ("L1_h_dis", "Probe1_IntraCycle", "Intra-cycle discharge pooled embedding h_dis", 64),
    ("L1_h_concat", "Probe1_IntraCycle", "Concatenation [h_chg, h_dis]", 128),
    ("L1_ml_aux", "Probe1_IntraCycle", "Directional mask & path length auxiliary [m_chg, m_dis, l_chg, l_dis]", 4),
    ("L2_pre_proj_132", "Probe2_CycleFusion", "132D pre-projection input [h_chg, h_dis, m, l]", 132),
    ("L2_post_proj_64", "Probe2_CycleFusion", "64D post-cycle_projection e_k (pre-pos)", 64),
    ("L2_post_pos_64", "Probe2_CycleFusion", "64D e_k + sinusoidal record_position", 64),
    ("L3_mamba_blk1", "Probe3_CrossCycle", "Cross-cycle Mamba2 block 0 output", 64),
    ("L3_mamba_blk2", "Probe3_CrossCycle", "Cross-cycle Mamba2 block 1 output", 64),
    ("L3_cond_norm", "Probe3_CrossCycle", "Final condition_norm output", 64),
    ("L4_summary_128", "Probe4_GlobalFlow", "Global [mean, last] 128D summary", 128),
    ("L4_condition_16", "Probe4_GlobalFlow", "16D condition vector c", 16),
    ("L4_state_16", "Probe4_GlobalFlow", "16D tanh initial state z0", 16),
    ("L4_cond_state_32", "Probe4_GlobalFlow", "32D [condition, state]", 32),
    ("L4_flow_params_32", "Probe4_GlobalFlow", "32D Future Flow [rate, mean] (diag)", 32),
)


def extract_all_layers(
    model: Any,
    raw: Any,
    point_mask: Any,
    query_records: Any,
    cutoff: int = 100,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Run frozen forward pass preserving all Probe 1-4 tensors and original head predictions."""
    import torch
    from scripts.state_dynamics_shared_flow.model import flow
    with torch.no_grad():
        return _extract_all_layers_impl(model, raw, point_mask, query_records, cutoff, batch_size, torch, flow)


def _extract_all_layers_impl(
    model: Any,
    raw: Any,
    point_mask: Any,
    query_records: Any,
    cutoff: int,
    batch_size: int,
    torch: Any,
    flow: Any,
) -> Dict[str, Any]:
    n = raw.shape[0]
    allowed = torch.arange(100, device=raw.device)[None, :, None, None] < cutoff
    q = query_records.to(raw.device)
    tau = (q.to(raw.dtype) - float(cutoff)) / 1000.0

    buckets: Dict[str, List[np.ndarray]] = {spec[0]: [] for spec in LAYER_SPECS}
    buckets["cycle_valid"] = []
    buckets["phase_valid"] = []
    buckets["orig_queries"] = []
    buckets["orig_anchor"] = []

    for st in range(0, n, batch_size):
        en = min(st + batch_size, n)
        r_b = raw[st:en]
        pm_b = point_mask[st:en]
        mask = pm_b & allowed
        r_clean = torch.where(mask[..., None], r_b, 0.0)
        tokens, tvalid = model.frontend(r_clean, mask, None, None)
        shape = tokens.shape
        tokens = model.local(tokens.reshape(-1, 15, 64), tvalid.reshape(-1, 15)).reshape(shape)
        pooled = (tokens * tvalid[..., None]).sum(-2) / tvalid.sum(-1).clamp_min(1)[..., None]
        phase_valid = mask.any(-1)[:, :cutoff, :]
        edges = mask[..., 1:] & mask[..., :-1]
        lengths = torch.where(edges, (r_clean[..., 1:, :] - r_clean[..., :-1, :]).abs().sum(-1), 0.0).sum(-1)[:, :cutoff, :]
        cycle_valid = phase_valid.any(-1)

        h_chg = pooled[:, :cutoff, 0, :]
        h_dis = pooled[:, :cutoff, 1, :]
        ml_aux = torch.cat((phase_valid.to(r_b.dtype), lengths.to(r_b.dtype)), dim=-1)
        pre_proj = torch.cat((pooled[:, :cutoff].flatten(2), ml_aux), dim=-1)
        e_raw = model.cycle_projection(pre_proj)
        post_proj = torch.where(cycle_valid[..., None], e_raw, 0.0)
        post_pos = torch.where(cycle_valid[..., None], post_proj + model.record_position[None, :cutoff], 0.0)

        x = post_pos
        x_b1 = model.condition_blocks[0](x, cycle_valid)
        x_b2 = model.condition_blocks[1](x_b1, cycle_valid)
        x_cn = torch.where(cycle_valid[..., None], model.condition_norm(x_b2), 0.0)

        mean = x_cn.sum(1) / cycle_valid.sum(1).clamp_min(1)[:, None]
        ix = torch.where(cycle_valid, torch.arange(cutoff, device=x.device)[None], -1).max(-1).values
        last = x_cn[torch.arange(len(x), device=x.device), ix.clamp_min(0)]
        last = torch.where((ix >= 0)[:, None], last, 0.0)
        summary = torch.cat((mean, last), dim=-1)
        condition = model.condition_pool(summary)
        rate, fmean = model.generator_f(condition)
        state = model.state_projection(summary).tanh()
        anchor = model.anchor_head(torch.cat((state, condition), dim=-1)).squeeze(-1)

        future = flow(state[:, None], tau[None, :, None], (rate[:, None], fmean[:, None]))
        corr = model.decoder(future).squeeze(-1) - model.decoder(state).squeeze(-1)[:, None]
        corr = torch.where((q == cutoff)[None], 0.0, corr)
        preds = anchor[:, None] + corr

        tensors = {
            "L1_h_chg": h_chg,
            "L1_h_dis": h_dis,
            "L1_h_concat": torch.cat((h_chg, h_dis), dim=-1),
            "L1_ml_aux": ml_aux,
            "L2_pre_proj_132": pre_proj,
            "L2_post_proj_64": post_proj,
            "L2_post_pos_64": post_pos,
            "L3_mamba_blk1": x_b1,
            "L3_mamba_blk2": x_b2,
            "L3_cond_norm": x_cn,
            "L4_summary_128": summary,
            "L4_condition_16": condition,
            "L4_state_16": state,
            "L4_cond_state_32": torch.cat((condition, state), dim=-1),
            "L4_flow_params_32": torch.cat((rate, fmean), dim=-1),
            "cycle_valid": cycle_valid,
            "phase_valid": phase_valid,
            "orig_queries": preds,
            "orig_anchor": anchor,
        }
        for k, v in tensors.items():
            buckets[k].append(v.detach().cpu().numpy())

    return {k: np.concatenate(v, axis=0) for k, v in buckets.items()}


def pool_sequence_layer(arr: np.ndarray, valid: np.ndarray, protocol: str) -> np.ndarray:
    """Aggregate [N, 100, D] sequence representations via S1 (mean+last) or S2 (mean+last+win_diff+ols_slope+masks)."""
    n, L, d = arr.shape
    v = np.asarray(valid, dtype=bool)
    a = np.where(v[..., None], arr.astype(np.float64), 0.0)
    cnt = np.maximum(v.sum(axis=1), 1)
    mean_v = a.sum(axis=1) / cnt[:, None]

    # Last valid record
    idx_grid = np.broadcast_to(np.arange(L)[None, :], (n, L))
    last_idx = np.where(v, idx_grid, -1).max(axis=1)
    last_v = np.zeros((n, d), dtype=np.float64)
    has_any = last_idx >= 0
    last_v[has_any] = a[np.flatnonzero(has_any), last_idx[has_any]]

    s1 = np.concatenate([mean_v, last_v], axis=1)
    if protocol == "S1_mean_last":
        return s1

    # S2: add late(91..100 -> 90:100) - early(6..15 -> 5:15) diff + OLS slope over k + explicit window masks
    e_v = v[:, 5:15]
    l_v = v[:, 90:100]
    has_e = e_v.any(axis=1)
    has_l = l_v.any(axis=1)
    e_mean = np.where(has_e[:, None], a[:, 5:15].sum(axis=1) / np.maximum(e_v.sum(axis=1), 1)[:, None], np.nan)
    l_mean = np.where(has_l[:, None], a[:, 90:100].sum(axis=1) / np.maximum(l_v.sum(axis=1), 1)[:, None], np.nan)
    win_diff = l_mean - e_mean  # [N, D], NaN if either window missing

    k_grid = np.arange(1, L + 1, dtype=np.float64)[None, :]  # [1, 100]
    slopes = np.full((n, d), np.nan, dtype=np.float64)
    for i in range(n):
        vi = v[i]
        if int(vi.sum()) >= 8:
            ki = k_grid[0, vi]
            kc = ki - ki.mean()
            den = float(np.sum(kc * kc))
            if den > 1e-12:
                ai = a[i, vi, :]  # [M, D]
                ac = ai - ai.mean(axis=0, keepdims=True)
                slopes[i] = 100.0 * (kc[:, None] * ac).sum(axis=0) / den

    win_ok = (has_e & has_l).astype(np.float64)[:, None]
    slope_ok = (v.sum(axis=1) >= 8).astype(np.float64)[:, None]
    return np.concatenate([s1, win_diff, slopes, win_ok, slope_ok], axis=1)


def compute_representation_geometry(
    Z_te: np.ndarray,
    Z_tr: np.ndarray,
    dom_tr: np.ndarray,
) -> Dict[str, Any]:
    """Compute covariance spectrum, PR effective rank, cross-cell std, and within/cross-domain distances."""
    Z_te = np.asarray(Z_te, dtype=np.float64)
    Z_tr = np.asarray(Z_tr, dtype=np.float64)
    # Keep finite non-NaN cols
    ok = np.isfinite(Z_te).all(axis=0) & np.isfinite(Z_tr).all(axis=0)
    Z_te = Z_te[:, ok]
    Z_tr = Z_tr[:, ok]
    n_te, d = Z_te.shape
    if n_te < 2 or d == 0:
        return {
            "n_cells": n_te, "n_dims": d, "pr_effective_rank": None,
            "top1_var_frac": None, "top5_var_frac": None, "top10_var_frac": None,
            "mean_cell_std": None, "median_cell_std": None,
            "mean_within_domain_dist": None, "mean_cross_domain_centroid_dist": None, "min_cross_domain_centroid_dist": None,
        }

    # Standardize on source_train so dimensions are scale-comparable (preserve zero-std dims safely)
    mu = Z_tr.mean(axis=0)
    sd = Z_tr.std(axis=0, ddof=0)
    keep = sd > 1e-12
    if not keep.any():
        return {
            "n_cells": n_te, "n_dims": d, "pr_effective_rank": 0.0,
            "top1_var_frac": None, "top5_var_frac": None, "top10_var_frac": None,
            "mean_cell_std": 0.0, "median_cell_std": 0.0,
            "mean_within_domain_dist": 0.0, "mean_cross_domain_centroid_dist": 0.0, "min_cross_domain_centroid_dist": 0.0,
        }
    Zte_s = (Z_te[:, keep] - mu[keep]) / sd[keep]
    Ztr_s = (Z_tr[:, keep] - mu[keep]) / sd[keep]

    cell_stds = np.std(Zte_s, axis=0, ddof=0)
    Zc = Zte_s - Zte_s.mean(axis=0, keepdims=True)
    # Eigenvalues of covariance via SVD of Zc / sqrt(n)
    _, svals, _ = np.linalg.svd(Zc, full_matrices=False)
    eigvals = (svals ** 2) / n_te
    tot = float(np.sum(eigvals))
    if tot > 1e-15:
        pr = float((tot ** 2) / np.sum(eigvals ** 2))
        t1 = float(eigvals[0] / tot)
        t5 = float(np.sum(eigvals[:5]) / tot)
        t10 = float(np.sum(eigvals[:10]) / tot)
    else:
        pr = 0.0
        t1 = t5 = t10 = None

    # Mean pairwise Euclidean distance within target domain (normalized by sqrt(dim) for comparability)
    inv_sqrt_d = 1.0 / np.sqrt(float(Zte_s.shape[1]))
    diff_within = Zte_s[:, None, :] - Zte_s[None, :, :]
    pw = np.sqrt(np.sum(diff_within ** 2, axis=-1)) * inv_sqrt_d
    iu = np.triu_indices(n_te, k=1)
    mean_within_dist = float(np.mean(pw[iu]))

    # Cross-domain centroid distance (target centroid vs each source_train domain centroid)
    te_cent = Zte_s.mean(axis=0)
    src_dists = []
    for sd_name in sorted(set(dom_tr)):
        ms = dom_tr == sd_name
        if ms.any():
            sc = Ztr_s[ms].mean(axis=0)
            src_dists.append(float(np.linalg.norm(te_cent - sc) * inv_sqrt_d))

    return {
        "n_cells": n_te,
        "n_dims": int(Zte_s.shape[1]),
        "pr_effective_rank": pr,
        "top1_var_frac": t1,
        "top5_var_frac": t5,
        "top10_var_frac": t10,
        "mean_cell_std": float(np.mean(cell_stds)),
        "median_cell_std": float(np.median(cell_stds)),
        "mean_within_domain_dist": mean_within_dist,
        "mean_cross_domain_centroid_dist": float(np.mean(src_dists)) if src_dists else None,
        "min_cross_domain_centroid_dist": float(np.min(src_dists)) if src_dists else None,
    }


def _build_pooled_features_for_layer(acts: Mapping[str, np.ndarray], layer_id: str, pool_proto: str) -> np.ndarray:
    arr = acts[layer_id]
    if arr.ndim == 2:
        return arr.astype(np.float64)
    if layer_id == "L1_h_chg":
        valid = acts["phase_valid"][:, :, 0]
    elif layer_id == "L1_h_dis":
        valid = acts["phase_valid"][:, :, 1]
    else:
        valid = acts["cycle_valid"]
    return pool_sequence_layer(arr, valid, pool_proto)


def extract_and_cache_all_units() -> List[Dict[str, Any]]:
    """Run frozen GPU extraction once per verified checkpoint (all 24 units) and cache pooled arrays."""
    dc.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    units: List[Dict[str, Any]] = []
    missing_jobs: List[Tuple[Path, str, int, Path]] = []

    for p in sorted(dc.CKPT_DIR.glob("*.pt")):
        parts = p.stem.split("__")
        domain = parts[1].replace("outer_", "")
        seed = int(parts[2].replace("seed_", ""))
        cache_path = dc.CACHE_DIR / f"e3_acts_{domain}__seed_{seed}.pkl"
        units.append({"domain": domain, "seed": seed, "cache_path": cache_path})
        if not (cache_path.is_file() and cache_path.stat().st_size > 100000):
            missing_jobs.append((p, domain, seed, cache_path))

    if not missing_jobs:
        print("All 24 E3 cached pooled-activation bundles found on disk.")
        return units

    import torch
    from scripts.common_flow_state_encoder_factorial.model import PooledStateDynamicsFlow

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = PooledStateDynamicsFlow(backbone="M", seed=2024, require_canonical=False).to(device)
    data_cache = {}
    for _, d, _, _ in missing_jobs:
        if d not in data_cache:
            tr = np.load(dc.DATA_DIR / d / "train.npz", allow_pickle=True)
            va = np.load(dc.DATA_DIR / d / "val.npz", allow_pickle=True)
            te = np.load(dc.DATA_DIR / d / "test.npz", allow_pickle=True)
            data_cache[d] = (tr, va, te, dc.extract_targets(tr), dc.extract_targets(va), dc.extract_targets(te))

    for p, domain, seed, cache_path in missing_jobs:
        tr, va, te, t_tr, t_va, t_te = data_cache[domain]
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        sha_before = dc.sha256_bytes(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values()))

        qr = torch.from_numpy(te["query_records"]).long().to(device)
        acts_tr = extract_all_layers(model, torch.from_numpy(tr["raw"]).float().to(device), torch.from_numpy(tr["point_mask"]).bool().to(device), qr, cutoff=100)
        acts_va = extract_all_layers(model, torch.from_numpy(va["raw"]).float().to(device), torch.from_numpy(va["point_mask"]).bool().to(device), qr, cutoff=100)
        acts_te = extract_all_layers(model, torch.from_numpy(te["raw"]).float().to(device), torch.from_numpy(te["point_mask"]).bool().to(device), qr, cutoff=100)

        sha_after = dc.sha256_bytes(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values()))
        assert sha_before == sha_after, "Weights mutated during E3 extraction!"

        pool_tr, pool_va, pool_te = {}, {}, {}
        for lid, _, _, _ in LAYER_SPECS:
            is_seq = acts_te[lid].ndim == 3
            pools = ("S1_mean_last", "S2_evol") if is_seq else ("global",)
            for pl in pools:
                pool_tr[(lid, pl)] = _build_pooled_features_for_layer(acts_tr, lid, pl)
                pool_va[(lid, pl)] = _build_pooled_features_for_layer(acts_va, lid, pl)
                pool_te[(lid, pl)] = _build_pooled_features_for_layer(acts_te, lid, pl)

        payload = {
            "domain": domain,
            "seed": seed,
            "in_priority_2seed": seed in dc.PRIORITY_SEEDS_BY_DOMAIN[domain],
            "in_uniform_10domain": seed in dc.UNIFORM_10_SEEDS,
            "pool_tr": pool_tr,
            "pool_va": pool_va,
            "pool_te": pool_te,
            "orig_queries_te": acts_te["orig_queries"],
            "orig_anchor_te": acts_te["orig_anchor"],
            "t_tr": t_tr,
            "t_va": t_va,
            "t_te": t_te,
            "dom_tr": np.asarray(tr["domains"]).astype(str),
            "dom_va": np.asarray(va["domains"]).astype(str),
            "ids_te": np.asarray(te["ids"]).astype(str),
        }
        with cache_path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return units


def _eval_unit_worker(unit_info: Dict[str, Any]) -> Dict[str, Any]:
    """Run all Probe 1-4 fits, PCA-16/32 controls, geometry diagnostics & head comparison for one unit."""
    res_cache = dc.CACHE_DIR / f"e3_res_{unit_info['domain']}__seed_{unit_info['seed']}.pkl"
    if res_cache.is_file() and res_cache.stat().st_size > 1000:
        with res_cache.open("rb") as f:
            return pickle.load(f)

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    with Path(unit_info["cache_path"]).open("rb") as f:
        u = pickle.load(f)

    domain, seed = u["domain"], u["seed"]
    is_prio, is_unif = u["in_priority_2seed"], u["in_uniform_10domain"]
    pool_tr, pool_va, pool_te = u["pool_tr"], u["pool_va"], u["pool_te"]
    t_tr, t_va, t_te = u["t_tr"], u["t_va"], u["t_te"]
    dom_tr, dom_va, ids_te = u["dom_tr"], u["dom_va"], u["ids_te"]

    dense_orig = dense_from_queries(u["orig_queries_te"])
    head_tpreds = dc.extract_model_target_predictions(dense_orig, t_te)

    probe_rows: List[Dict[str, Any]] = []
    dim_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []
    pred_rows: List[Dict[str, Any]] = []
    head_rows: List[Dict[str, Any]] = []

    # Original Head benchmark rows
    for tgt in dc.TARGETS:
        met_h = dc.compute_target_metrics(t_te[tgt], head_tpreds[tgt], t_te[f"valid_{tgt}"], include_mape=(tgt == "Y_A"))
        head_rows.append({
            "domain": domain, "seed": seed, "in_priority_2seed": is_prio, "in_uniform_10domain": is_unif,
            "target": tgt, "source_layer": "OriginalHead_FutureFlow", "pooling": "none", "regressor": "OriginalModel",
            **met_h,
        })

    for layer_id, probe_group, desc, raw_dim in LAYER_SPECS:
        pools = sorted({pl for (lid, pl) in pool_te.keys() if lid == layer_id})
        for pool in pools:
            Xtr = pool_tr[(layer_id, pool)]
            Xva = pool_va[(layer_id, pool)]
            Xte = pool_te[(layer_id, pool)]

            # Geometry diagnostics (computed once per layer x pool)
            geom = compute_representation_geometry(Xte, Xtr, dom_tr)
            diag_rows.append({
                "domain": domain, "seed": seed, "in_priority_2seed": is_prio, "in_uniform_10domain": is_unif,
                "layer_id": layer_id, "probe_group": probe_group, "pooling": pool, "raw_dim": raw_dim,
                **geom,
            })

            for tgt in dc.TARGETS:
                y_tr, m_tr = t_tr[tgt], t_tr[f"valid_{tgt}"]
                y_va, m_va = t_va[tgt], t_va[f"valid_{tgt}"]
                y_te, m_te = t_te[tgt], t_te[f"valid_{tgt}"]

                if int(m_te.sum()) == 0:
                    continue

                # 1) Native-Dimension Probe
                prep_nat = pe.prepare_source_train_transform(Xtr, m_tr, Xva, Xte, add_missing_masks=True, pca_dim=None)
                for reg_name in ("Ridge", "LightGBM"):
                    res = pe.fit_select_and_predict(prep_nat, y_tr, m_tr, y_va, m_va, dom_va, regressor=reg_name)
                    if not res["ok"]:
                        continue
                    p_te = res["pred_te"]
                    met = dc.compute_target_metrics(y_te, p_te, m_te, include_mape=(tgt == "Y_A"))
                    row_base = {
                        "domain": domain, "seed": seed, "in_priority_2seed": is_prio, "in_uniform_10domain": is_unif,
                        "layer_id": layer_id, "probe_group": probe_group, "pooling": pool,
                        "dim_mode": "Native", "pca_dim": None, "pca_tr_explained_var": None, "pca_te_explained_var": None,
                        "n_eff_cols": prep_nat["n_eff_cols"], "target": tgt, "regressor": reg_name,
                        "best_params": res["best_params"], "val_mae": res["val_mae"], "val_r2_within": res["val_r2_within"],
                        **met,
                    }
                    probe_rows.append(row_base)
                    dim_rows.append(row_base)

                    if layer_id in ("L4_summary_128", "L4_condition_16", "L4_state_16", "L4_cond_state_32", "L4_flow_params_32"):
                        head_rows.append({
                            "domain": domain, "seed": seed, "in_priority_2seed": is_prio, "in_uniform_10domain": is_unif,
                            "target": tgt, "source_layer": layer_id, "pooling": pool, "regressor": reg_name,
                            **met,
                        })

                    if is_unif and pool in ("S1_mean_last", "S2_evol", "global") and layer_id in (
                        "L1_h_concat", "L2_pre_proj_132", "L2_post_proj_64", "L3_cond_norm", "L4_summary_128", "L4_condition_16", "L4_state_16", "L4_cond_state_32"
                    ):
                        for i, cid in enumerate(ids_te):
                            if m_te[i]:
                                pred_rows.append({
                                    "domain": domain, "seed": seed, "layer_id": layer_id, "pooling": pool,
                                    "target": tgt, "regressor": reg_name, "cell_id": cid,
                                    "y_true": float(y_te[i]), "y_pred": float(p_te[i]),
                                    "orig_head_pred": float(head_tpreds[tgt][i]),
                                })

                # 2) Matched-Dimension PCA-16 and PCA-32 Probes (never pad lower-dim!)
                for k_pca in (16, 32):
                    prep_pca = pe.prepare_source_train_transform(Xtr, m_tr, Xva, Xte, add_missing_masks=True, pca_dim=k_pca)
                    if not prep_pca.get("ok", False):
                        dim_rows.append({
                            "domain": domain, "seed": seed, "in_priority_2seed": is_prio, "in_uniform_10domain": is_unif,
                            "layer_id": layer_id, "probe_group": probe_group, "pooling": pool,
                            "dim_mode": f"PCA_{k_pca}_UNAVAILABLE", "pca_dim": k_pca,
                            "pca_tr_explained_var": None, "pca_te_explained_var": None,
                            "n_eff_cols": 0, "target": tgt, "regressor": "NA",
                            "best_params": None, "val_mae": None, "val_r2_within": None,
                            **dc.compute_target_metrics(y_te, np.full_like(y_te, np.nan), m_te, include_mape=(tgt == "Y_A")),
                        })
                        continue
                    for reg_name in ("Ridge", "LightGBM"):
                        res_p = pe.fit_select_and_predict(prep_pca, y_tr, m_tr, y_va, m_va, dom_va, regressor=reg_name)
                        if not res_p["ok"]:
                            continue
                        met_p = dc.compute_target_metrics(y_te, res_p["pred_te"], m_te, include_mape=(tgt == "Y_A"))
                        dim_rows.append({
                            "domain": domain, "seed": seed, "in_priority_2seed": is_prio, "in_uniform_10domain": is_unif,
                            "layer_id": layer_id, "probe_group": probe_group, "pooling": pool,
                            "dim_mode": f"PCA_{k_pca}", "pca_dim": k_pca,
                            "pca_tr_explained_var": prep_pca["pca_tr_explained_var"],
                            "pca_te_explained_var": prep_pca["pca_te_explained_var"],
                            "n_eff_cols": prep_pca["n_eff_cols"], "target": tgt, "regressor": reg_name,
                            "best_params": res_p["best_params"], "val_mae": res_p["val_mae"], "val_r2_within": res_p["val_r2_within"],
                            **met_p,
                        })

    out_unit = {
        "probe": probe_rows,
        "dim": dim_rows,
        "diag": diag_rows,
        "preds": pred_rows,
        "head": head_rows,
    }
    with res_cache.open("wb") as f:
        pickle.dump(out_unit, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out_unit


def run_e3() -> None:
    reg_df = pd.DataFrame([
        {
            "layer_id": lid,
            "probe_group": pgrp,
            "description": desc,
            "raw_feature_dim": dim,
            "s1_pooled_dim": (2 * dim) if lid.startswith(("L1_", "L2_", "L3_")) else dim,
            "s2_pooled_dim": (4 * dim + 2) if lid.startswith(("L1_", "L2_", "L3_")) else dim,
            "pca_16_eligible": True if (2 * dim if lid.startswith(("L1_", "L2_", "L3_")) else dim) >= 16 else False,
            "pca_32_eligible": True if (2 * dim if lid.startswith(("L1_", "L2_", "L3_")) else dim) >= 32 else False,
        }
        for lid, pgrp, desc, dim in LAYER_SPECS
    ])
    # Add Probe 0 reference row
    reg_df = pd.concat([
        pd.DataFrame([{
            "layer_id": "Probe0_RawVIQ_E2", "probe_group": "Probe0_RawObservations",
            "description": "Pre-registered E2 physical observation families P0..P11", "raw_feature_dim": None,
            "s1_pooled_dim": None, "s2_pooled_dim": None, "pca_16_eligible": False, "pca_32_eligible": False,
        }]),
        reg_df,
    ], ignore_index=True)
    reg_df.to_csv(dc.OUT_DIR / "E3_LAYER_REGISTRY.csv", index=False)

    print("Extracting frozen Probe 1-4 activations across 24 Vanilla-Mamba2-Flow checkpoints...")
    units = extract_and_cache_all_units()

    print(f"Running hierarchical probes & PCA controls across {len(units)} checkpoints (8 workers)...")
    res_list = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_eval_unit_worker, u): (u["domain"], u["seed"]) for u in units}
        for idx, fut in enumerate(as_completed(futs), 1):
            d_u, s_u = futs[fut]
            res_list.append(fut.result())
            print(f"  [{idx}/{len(units)}] Done {d_u} seed={s_u}", flush=True)

    probe_all, dim_all, diag_all, pred_all, head_all = [], [], [], [], []
    for r in res_list:
        probe_all.extend(r["probe"])
        dim_all.extend(r["dim"])
        diag_all.extend(r["diag"])
        pred_all.extend(r["preds"])
        head_all.extend(r["head"])

    # Prepend Probe 0 rows from E2_MAIN_RESULTS.csv
    e2_main = pd.read_csv(dc.OUT_DIR / "E2_MAIN_RESULTS.csv")
    p0_rows = e2_main[e2_main["contrast_group"] == "main_matrix"].copy()
    p0_rows["layer_id"] = "Probe0_" + p0_rows["spec"]
    p0_rows["probe_group"] = "Probe0_RawObservations"
    p0_rows["pooling"] = "E2_fixed"
    p0_rows["dim_mode"] = "Native"
    p0_rows["seed"] = 0
    p0_rows["in_priority_2seed"] = True
    p0_rows["in_uniform_10domain"] = True
    p0_rows["pca_dim"] = None
    p0_rows["pca_tr_explained_var"] = None
    p0_rows["pca_te_explained_var"] = None

    probe_df = pd.concat([p0_rows[list(probe_all[0].keys())], pd.DataFrame(probe_all)], ignore_index=True)
    dim_df = pd.DataFrame(dim_all)
    diag_df = pd.DataFrame(diag_all)
    pred_df = pd.DataFrame(pred_all)
    head_df = pd.DataFrame(head_all)

    probe_df.to_csv(dc.OUT_DIR / "E3_PROBE_RESULTS.csv", index=False)
    dim_df.to_csv(dc.OUT_DIR / "E3_DIMENSION_CONTROL.csv", index=False)
    diag_df.to_csv(dc.OUT_DIR / "E3_REPRESENTATION_DIAGNOSTICS.csv", index=False)
    pred_df.to_csv(dc.OUT_DIR / "E3_PER_CELL_PREDICTIONS.csv", index=False)
    head_df.to_csv(dc.OUT_DIR / "E3_HEAD_COMPARISON.csv", index=False)

    write_e3_diagnosis(probe_df, dim_df, diag_df, head_df)
    print("Completed E3 and generated all 7 deliverables.")


def write_e3_diagnosis(
    probe_df: pd.DataFrame,
    dim_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    head_df: pd.DataFrame,
) -> None:
    lines = [
        "# E3 冻结模型分层退化信息保留诊断报告 (E3_DIAGNOSIS)",
        "",
        "- **覆盖模型**：10 域 24 个冻结 `Vanilla-Mamba2-Flow` checkpoint（统一双种子 `1234, 31415` 覆盖全 10 域；核心 4 域额外包含 `2024`）。",
        "- **无微调与曝光披露**：全部编码器、Mamba2 块与预测头参数严格冻结；`source_train` 上的探针内层训练域均是历史主干已训练过的源域，只有外层 LODO 目标域构成严格未见测试域。",
        "",
        "## 1. 分层信息演化：S1 (`mean+last`) vs S2 (`mean+last+diff+trend`)，统一双种子 `1234, 31415`",
        "",
    ]
    p_unif = probe_df[probe_df["in_uniform_10domain"] == True]
    for tgt, min_n in (("Y_A", 5), ("Y_B1", 10), ("Y_B3_short", 10)):
        sub = p_unif[(p_unif["target"] == tgt) & (p_unif["n_valid"] >= min_n)]
        lines.append(f"### Target `{tgt}`（`n_valid >= {min_n}` 等域均值）")
        lines.append("")
        lines.append("| Layer | Pool | Ridge MAE | Ridge R2w | Ridge std_ratio | LGBM MAE | LGBM R2w | LGBM std_ratio |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        layer_order = (
            ["Probe0_P0_ConstMean", "Probe0_P2_F1", "Probe0_P8_PhysDiff", "Probe0_P11_All"]
            + [s[0] for s in LAYER_SPECS]
        )
        for lid in layer_order:
            sl = sub[sub["layer_id"] == lid]
            for pool in sorted(sl["pooling"].unique()):
                sp = sl[sl["pooling"] == pool]
                def _vals(reg: str) -> Tuple[str, str, str]:
                    sr = sp[sp["regressor"] == reg]
                    if len(sr) == 0:
                        if reg == "Ridge" and lid == "Probe0_P0_ConstMean":
                            sr = sp[sp["regressor"] == "ConstMean"]
                        else:
                            return "NA", "NA", "NA"
                    if len(sr) == 0:
                        return "NA", "NA", "NA"
                    g = sr.groupby("domain")[["mae", "r2_within", "std_ratio"]].mean()
                    return f"{g['mae'].mean():.4f}", f"{g['r2_within'].mean():.4f}", f"{g['std_ratio'].mean():.3f}"
                r_m, r_r2, r_sr = _vals("Ridge")
                l_m, l_r2, l_sr = _vals("LightGBM")
                lines.append(f"| `{lid}` | `{pool}` | {r_m} | {r_r2} | {r_sr} | {l_m} | {l_r2} | {l_sr} |")
        lines.append("")

    # PCA-16 Matched-Dimension Control
    d_unif = dim_df[(dim_df["in_uniform_10domain"] == True) & (dim_df["dim_mode"].isin(["Native", "PCA_16", "PCA_32"]))]
    lines.extend([
        "## 2. 维度容量公平性对照（`Native` vs `PCA_16` vs `PCA_32`，`Y_B3_short` `n>=10` `Ridge`）",
        "",
        "| Layer | Pool | Native MAE (R2w) | PCA_16 MAE (R2w) [tr_var] | PCA_32 MAE (R2w) [tr_var] |",
        "|---|---|---|---|---|",
    ])
    for lid, _, _, _ in LAYER_SPECS:
        sl = d_unif[(d_unif["layer_id"] == lid) & (d_unif["target"] == "Y_B3_short") & (d_unif["n_valid"] >= 10) & (d_unif["regressor"] == "Ridge")]
        for pool in sorted(sl["pooling"].unique()):
            sp = sl[sl["pooling"] == pool]
            def _dm(mode: str, show_v: bool = False) -> str:
                sm = sp[sp["dim_mode"] == mode]
                if len(sm) == 0:
                    return "NA"
                g = sm.groupby("domain")[["mae", "r2_within", "pca_tr_explained_var"]].mean()
                if show_v:
                    return f"{g['mae'].mean():.4f} ({g['r2_within'].mean():.4f}) [{g['pca_tr_explained_var'].mean():.2f}]"
                return f"{g['mae'].mean():.4f} ({g['r2_within'].mean():.4f})"
            lines.append(f"| `{lid}` | `{pool}` | {_dm('Native')} | {_dm('PCA_16', True)} | {_dm('PCA_32', True)} |")

    # Representation Geometry / Collapse Diagnostics
    dg_unif = diag_df[diag_df["in_uniform_10domain"] == True]
    dg_agg = dg_unif.groupby(["layer_id", "pooling", "domain"])[["n_dims", "pr_effective_rank", "mean_cell_std", "mean_within_domain_dist", "min_cross_domain_centroid_dist"]].mean().groupby(["layer_id", "pooling"]).mean().reset_index()
    lines.extend([
        "",
        "## 3. 表征有效秩（PR）与域内/跨域距离几何诊断（10 域均值）",
        "",
        "| Layer | Pool | Dims | PR Effective Rank | Mean Cell Std | Within-Domain Dist | Min Cross-Domain Centroid Dist |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in dg_agg.iterrows():
        lines.append(
            f"| `{r['layer_id']}` | `{r['pooling']}` | {int(r['n_dims'])} | {r['pr_effective_rank']:.2f} | "
            f"{r['mean_cell_std']:.3f} | {r['mean_within_domain_dist']:.3f} | {r['min_cross_domain_centroid_dist']:.3f} |"
        )

    # Head comparison
    h_unif = head_df[head_df["in_uniform_10domain"] == True]
    lines.extend([
        "",
        "## 4. 冻结 Probe 4 vs 原生预测头（Anchor Head / Future Flow）直接对比",
        "",
        "| Target | Model / Probe | MAE | R2_within | std_ratio | Pearson |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for tgt, min_n in (("Y_A", 5), ("Y_B1", 10), ("Y_B3_short", 10), ("Y_B3_long", 10)):
        sh = h_unif[(h_unif["target"] == tgt) & (h_unif["n_valid"] >= min_n)]
        g = sh.groupby(["source_layer", "regressor", "domain"])[["mae", "r2_within", "std_ratio", "pearson"]].mean().groupby(["source_layer", "regressor"]).mean().reset_index()
        for _, r in g.iterrows():
            lines.append(
                f"| `{tgt}` | `{r['source_layer']}` ({r['regressor']}) | {r['mae']:.4f} | "
                f"{r['r2_within']:.4f} | {r['std_ratio']:.3f} | {r['pearson']:.3f} |"
            )

    (dc.OUT_DIR / "E3_DIAGNOSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    run_e3()


if __name__ == "__main__":
    main()
