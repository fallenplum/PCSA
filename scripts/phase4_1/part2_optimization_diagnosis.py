"""Phase 4-1 Part 2: Multi-Prefix Optimization Arms (T0..T4), Per-Step Learning Curves, PCGrad, & AdamW Projections."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from scripts.phase3x.x3m_meta_attribution import MLP_LR, MLP_STEPS, MLP_WEIGHT_DECAY
from scripts.phase4_0.causal_multiprefix_features import PREFIX_GRID
from scripts.phase4_1.part1_feature_attribution import evaluate_delta_at_S_exact
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

OPT_ARMS: Tuple[str, ...] = ("T0", "T1", "T2", "T3", "T4")
GRAD_LOG_STEPS = frozenset({0, 10, 25, 50, 100, 150, 200, 300, 399})


class SharedHeadMLP(nn.Module):
    """Unified shared-hidden + shared-head MLP matching Phase 4-0 ShallowMLP init."""

    def __init__(self, in_dim: int = 94, hidden_dim: int = 64, out_dim: int = 36) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        with torch.no_grad():
            nn.init.normal_(self.fc2.weight, std=1e-3)
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor, prefix_id: Optional[int] = None) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class MultiHeadPrefixMLP(nn.Module):
    """T3: Shared 64d hidden trunk + 4 independent 36-knot heads initialized identically to T0's fc2."""

    def __init__(self, in_dim: int = 94, hidden_dim: int = 64, out_dim: int = 36, n_heads: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, out_dim) for _ in range(n_heads)])

    def init_from_shared(self, t0: SharedHeadMLP) -> None:
        with torch.no_grad():
            self.fc1.weight.copy_(t0.fc1.weight)
            self.fc1.bias.copy_(t0.fc1.bias)
            for hd in self.heads:
                hd.weight.copy_(t0.fc2.weight)
                hd.bias.copy_(t0.fc2.bias)

    def forward(self, x: torch.Tensor, prefix_id: int) -> torch.Tensor:
        return self.heads[prefix_id](self.act(self.fc1(x)))


def apply_pcgrad(
    task_grads: Sequence[torch.Tensor],
    weights: Sequence[float],
    rng: np.random.Generator,
) -> torch.Tensor:
    """PCGrad projection across flattened task gradients, then weighted average with given task weights."""
    k = len(task_grads)
    proj_list: List[torch.Tensor] = []
    for i in range(k):
        g_i = task_grads[i].clone()
        perm = rng.permutation(k)
        for j in perm:
            if int(j) == i:
                continue
            g_j = task_grads[int(j)]
            dot = torch.dot(g_i, g_j)
            if float(dot) < 0.0:
                denom = float(torch.dot(g_j, g_j))
                if denom > 1e-12:
                    g_i = g_i - (dot / denom) * g_j
        proj_list.append(g_i)
    out = torch.zeros_like(task_grads[0])
    for w_i, gp_i in zip(weights, proj_list):
        out = out + float(w_i) * gp_i
    return out


class FastPrefixEvalCache:
    """Precomputed flat index structures for ~1ms exact MSE/MAPE/ChangeMSE at 10-step checkpoints."""

    def __init__(self, split_data: Dict[str, Any], anchor_by_S: Dict[int, np.ndarray], M_B3: np.ndarray) -> None:
        self.S_data: Dict[int, Dict[str, Any]] = {}
        y_all = split_data["soh_target"].numpy().astype(np.float64)
        lv_all = split_data["soh_label_valid"].numpy()
        eol_all = split_data["eol_cycle_number"].numpy()
        n = len(split_data["file_name"])

        for S in PREFIX_GRID:
            anc_S = anchor_by_S[S]
            rows_h, rows_c, targets, anc_cell_idx, is_am = [], [], [], [], []
            chg_mask_pts, e_anc_pts = [], []
            cell_ape_pts = np.zeros(n, dtype=np.int64)
            cell_nmdec = np.zeros(n, dtype=np.int64)
            valid_chg = np.zeros(n, dtype=bool)
            pt_cell_ape: List[int] = []
            pt_cell_chg: List[int] = []

            for i in range(n):
                eol_i = int(eol_all[i])
                vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
                fut_c = vc[vc > S]
                if len(fut_c) == 0:
                    continue
                h_idx = fut_c - S - 1
                y_f = y_all[i, fut_c - 1]
                s_val = bool(lv_all[i, S - 1])
                ea = float(anc_S[i] - y_all[i, S - 1]) if s_val else 0.0
                if s_val:
                    valid_chg[i] = True
                    cell_nmdec[i] = len(fut_c)
                am = y_f > 0.01
                cell_ape_pts[i] = int(am.sum())

                rows_h.append(h_idx)
                rows_c.append(np.full(len(fut_c), i, dtype=np.int64))
                targets.append(y_f)
                anc_cell_idx.append(np.full(len(fut_c), float(anc_S[i]), dtype=np.float64))
                is_am.append(am)
                chg_mask_pts.append(np.full(len(fut_c), s_val, dtype=bool))
                e_anc_pts.append(np.full(len(fut_c), ea, dtype=np.float64))
                pt_cell_ape.extend([i] * len(fut_c))
                pt_cell_chg.extend([i] * len(fut_c))

            self.S_data[S] = {
                "n": n,
                "M_B3": M_B3,
                "cell_idx": np.concatenate(rows_c),
                "h_idx": np.concatenate(rows_h),
                "y_f": np.concatenate(targets),
                "a_f": np.concatenate(anc_cell_idx),
                "am": np.concatenate(is_am),
                "chg_mask": np.concatenate(chg_mask_pts),
                "e_anc": np.concatenate(e_anc_pts),
                "cell_ape_pts": cell_ape_pts,
                "cell_nmdec": cell_nmdec,
                "valid_chg": valid_chg,
                "tot_ape_pts": int(cell_ape_pts.sum()),
                "tot_nmdec": int(cell_nmdec.sum()),
            }

    def eval_mape_chg(self, knots_pred: np.ndarray, S: int) -> Tuple[float, float, float, float]:
        """Return (point_mape_pct, cell_mape_pct, point_chg_mse, cell_chg_mse) identically to evaluate_delta_at_S_exact."""
        d = self.S_data[S]
        delta_all = knots_pred @ d["M_B3"]
        p_f = d["a_f"] + delta_all[d["cell_idx"], d["h_idx"]]
        err = p_f - d["y_f"]

        am = d["am"]
        ape_pts = np.abs(err[am]) / d["y_f"][am]
        pt_mape = 100.0 * float(np.sum(ape_pts)) / max(d["tot_ape_pts"], 1)

        cell_ape_sum = np.bincount(d["cell_idx"][am], weights=ape_pts, minlength=d["n"])
        sel_a = d["cell_ape_pts"] > 0
        c_mape = float(np.mean(100.0 * cell_ape_sum[sel_a] / d["cell_ape_pts"][sel_a]))

        cm = d["chg_mask"]
        ech = err[cm] - d["e_anc"][cm]
        ech2 = ech * ech
        pt_chg = float(np.sum(ech2)) / max(d["tot_nmdec"], 1)
        cell_chg_sum = np.bincount(d["cell_idx"][cm], weights=ech2, minlength=d["n"])
        vc = d["valid_chg"]
        c_chg = float(np.mean(cell_chg_sum[vc] / d["cell_nmdec"][vc]))
        return pt_mape, c_mape, pt_chg, c_chg


def _compute_scope_grad_row(
    arm: str,
    step: int,
    seed: int,
    layer_scope: str,
    task_grads: Sequence[torch.Tensor],
    g_joint: torch.Tensor,
    delta_theta: torch.Tensor,
    weights: Sequence[float],
    disjoint_heads: bool = False,
) -> Dict[str, Any]:
    """Compute all pairwise cosines, norms, cancellation ratio, and joint/AdamW projections."""
    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na, nb = float(a.norm()), float(b.norm())
        if na <= 1e-12 or nb <= 1e-12:
            return float("nan")
        return float(torch.dot(a, b) / (na * nb))

    def _proj(a: torch.Tensor, b: torch.Tensor) -> float:
        nb = float(b.norm())
        if nb <= 1e-12:
            return float("nan")
        return float(torch.dot(a, b) / nb)

    norms = [float(g.norm()) for g in task_grads]
    nj = float(g_joint.norm())

    if disjoint_heads:
        # T3 independent heads: NO cross-head cosines or cancellation (strictly NaN, NEVER 0.0!)
        nan_v = float("nan")
        cos_pairs = [nan_v] * 6
        cancel = nan_v
        # Each head's own joint gradient = w_k * g_k, so alignment inside own head is 1.0 & proj = w_k * ||g_k||
        cos_gj = [1.0 for _ in range(4)]
        proj_gj = [float(w * nm) for w, nm in zip(weights, norms)]
        # Own-head slice length = len(g_k)
        # Note: for T3, task_grads[k] is already ONLY head[k]'s params; g_joint & delta_theta are concatenated [head0..head3]
        off = 0
        cos_ad, dl_ad = [], []
        for k, g_k in enumerate(task_grads):
            sz = g_k.numel()
            dt_k = delta_theta[off : off + sz]
            off += sz
            cos_ad.append(_cos(-dt_k, g_k))
            dl_ad.append(float(torch.dot(dt_k, g_k)))
    else:
        pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        cos_pairs = [_cos(task_grads[a], task_grads[b]) for a, b in pairs]
        w_sum_n = sum(float(w) * nm for w, nm in zip(weights, norms))
        cancel = 1.0 - (nj / w_sum_n) if w_sum_n > 1e-12 else float("nan")
        cos_gj = [_cos(g_joint, g_k) for g_k in task_grads]
        proj_gj = [_proj(g_joint, g_k) for g_k in task_grads]
        cos_ad = [_cos(-delta_theta, g_k) for g_k in task_grads]
        dl_ad = [float(torch.dot(delta_theta, g_k)) for g_k in task_grads]

    def _r(v: float, nd: int = 5) -> float:
        return round(v, nd) if math.isfinite(v) else float("nan")

    return {
        "arm": arm,
        "seed": seed,
        "step": step,
        "layer_scope": layer_scope,
        "note": "disjoint_heads_no_cross_cos" if disjoint_heads else "shared_parameters",
        "cos_10_25": _r(cos_pairs[0]),
        "cos_10_50": _r(cos_pairs[1]),
        "cos_10_100": _r(cos_pairs[2]),
        "cos_25_50": _r(cos_pairs[3]),
        "cos_25_100": _r(cos_pairs[4]),
        "cos_50_100": _r(cos_pairs[5]),
        "norm_g10": _r(norms[0], 6),
        "norm_g25": _r(norms[1], 6),
        "norm_g50": _r(norms[2], 6),
        "norm_g100": _r(norms[3], 6),
        "norm_g_joint": _r(nj, 6),
        "grad_cancellation_ratio": _r(cancel),
        "cos_gjoint_g10": _r(cos_gj[0]),
        "cos_gjoint_g25": _r(cos_gj[1]),
        "cos_gjoint_g50": _r(cos_gj[2]),
        "cos_gjoint_g100": _r(cos_gj[3]),
        "proj_gjoint_on_g10": _r(proj_gj[0], 6),
        "proj_gjoint_on_g25": _r(proj_gj[1], 6),
        "proj_gjoint_on_g50": _r(proj_gj[2], 6),
        "proj_gjoint_on_g100": _r(proj_gj[3], 6),
        "cos_adamw_descent_g10": _r(cos_ad[0]),
        "cos_adamw_descent_g25": _r(cos_ad[1]),
        "cos_adamw_descent_g50": _r(cos_ad[2]),
        "cos_adamw_descent_g100": _r(cos_ad[3]),
        "adamw_dL_10": _r(dl_ad[0], 8),
        "adamw_dL_25": _r(dl_ad[1], 8),
        "adamw_dL_50": _r(dl_ad[2], 8),
        "adamw_dL_100": _r(dl_ad[3], 8),
    }


def run_optimization_arm(
    arm: str,
    seed: int,
    X_tr_stack: np.ndarray,
    X_va_by_S: Dict[int, np.ndarray],
    grams_tr_by_S: Dict[int, Dict[str, Any]],
    grams_va_by_S: Dict[int, Dict[str, Any]],
    tr_sp: Dict[str, Any],
    va_sp: Dict[str, Any],
    a_tr_by_S: Dict[int, np.ndarray],
    a_va_by_S: Dict[int, np.ndarray],
    tr_eval_cache: FastPrefixEvalCache,
    va_eval_cache: FastPrefixEvalCache,
    M_B3: np.ndarray,
    *,
    t0_ref_init_preds: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Train one Phase 4-1 optimization arm (T0..T4) on Equal-Energy A-only for 400 steps."""
    D = X_tr_stack.shape[1]
    K = 36
    n_tr = len(tr_sp["file_name"])
    n_va = len(va_sp["file_name"])

    X_tr_S = {
        S: torch.from_numpy(X_tr_stack[i * n_tr : (i + 1) * n_tr].astype(np.float32))
        for i, S in enumerate(PREFIX_GRID)
    }
    X_va_S = {S: torch.from_numpy(X_va_by_S[S].astype(np.float32)) for S in PREFIX_GRID}

    def _to_tensors(gmap: Dict[int, Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        out = {}
        for S in PREFIX_GRID:
            g = gmap[S]
            out[S] = {
                "G": torch.from_numpy(g["G"].astype(np.float32)),
                "r": torch.from_numpy(g["r"].astype(np.float32)),
                "c_mean": float(np.sum(g["c"]) / max(g["total_pts"], 1)),
                "scale": 1.0 / max(float(g["total_pts"]), 1.0),
                "pts": int(g["total_pts"]),
            }
        return out

    gtr_t = _to_tensors(grams_tr_by_S)
    gva_t = _to_tensors(grams_va_by_S)
    tot_tr_pts = sum(gtr_t[S]["pts"] for S in PREFIX_GRID)
    tot_va_pts = sum(gva_t[S]["pts"] for S in PREFIX_GRID)

    if arm in ("T0", "T1", "T2"):
        weights = [float(gtr_t[S]["pts"]) / tot_tr_pts for S in PREFIX_GRID] if arm == "T0" else [0.25, 0.25, 0.25, 0.25]
        with isolated_cpu_seed(seed):
            net: nn.Module = SharedHeadMLP(D, 64, K)
    elif arm == "T3":
        weights = [float(gtr_t[S]["pts"]) / tot_tr_pts for S in PREFIX_GRID]
        with isolated_cpu_seed(seed):
            t0_tmp = SharedHeadMLP(D, 64, K)
        net = MultiHeadPrefixMLP(D, 64, K, n_heads=4)
        net.init_from_shared(t0_tmp)
        del t0_tmp
    elif arm == "T4":
        weights = [float(gtr_t[S]["pts"]) / tot_tr_pts for S in PREFIX_GRID]
        with isolated_cpu_seed(seed):
            net = SharedHeadMLP(D, 118, K)
    else:
        raise ValueError(arm)

    n_params = sum(p.numel() for p in net.parameters())

    # Verify T0/T1/T2/T3 exact init parity
    with torch.no_grad():
        init_va_preds = np.concatenate([net(X_va_S[S], i).numpy().astype(np.float64) for i, S in enumerate(PREFIX_GRID)], axis=0)
        if t0_ref_init_preds is not None and arm in ("T1", "T2", "T3"):
            assert np.allclose(init_va_preds, t0_ref_init_preds, atol=1e-6), f"{arm} init diverged from T0!"

    opt = torch.optim.AdamW(net.parameters(), lr=MLP_LR, weight_decay=float(MLP_WEIGHT_DECAY))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MLP_STEPS, eta_min=1e-4)
    params_list = list(net.parameters())

    def _task_loss(S_idx: int, S: int, gdict: Dict[int, Dict[str, Any]], xdict: Dict[int, torch.Tensor]) -> torch.Tensor:
        kn = net(xdict[S], S_idx)
        gt = gdict[S]
        quad = (kn.unsqueeze(1) @ gt["G"] @ kn.unsqueeze(2)).sum() * gt["scale"]
        lin = -2.0 * (kn * gt["r"]).sum() * gt["scale"]
        return quad + lin + gt["c_mean"]

    learning_rows: List[Dict[str, Any]] = []
    grad_rows: List[Dict[str, Any]] = []

    def _log_step(step_num: int) -> None:
        net.eval()
        do_mape = (step_num % 10 == 0)
        with torch.no_grad():
            tr_mse_S, va_mse_S = {}, {}
            tr_kn_S, va_kn_S = {}, {}
            for s_idx, S in enumerate(PREFIX_GRID):
                kn_t = net(X_tr_S[S], s_idx)
                kn_v = net(X_va_S[S], s_idx)
                tr_kn_S[S] = kn_t.numpy().astype(np.float64)
                va_kn_S[S] = kn_v.numpy().astype(np.float64)
                gt, gv = gtr_t[S], gva_t[S]
                tr_mse_S[S] = float(((kn_t.unsqueeze(1) @ gt["G"] @ kn_t.unsqueeze(2)).sum() - 2.0 * (kn_t * gt["r"]).sum()) * gt["scale"] + gt["c_mean"])
                va_mse_S[S] = float(((kn_v.unsqueeze(1) @ gv["G"] @ kn_v.unsqueeze(2)).sum() - 2.0 * (kn_v * gv["r"]).sum()) * gv["scale"] + gv["c_mean"])

            tr_mse_all = sum(tr_mse_S[S] * gtr_t[S]["pts"] for S in PREFIX_GRID) / tot_tr_pts
            va_mse_all = sum(va_mse_S[S] * gva_t[S]["pts"] for S in PREFIX_GRID) / tot_va_pts

            for S in PREFIX_GRID:
                if do_mape:
                    t_pm, _, _, _ = tr_eval_cache.eval_mape_chg(tr_kn_S[S], S)
                    v_pm, v_cm, v_pc, v_cc = va_eval_cache.eval_mape_chg(va_kn_S[S], S)
                else:
                    t_pm = v_pm = v_cm = v_pc = v_cc = float("nan")
                learning_rows.append({
                    "arm": arm, "seed": seed, "step": step_num, "S": str(S),
                    "train_pt_mse": round(tr_mse_S[S], 7),
                    "val_pt_mse": round(va_mse_S[S], 7),
                    "train_pt_mape_pct": round(t_pm, 5) if math.isfinite(t_pm) else float("nan"),
                    "val_pt_mape_pct": round(v_pm, 5) if math.isfinite(v_pm) else float("nan"),
                    "val_cell_mape_pct": round(v_cm, 5) if math.isfinite(v_cm) else float("nan"),
                    "val_cell_chg_mse": round(v_cc, 7) if math.isfinite(v_cc) else float("nan"),
                })

            if do_mape:
                # ALL_S exact pooled point MSE/MAPE at 10-step checkpoint
                t_pm_list, v_pm_list, v_cm_list, v_cc_list = [], [], [], []
                t_ap_tot, v_ap_tot = 0, 0
                t_ap_sum, v_ap_sum = 0.0, 0.0
                for S in PREFIX_GRID:
                    tpm, _, _, _ = tr_eval_cache.eval_mape_chg(tr_kn_S[S], S)
                    vpm, vcm, _, vcc = va_eval_cache.eval_mape_chg(va_kn_S[S], S)
                    w_t = tr_eval_cache.S_data[S]["tot_ape_pts"]
                    w_v = va_eval_cache.S_data[S]["tot_ape_pts"]
                    t_ap_sum += (tpm / 100.0) * w_t
                    t_ap_tot += w_t
                    v_ap_sum += (vpm / 100.0) * w_v
                    v_ap_tot += w_v
                    v_cm_list.append(vcm)
                    v_cc_list.append(vcc)
                t_pm_all = 100.0 * t_ap_sum / max(t_ap_tot, 1)
                v_pm_all = 100.0 * v_ap_sum / max(v_ap_tot, 1)
                v_cm_all = float(np.mean(v_cm_list))
                v_cc_all = float(np.mean(v_cc_list))
            else:
                t_pm_all = v_pm_all = v_cm_all = v_cc_all = float("nan")
            learning_rows.append({
                "arm": arm, "seed": seed, "step": step_num, "S": "ALL_S",
                "train_pt_mse": round(tr_mse_all, 7),
                "val_pt_mse": round(va_mse_all, 7),
                "train_pt_mape_pct": round(t_pm_all, 5) if math.isfinite(t_pm_all) else float("nan"),
                "val_pt_mape_pct": round(v_pm_all, 5) if math.isfinite(v_pm_all) else float("nan"),
                "val_cell_mape_pct": round(v_cm_all, 5) if math.isfinite(v_cm_all) else float("nan"),
                "val_cell_chg_mse": round(v_cc_all, 7) if math.isfinite(v_cc_all) else float("nan"),
            })
        net.train()

    _log_step(0)

    for st in range(MLP_STEPS):
        need_log = st in GRAD_LOG_STEPS
        need_pcgrad = (arm == "T2")

        if need_pcgrad or need_log:
            # Compute exact unweighted task gradients for S in {10, 25, 50, 100}
            task_full_grads: List[torch.Tensor] = []
            task_hid_grads: List[torch.Tensor] = []
            task_head_grads: List[torch.Tensor] = []
            for s_idx, S in enumerate(PREFIX_GRID):
                opt.zero_grad(set_to_none=True)
                ls = _task_loss(s_idx, S, gtr_t, X_tr_S)
                ls.backward()
                g_full = torch.cat([
                    (p.grad.detach().clone().ravel() if p.grad is not None else torch.zeros_like(p).ravel())
                    for p in params_list
                ])
                task_full_grads.append(g_full)
                g_hid = torch.cat([net.fc1.weight.grad.detach().clone().ravel(), net.fc1.bias.grad.detach().clone().ravel()])
                task_hid_grads.append(g_hid)
                if arm == "T3":
                    hd = net.heads[s_idx]
                    g_hd = torch.cat([hd.weight.grad.detach().clone().ravel(), hd.bias.grad.detach().clone().ravel()])
                else:
                    g_hd = torch.cat([net.fc2.weight.grad.detach().clone().ravel(), net.fc2.bias.grad.detach().clone().ravel()])
                task_head_grads.append(g_hd)

            if need_pcgrad:
                rng = np.random.default_rng(seed * 10000 + st)
                g_joint_full = apply_pcgrad(task_full_grads, weights, rng)
            else:
                g_joint_full = sum(float(w) * g for w, g in zip(weights, task_full_grads))

            # Assign g_joint_full back into p.grad identically before clip_grad_norm_ & opt.step()
            opt.zero_grad(set_to_none=True)
            off = 0
            for p in params_list:
                sz = p.numel()
                p.grad = g_joint_full[off : off + sz].view_as(p).clone()
                off += sz

            if need_log:
                hid_sz = net.fc1.weight.numel() + net.fc1.bias.numel()
                g_joint_hid = g_joint_full[:hid_sz].clone()
                g_joint_head = g_joint_full[hid_sz:].clone()
                theta_before = torch.cat([p.detach().clone().ravel() for p in params_list])
        else:
            opt.zero_grad(set_to_none=True)
            total_loss = sum(float(weights[s_idx]) * _task_loss(s_idx, S, gtr_t, X_tr_S) for s_idx, S in enumerate(PREFIX_GRID))
            total_loss.backward()

        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()

        if need_log:
            with torch.no_grad():
                theta_after = torch.cat([p.detach().clone().ravel() for p in params_list])
            delta_theta = theta_after - theta_before
            hid_sz = net.fc1.weight.numel() + net.fc1.bias.numel()
            dt_hid = delta_theta[:hid_sz]
            dt_head = delta_theta[hid_sz:]
            grad_rows.append(_compute_scope_grad_row(
                arm, st, seed, "shared_hidden", task_hid_grads, g_joint_hid, dt_hid, weights, disjoint_heads=False
            ))
            grad_rows.append(_compute_scope_grad_row(
                arm, st, seed, "output_head", task_head_grads, g_joint_head, dt_head, weights, disjoint_heads=(arm == "T3")
            ))

        _log_step(st + 1)

    # Final pre-registered step-400 evaluations (strictly via evaluate_delta_at_S_exact!)
    net.eval()
    val_evals_by_S: Dict[int, Dict[str, Any]] = {}
    tr_evals_by_S: Dict[int, Dict[str, Any]] = {}
    with torch.no_grad():
        for s_idx, S in enumerate(PREFIX_GRID):
            kv = net(X_va_S[S], s_idx).numpy().astype(np.float64)
            kt = net(X_tr_S[S], s_idx).numpy().astype(np.float64)
            val_evals_by_S[S] = evaluate_delta_at_S_exact(kv @ M_B3, va_sp, a_va_by_S[S], S)
            tr_evals_by_S[S] = evaluate_delta_at_S_exact(kt @ M_B3, tr_sp, a_tr_by_S[S], S)
            # Assert step-400 fast cache parity
            pm_fast, cm_fast, _, cc_fast = va_eval_cache.eval_mape_chg(kv, S)
            assert abs(pm_fast - val_evals_by_S[S]["overall"]["point_mape_pct"]) < 1e-8
            assert abs(cm_fast - val_evals_by_S[S]["overall"]["cell_mape_pct"]) < 1e-8
            assert abs(cc_fast - val_evals_by_S[S]["overall"]["cell_change_mse"]) < 1e-11

    return {
        "arm": arm,
        "seed": seed,
        "n_params": n_params,
        "init_va_preds": init_va_preds,
        "val_evals_by_S": val_evals_by_S,
        "tr_evals_by_S": tr_evals_by_S,
        "learning_rows": learning_rows,
        "grad_rows": grad_rows,
    }


def summarize_overfit_trajectory(learning_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute best-val step vs step-400 degradation and async overfitting onset per (arm, seed, S)."""
    by_key: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for r in learning_rows:
        by_key.setdefault((r["arm"], int(r["seed"]), str(r["S"])), []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for (arm, seed, S_lbl), rows in sorted(by_key.items()):
        rows.sort(key=lambda x: int(x["step"]))
        # MSE at every step 0..400
        vmse = [float(r["val_pt_mse"]) for r in rows]
        tmse = [float(r["train_pt_mse"]) for r in rows]
        steps = [int(r["step"]) for r in rows]
        best_idx = int(np.argmin(vmse))
        best_step = steps[best_idx]
        best_mse = vmse[best_idx]
        fin_mse = vmse[-1]
        deg_mse = fin_mse - best_mse
        deg_mse_pct = 100.0 * deg_mse / max(best_mse, 1e-12)

        # 10-step MAPE trajectory
        rows10 = [r for r in rows if math.isfinite(float(r["val_pt_mape_pct"]))]
        vmapes = [float(r["val_pt_mape_pct"]) for r in rows10]
        b_m_idx = int(np.argmin(vmapes))
        best_m_step = int(rows10[b_m_idx]["step"])
        best_mape = vmapes[b_m_idx]
        fin_mape = vmapes[-1]

        # First 10-step checkpoint strictly after best_step where train_mse dropped while val_mse rose above best_mse
        async_start = -1
        for k in range(1, len(rows10)):
            st_k = int(rows10[k]["step"])
            if st_k > best_step and float(rows10[k]["train_pt_mse"]) < float(rows10[k - 1]["train_pt_mse"]) and float(rows10[k]["val_pt_mse"]) > float(rows10[k - 1]["val_pt_mse"]):
                async_start = st_k
                break

        summary_rows.append({
            "arm": arm,
            "seed": seed,
            "S": S_lbl,
            "best_val_mse_step": best_step,
            "best_val_mse": round(best_mse, 7),
            "final_val_mse_400": round(fin_mse, 7),
            "final_minus_best_mse": round(deg_mse, 7),
            "val_mse_degrad_pct": round(deg_mse_pct, 2),
            "best_val_mape_step10": best_m_step,
            "best_val_mape_pct": round(best_mape, 5),
            "final_val_mape_400_pct": round(fin_mape, 5),
            "final_minus_best_mape_pp": round(fin_mape - best_mape, 5),
            "async_overfit_start_step": async_start,
        })
    return summary_rows
