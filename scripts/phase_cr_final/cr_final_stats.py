"""CR-Final statistical inference: shared-draw paired cluster x seed bootstrap, studentized max-t simultaneous CIs,
horizon/domain/LOO diagnostics, multi-module verdicts, 3 pure-Python SVGs, and offline anonymous verifier."""
from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.phase_cr_probe.stats_and_report import (
    BAND_NAMES,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CORE_7,
    OTHER_6,
    PREFIXES,
    SEEDS,
    _reduce_cell_from_prefix,
    loso_loco_ranges,
    sha256_file,
    write_csv,
)

NON_ENDPOINT_WEIGHTS: Tuple[str, ...] = ("w25", "w50", "w75", "smooth", "reverse", "H200", "H500", "H1000")
REQUIRED_GRID_BRANCHES: Tuple[str, ...] = (
    "P0", "P0-pool", "P1", "P2", "P4", "GL4", "GL7",
    "R1", "R2", "R4", "R8", "R4-Recent", "Rand4_0", "Rand4_1", "Rand4_2",
    "T1", "T2", "T4", "T8", "T4-Recent", "Local", "A0",
)


def make_shared_bootstrap_weights(
    groups: np.ndarray,
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    n_seeds: int = 5,
) -> Dict[str, Any]:
    """Generate shared cluster (with replacement) x seed (with replacement) multinomial weights ONCE."""
    rng = np.random.default_rng(seed)
    uniq_g, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    g = len(uniq_g)
    seed_w = rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=n_draws) / float(n_seeds)  # [B, 5]
    cluster_w = rng.multinomial(g, np.full(g, 1.0 / g), size=n_draws).astype(np.float64)              # [B, G]
    denom = cluster_w @ cnt.astype(np.float64)                                                        # [B]
    return {"uniq_g": uniq_g, "inv": inv, "cnt": cnt, "seed_w": seed_w, "cluster_w": cluster_w, "denom": denom}


def bootstrap_draws_from_shared(x_cs: np.ndarray, bw: Dict[str, Any]) -> np.ndarray:
    """Compute [B] bootstrap draw means for a [N, 5] paired array using shared weights."""
    g = len(bw["uniq_g"])
    ns = x_cs.shape[1]
    totals = np.zeros((g, ns), dtype=np.float64)
    np.add.at(totals, bw["inv"], x_cs)
    n_draws = bw["seed_w"].shape[0]
    draws = np.zeros(n_draws, dtype=np.float64)
    cw = bw["cluster_w"]
    sw = bw["seed_w"]
    den = bw["denom"]
    for st in range(0, n_draws, 1000):
        ed = min(n_draws, st + 1000)
        num = cw[st:ed] @ totals  # [chunk, ns]
        draws[st:ed] = np.sum(sw[st:ed] * num, axis=1) / den[st:ed]
    return draws


def paired_stat_summary(
    x_cs: np.ndarray,         # [N, 5] gain = control - candidate
    ctrl_cs: np.ndarray,      # [N, 5] control MSE
    bw: Dict[str, Any],
    *,
    draws: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Summary stats + bootstrap draws for one paired contrast [N, 5]."""
    assert np.all(np.isfinite(x_cs))
    if draws is None:
        draws = bootstrap_draws_from_shared(x_cs, bw)
    per_seed = x_cs.mean(axis=0)
    pt = float(per_seed.mean())
    ctrl_m = float(ctrl_cs.mean())
    cell_mean = x_cs.mean(axis=1)
    ci95 = np.quantile(draws, [0.025, 0.975])
    sd_b = float(draws.std(ddof=1))
    return {
        "gain": pt,
        "ctrl_mse": ctrl_m,
        "rel_drop_pct": 100.0 * pt / ctrl_m if abs(ctrl_m) > 1e-12 else float("nan"),
        "ci95_lo": float(ci95[0]),
        "ci95_hi": float(ci95[1]),
        "boot_se": sd_b,
        "is_identity": bool(sd_b < 1e-12 and abs(pt) < 1e-12),
        "seeds_positive": int((per_seed > 0.0).sum()),
        "cells_positive": int((cell_mean > 0.0).sum()),
        "n_cells": int(x_cs.shape[0]),
        "cell_gain_median": float(np.median(cell_mean)),
        "s7": float(per_seed[0]),
        "s42": float(per_seed[1]),
        "s123": float(per_seed[2]),
        "s2024": float(per_seed[3]),
        "s3407": float(per_seed[4]),
        "draws": draws,
    }


def compute_family_max_t(
    items: Dict[str, Dict[str, Any]],  # contrast_name -> paired_stat_summary output
) -> Tuple[float, Dict[str, Dict[str, Any]]]:
    """Studentized max-t 95% two-sided simultaneous CIs and add-one adjusted p-values.
    Zero-variance identity items are marked IDENTITY and excluded from the max statistic.
    """
    active = [k for k, v in items.items() if not v["is_identity"] and v["boot_se"] > 1e-12]
    out: Dict[str, Dict[str, Any]] = {}
    if not active:
        for k, v in items.items():
            out[k] = {
                "sim95_lo": v["gain"], "sim95_hi": v["gain"], "p_adj": 1.0, "c_crit": 0.0,
                "classification": "IDENTITY",
            }
        return 0.0, out

    n_draws = items[active[0]]["draws"].shape[0]
    t_mat = np.zeros((n_draws, len(active)), dtype=np.float64)
    for j, k in enumerate(active):
        v = items[k]
        t_mat[:, j] = np.abs((v["draws"] - v["gain"]) / v["boot_se"])
    t_max = t_mat.max(axis=1)  # [B]
    c_crit = float(np.quantile(t_max, 0.95))

    for k, v in items.items():
        if k not in active:
            out[k] = {
                "sim95_lo": v["gain"], "sim95_hi": v["gain"], "p_adj": 1.0, "c_crit": c_crit,
                "classification": "IDENTITY",
            }
            continue
        lo = v["gain"] - c_crit * v["boot_se"]
        hi = v["gain"] + c_crit * v["boot_se"]
        t_obs = abs(v["gain"]) / v["boot_se"]
        p_adj = float((1 + int(np.sum(t_max >= t_obs))) / (n_draws + 1))
        if lo > 0.0 and v["seeds_positive"] >= 4:
            cls = "SUPPORTED"
        elif hi < 0.0:
            cls = "REVERSE_EVIDENCE"
        else:
            cls = "INSUFFICIENT"
        out[k] = {
            "sim95_lo": float(lo), "sim95_hi": float(hi),
            "p_adj": p_adj, "c_crit": c_crit,
            "classification": cls,
        }
    return c_crit, out


def classify_verdicts(
    fam_A: Dict[str, Dict[str, Any]],
    fam_B: Dict[str, Dict[str, Any]],
    fam_C: Dict[str, Dict[str, Any]],
    fam_D: Optional[Dict[str, Dict[str, Any]]],
    edf_match_dir_ok: Dict[str, bool],
    incomplete_reasons: List[str],
    *,
    t_available: bool,
) -> Dict[str, Any]:
    if incomplete_reasons:
        return {
            "overall_status": "INCOMPLETE",
            "incomplete_reasons": incomplete_reasons,
            "shared_query_memory": "INCOMPLETE",
            "low_rank_R_chain": "INCOMPLETE",
            "low_rank_T_chain": "INCOMPLETE",
            "net_increment_smooth": {},
            "end_to_end_candidate": False,
        }

    e1a_ok = fam_A["E1a"]["classification"] == "SUPPORTED"
    e1b_ok = fam_A["E1b"]["classification"] == "SUPPORTED"
    if e1a_ok and e1b_ok:
        sq_verdict = "SUPPORTED_SHARED_QUERY_ENHANCES_FULL_RECURRENCE"
    elif fam_C["smooth_P2_vs_P0"]["classification"] == "SUPPORTED":
        sq_verdict = "READOUT_ONLY_SUPPORTED_NOT_RECURRENCE"
    elif fam_A["E1a"]["classification"] == "REVERSE_EVIDENCE" or fam_A["E1b"]["classification"] == "REVERSE_EVIDENCE":
        sq_verdict = "REVERSE_EVIDENCE"
    else:
        sq_verdict = "HOLD_INSUFFICIENT"

    e2a_ok = fam_A["E2a"]["classification"] == "SUPPORTED"
    e2b_ok = fam_A["E2b"]["classification"] == "SUPPORTED"
    r4_edf_ok = bool(edf_match_dir_ok.get("R4", False))
    if e2a_ok and e2b_ok and r4_edf_ok:
        r_verdict = "SUPPORTED_LOW_RANK_REF_READOUT"
    elif e2a_ok and e2b_ok and not r4_edf_ok:
        r_verdict = "CAPACITY_CONFOUNDED_EDF_MISMATCH"
    elif fam_A["E2a"]["classification"] == "REVERSE_EVIDENCE" or fam_A["E2b"]["classification"] == "REVERSE_EVIDENCE":
        r_verdict = "REVERSE_EVIDENCE"
    else:
        r_verdict = "HOLD_INSUFFICIENT"

    if not t_available or fam_D is None:
        t_verdict = "NATIVE-NOT-AVAILABLE"
        t_cand_ok = False
    else:
        t_raw_ok = (fam_D["raw_T4_vs_T16"]["classification"] == "SUPPORTED") and (
            fam_D["raw_T4_vs_TRand4mean"]["classification"] == "SUPPORTED"
        )
        t_sm_ok = all(
            fam_D[k]["classification"] == "SUPPORTED"
            for k in ("Net_T4_smooth", "Abs_T4_smooth", "smooth_T4_vs_T16", "smooth_T4_vs_TRand4mean")
        )
        t_edf_ok = bool(edf_match_dir_ok.get("T4", False))
        t_cand_ok = bool(t_raw_ok and t_sm_ok and t_edf_ok)
        if t_cand_ok:
            t_verdict = "SUPPORTED_LOW_RANK_NATIVE_CANDIDATE"
        elif t_raw_ok and not t_edf_ok:
            t_verdict = "CAPACITY_CONFOUNDED_EDF_MISMATCH"
        elif any(fam_D[k]["classification"] == "REVERSE_EVIDENCE" for k in ("raw_T4_vs_T16", "raw_T4_vs_TRand4mean")):
            t_verdict = "REVERSE_EVIDENCE"
        else:
            t_verdict = "HOLD_INSUFFICIENT"

    net_summary = {}
    for br in ("P2", "GL4", "P0", "Local", "R4", "A0"):
        nc = fam_B[f"Net_{br}_smooth"]["classification"]
        ac = fam_B[f"Abs_{br}_smooth"]["classification"]
        if nc == "SUPPORTED" and ac == "SUPPORTED":
            lbl = "SUPPORTED_NET_AND_ABS"
        elif nc == "SUPPORTED":
            lbl = "NET_ONLY_VS_M0"
        elif ac == "SUPPORTED":
            lbl = "ABS_ONLY_VS_G7"
        elif nc == "REVERSE_EVIDENCE" or ac == "REVERSE_EVIDENCE":
            lbl = "REVERSE_EVIDENCE"
        else:
            lbl = "INSUFFICIENT"
        net_summary[br] = {"net_cls": nc, "abs_cls": ac, "combined": lbl}
    if t_available and fam_D is not None:
        nc = fam_D["Net_T4_smooth"]["classification"]
        ac = fam_D["Abs_T4_smooth"]["classification"]
        net_summary["T4"] = {
            "net_cls": nc,
            "abs_cls": ac,
            "combined": "SUPPORTED_NET_AND_ABS" if (nc == "SUPPORTED" and ac == "SUPPORTED") else (
                "NET_ONLY_VS_M0" if nc == "SUPPORTED" else ("REVERSE_EVIDENCE" if (nc == "REVERSE_EVIDENCE" or ac == "REVERSE_EVIDENCE") else "INSUFFICIENT")
            ),
        }

    r4_cand_ok = (
        e2a_ok and e2b_ok and r4_edf_ok
        and fam_B["Net_R4_smooth"]["classification"] == "SUPPORTED"
        and fam_B["Abs_R4_smooth"]["classification"] == "SUPPORTED"
        and fam_C["smooth_R4_vs_R16"]["classification"] == "SUPPORTED"
        and fam_C["smooth_R4_vs_Rand4mean"]["classification"] == "SUPPORTED"
    )
    e2e_cand = bool(r4_cand_ok or t_cand_ok)
    overall = "GO_CANDIDATE" if e2e_cand else "HOLD"
    return {
        "overall_status": overall,
        "incomplete_reasons": [],
        "shared_query_memory": sq_verdict,
        "low_rank_R_chain": r_verdict,
        "low_rank_T_chain": t_verdict,
        "net_increment_smooth": net_summary,
        "r4_end_to_end_candidate": r4_cand_ok,
        "t4_end_to_end_candidate": t_cand_ok,
        "end_to_end_candidate": e2e_cand,
        "edf_match_direction_ok": edf_match_dir_ok,
        "stage2_launched": False,
        "val_accessed": False,
        "test_accessed": False,
    }


def render_cr_final_svgs(
    report_dir: Path,
    raw_arm_stats: Dict[str, Dict[str, float]],   # arm -> {"mse": ..., "edf": ...}
    fam_A_rows: Dict[str, Dict[str, Any]],
    fam_B_rows: Dict[str, Dict[str, Any]],
    fam_D_rows: Optional[Dict[str, Dict[str, Any]]],
) -> None:
    """Render 3 dependency-free crisp SVG figures."""
    # Fig 1: Equal-width rank curves vs EDF (R-chain & T-chain) + P2 / P0 / Rand4
    r_pts = [(k, f"R{k}", raw_arm_stats[f"R{k}"]["edf"], raw_arm_stats[f"R{k}"]["mse"]) for k in (1, 2, 4, 8, 16) if f"R{k}" in raw_arm_stats]
    t_pts = [(k, f"T{k}", raw_arm_stats[f"T{k}"]["edf"], raw_arm_stats[f"T{k}"]["mse"]) for k in (1, 2, 4, 8, 16) if f"T{k}" in raw_arm_stats]
    extra_pts = [(nm, raw_arm_stats[nm]["edf"], raw_arm_stats[nm]["mse"]) for nm in ("P2", "GL4", "P4", "M0") if nm in raw_arm_stats]
    all_x = [p[2] for p in r_pts + t_pts] + [p[1] for p in extra_pts]
    all_y = [p[3] for p in r_pts + t_pts] + [p[2] for p in extra_pts]
    x0, x1 = min(all_x) * 0.9, max(all_x) * 1.05
    y0, y1 = min(all_y) - 25.0, max(all_y) + 25.0

    def sx1(v: float) -> float:
        return 90.0 + (v - x0) / max(x1 - x0, 1e-9) * 780.0

    def sy1(v: float) -> float:
        return 275.0 - (v - y0) / max(y1 - y0, 1e-9) * 200.0

    svg1 = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="340" viewBox="0 0 960 340">',
        '<rect width="960" height="340" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">CR-Final 实验二：等维读出误差 vs 预测头 EDF (Train_578, λ=0.01)</text>',
        '<text x="24" y="52" font-size="12" fill="#475569">蓝线=参考查询 Rk，橙线=原生逐点 Tk，菱形=P2/GL4/P4/M0 参照；横轴为真实带权多输出 EDF</text>',
        '<line x1="90" y1="275" x2="870" y2="275" stroke="#64748b" stroke-width="1.2"/>',
        '<line x1="90" y1="75" x2="90" y2="275" stroke="#64748b" stroke-width="1.2"/>',
    ]
    if r_pts:
        path_r = " ".join(f"{sx1(p[2]):.1f},{sy1(p[3]):.1f}" for p in r_pts)
        svg1.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="2.5" points="{path_r}"/>')
        for k, nm, ed, ms in r_pts:
            svg1.append(f'<circle cx="{sx1(ed):.1f}" cy="{sy1(ms):.1f}" r="4.5" fill="#0284c7"/>')
            svg1.append(f'<text x="{sx1(ed):.1f}" y="{sy1(ms)-9:.1f}" font-size="10" text-anchor="middle" fill="#0369a1">{nm}</text>')
    if t_pts:
        path_t = " ".join(f"{sx1(p[2]):.1f},{sy1(p[3]):.1f}" for p in t_pts)
        svg1.append(f'<polyline fill="none" stroke="#d97706" stroke-width="2.5" points="{path_t}"/>')
        for k, nm, ed, ms in t_pts:
            svg1.append(f'<circle cx="{sx1(ed):.1f}" cy="{sy1(ms):.1f}" r="4.5" fill="#d97706"/>')
            svg1.append(f'<text x="{sx1(ed):.1f}" y="{sy1(ms)+15:.1f}" font-size="10" text-anchor="middle" fill="#b45309">{nm}</text>')
    for nm, ed, ms in extra_pts:
        cx, cy = sx1(ed), sy1(ms)
        svg1.append(f'<polygon points="{cx:.1f},{cy-5:.1f} {cx+5:.1f},{cy:.1f} {cx:.1f},{cy+5:.1f} {cx-5:.1f},{cy:.1f}" fill="#0f766e"/>')
        svg1.append(f'<text x="{cx+7:.1f}" y="{cy+4:.1f}" font-size="10" fill="#0f766e">{nm}</text>')
    svg1.append(f'<text x="82" y="{sy1(y0):.1f}" font-size="10" text-anchor="end" fill="#475569">{y0:.0f}</text>')
    svg1.append(f'<text x="82" y="{sy1(y1)+4:.1f}" font-size="10" text-anchor="end" fill="#475569">{y1:.0f}</text>')
    svg1.append(f'<text x="90" y="294" font-size="10" fill="#475569">{x0:.0f}</text>')
    svg1.append(f'<text x="870" y="294" font-size="10" text-anchor="end" fill="#475569">{x1:.0f}</text>')
    svg1.append('<text x="480" y="318" font-size="12" text-anchor="middle" fill="#334155">条件预测头有效自由度 (EDF)</text>')
    svg1.append('</g></svg>')
    (report_dir / "fig_rank_edf.svg").write_text("\n".join(svg1) + "\n", encoding="utf-8")

    # Fig 2: Exp 1 2x2 interaction (P1, P4, P2, GL4) + Family A CIs
    bars = [("P1 (q_self, 全写)", "P1"), ("P4 (q_self, 近4)", "P4"), ("P2 (全局 μ, 全写)", "P2"), ("GL4 (全局 μ, 近4)", "GL4")]
    bvals = [raw_arm_stats[k]["mse"] for _, k in bars if k in raw_arm_stats]
    ymin2, ymax2 = min(bvals) - 40.0, max(bvals) + 40.0

    def sy2(v: float) -> float:
        return 250.0 - (v - ymin2) / max(ymax2 - ymin2, 1e-9) * 165.0

    svg2 = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="330" viewBox="0 0 960 330">',
        '<rect width="960" height="330" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">CR-Final 实验一：全局查询 × 记忆窗口 2×2 交互 (Train_578, ×10⁶)</text>',
        '<text x="24" y="52" font-size="12" fill="#475569">越低越好；右侧显示 Family A 同时 95% 区间（正值表示后者优于前者）</text>',
    ]
    bcols2 = ("#64748b", "#94a3b8", "#0f766e", "#0284c7")
    for idx, (lbl, k) in enumerate(bars):
        v = raw_arm_stats[k]["mse"]
        bx = 75 + idx * 115
        yt = sy2(v)
        svg2.append(f'<rect x="{bx}" y="{yt:.1f}" width="72" height="{250.0-yt:.1f}" fill="{bcols2[idx]}"/>')
        svg2.append(f'<text x="{bx+36}" y="{yt-6:.1f}" font-size="11" text-anchor="middle">{v:.1f}</text>')
        svg2.append(f'<text x="{bx+36}" y="272" font-size="10" text-anchor="middle">{k}</text>')
    # Right panel: E1a, E1b, E2a, E2b simultaneous 95% CIs
    a_keys = [("E1a: GL4−P2", "E1a"), ("E1b: 差中差", "E1b"), ("E2a: R16−R4", "E2a"), ("E2b: Rand4−R4", "E2b")]
    ax_vals = [0.0]
    for _, k in a_keys:
        r = fam_A_rows[k]
        ax_vals.extend([r["sim95_lo"], r["sim95_hi"]])
    ax0, ax1 = min(ax_vals) - 20.0, max(ax_vals) + 20.0

    def sx2(v: float) -> float:
        return 620.0 + (v - ax0) / max(ax1 - ax0, 1e-9) * 260.0

    svg2.append(f'<line x1="{sx2(0):.1f}" y1="88" x2="{sx2(0):.1f}" y2="255" stroke="#64748b" stroke-dasharray="4,3"/>')
    for idx, (lbl, k) in enumerate(a_keys):
        r = fam_A_rows[k]
        yy = 112 + idx * 38
        col = "#0f766e" if r["sim95_lo"] > 0 else ("#b91c1c" if r["sim95_hi"] < 0 else "#475569")
        svg2.append(f'<text x="530" y="{yy+4}" font-size="11">{lbl}</text>')
        svg2.append(f'<line x1="{sx2(r["sim95_lo"]):.1f}" y1="{yy}" x2="{sx2(r["sim95_hi"]):.1f}" y2="{yy}" stroke="{col}" stroke-width="3"/>')
        svg2.append(f'<circle cx="{sx2(r["gain"]):.1f}" cy="{yy}" r="4.5" fill="{col}"/>')
        svg2.append(f'<text x="890" y="{yy+4}" font-size="10" fill="{col}">{r["gain"]:+.1f}</text>')
    svg2.append('<text x="275" y="302" font-size="11" text-anchor="middle" fill="#475569">原始轨迹 MSE (×10⁶)</text>')
    svg2.append('<text x="750" y="302" font-size="11" text-anchor="middle" fill="#475569">主族 A 同时 95% 区间</text>')
    svg2.append('</g></svg>')
    (report_dir / "fig_e1_interaction.svg").write_text("\n".join(svg2) + "\n", encoding="utf-8")

    # Fig 3: Net(X, smooth) vs G7+M0 & Abs(X, smooth) vs G7 with Family B/D simultaneous 95% CIs
    entries = []
    for br in ("P2", "GL4", "P0", "Local", "R4", "A0"):
        entries.append((f"{br} Net", fam_B_rows[f"Net_{br}_smooth"], "#0284c7"))
        entries.append((f"{br} Abs", fam_B_rows[f"Abs_{br}_smooth"], "#0f766e"))
    if fam_D_rows is not None and "Net_T4_smooth" in fam_D_rows:
        entries.append(("T4 Net", fam_D_rows["Net_T4_smooth"], "#d97706"))
        entries.append(("T4 Abs", fam_D_rows["Abs_T4_smooth"], "#b45309"))
    vx = [0.0]
    for _, r, _ in entries:
        vx.extend([r["sim95_lo"], r["sim95_hi"]])
    vx0, vx1 = min(vx) - 10.0, max(vx) + 10.0

    def sx3(v: float) -> float:
        return 190.0 + (v - vx0) / max(vx1 - vx0, 1e-9) * 650.0

    h3 = 110 + len(entries) * 26
    svg3 = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{h3}" viewBox="0 0 960 {h3}">',
        f'<rect width="960" height="{h3}" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif" fill="#0f172a">',
        '<text x="24" y="30" font-size="18" font-weight="bold">CR-Final 实验三：smooth 同权重下对 G7+M0 (Net) 与 G7 (Abs) 收益 (×10⁶)</text>',
        '<text x="24" y="52" font-size="12" fill="#475569">正值表示候选更好；误差棒为 Family B（T4 为 Family D）同时 95% 区间</text>',
        f'<line x1="{sx3(0):.1f}" y1="68" x2="{sx3(0):.1f}" y2="{h3-35}" stroke="#64748b" stroke-dasharray="4,3" stroke-width="1.5"/>',
    ]
    for idx, (lbl, r, col) in enumerate(entries):
        yy = 82 + idx * 26
        svg3.append(f'<text x="24" y="{yy+4}" font-size="11">{lbl}</text>')
        svg3.append(f'<line x1="{sx3(r["sim95_lo"]):.1f}" y1="{yy}" x2="{sx3(r["sim95_hi"]):.1f}" y2="{yy}" stroke="{col}" stroke-width="2.5"/>')
        svg3.append(f'<circle cx="{sx3(r["gain"]):.1f}" cy="{yy}" r="4" fill="{col}"/>')
        svg3.append(f'<text x="855" y="{yy+4}" font-size="10" fill="{col}">{r["gain"]:+.2f} [{r["sim95_lo"]:+.1f},{r["sim95_hi"]:+.1f}]</text>')
    svg3.append(f'<text x="190" y="{h3-14}" font-size="10" fill="#64748b">{vx0:.1f}</text>')
    svg3.append(f'<text x="840" y="{h3-14}" font-size="10" text-anchor="end" fill="#64748b">{vx1:.1f}</text>')
    svg3.append('</g></svg>')
    (report_dir / "fig_net_vs_m0_smooth.svg").write_text("\n".join(svg3) + "\n", encoding="utf-8")


def verify_from_anonymous_artifacts(report_dir: Path, assignment_csv: Path) -> Dict[str, Any]:
    """Offline independent verifier (ZERO GPU, ZERO raw data, ZERO original IDs).
    Recomputes main means, Family A/B/C/D simultaneous CIs, 4-band sums, Net identity, and verdicts.
    """
    with assignment_csv.open(encoding="utf-8", newline="") as f:
        assign = {int(r["index"]): (r["domain"], int(r["group"]), int(r["fold"])) for r in csv.DictReader(f)}
    assert len(assign) == 578
    domains = np.array([assign[i][0] for i in range(578)])
    groups = np.array([assign[i][1] for i in range(578)], dtype=np.int64)
    assert len(np.unique(groups)) == 271

    # 1) Manifest SHA256 audit
    man = json.loads((report_dir / "manifest.json").read_text(encoding="utf-8"))
    for fn, exp_sha in man["files"].items():
        fp = report_dir / fn
        assert fp.is_file(), f"Missing manifest file: {fn}"
        assert sha256_file(fp) == exp_sha, f"SHA256 mismatch for {fn}"

    # 2) Load anonymous per-(cell, seed) grid MSEs
    seed_to_i = {s: i for i, s in enumerate(SEEDS)}
    grid_cs: Dict[Tuple[str, str], np.ndarray] = {}
    with gzip.open(report_dir / "anon_cr_final_grid.csv.gz", "rt", encoding="utf-8", newline="") as gf:
        for r in csv.DictReader(gf):
            key = (r["branch"], r["weight"])
            if key not in grid_cs:
                grid_cs[key] = np.full((578, 5), np.nan, dtype=np.float64)
            grid_cs[key][int(r["anon_cell"]), seed_to_i[int(r["seed"])]] = float(r["mse_x1e6"])
    for k, arr in grid_cs.items():
        assert np.all(np.isfinite(arr)), f"Missing/NaN entries in anon_cr_final_grid for {k}"

    # 3) Load anonymous per-(cell, seed, S) 4-band stats for raw & smooth verification
    pref_to_i = {p: i for i, p in enumerate(PREFIXES)}
    band_sq: Dict[str, np.ndarray] = {}
    band_n = np.zeros((578, 4, 4), dtype=np.int32)
    row_valid = np.zeros((578, 4), dtype=bool)
    with gzip.open(report_dir / "anon_cr_final_bands.csv.gz", "rt", encoding="utf-8", newline="") as gf:
        for r in csv.DictReader(gf):
            nm = r["series"]
            ci = int(r["anon_cell"])
            zi = seed_to_i[int(r["seed"])]
            si = pref_to_i[int(r["S"])]
            if nm not in band_sq:
                band_sq[nm] = np.zeros((578, 5, 4, 4), dtype=np.float64)
            for bi in range(4):
                band_sq[nm][ci, zi, si, bi] = float(r[f"b{bi}_sq"])
                if nm == "G7" and zi == 0:
                    band_n[ci, si, bi] = int(r[f"b{bi}_n"])
            if nm == "G7" and zi == 0:
                row_valid[ci, si] = True

    assert int(row_valid.sum()) == 2309 and [int(row_valid[:, i].sum()) for i in range(4)] == [578, 578, 575, 578]

    # Verify 4-band sums reproduce grid w100/smooth MSEs
    cnt_p = row_valid.sum(axis=1)
    n_tot = np.maximum(band_n.sum(axis=-1), 1)
    for nm, gkey in [("G7", ("G7", "w0")), ("M0", ("M0", "w100")), ("P2", ("P2", "w100")), ("P2_smooth", ("P2", "smooth"))]:
        if nm in band_sq and gkey in grid_cs:
            c_raw = np.where(row_valid[:, None, :, None], band_sq[nm] / n_tot[:, None, :, None], 0.0)
            re_cs = c_raw.sum(axis=(2, 3)) / cnt_p[:, None]
            np.testing.assert_allclose(re_cs, grid_cs[gkey], atol=1e-4, rtol=1e-7)

    # 4) Independently recompute Families A, B, C, D simultaneous 95% CIs & compare to paired.csv + decision.json
    bw = make_shared_bootstrap_weights(groups, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, n_seeds=5)
    pub_paired = {}
    with (report_dir / "paired.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            pub_paired[(r["family"], r["comparison"])] = r
    dec_pub = json.loads((report_dir / "decision.json").read_text(encoding="utf-8"))

    def _raw(b: str) -> np.ndarray:
        return grid_cs[(b, "w100")]

    def _sm(b: str) -> np.ndarray:
        return grid_cs[(b, "smooth")]

    rand4_raw = (_raw("Rand4_0") + _raw("Rand4_1") + _raw("Rand4_2")) / 3.0
    rand4_sm = (_sm("Rand4_0") + _sm("Rand4_1") + _sm("Rand4_2")) / 3.0

    def _build(def_map: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Dict[str, Any]]:
        out = {}
        for k, (ctrl, cand) in def_map.items():
            out[k] = paired_stat_summary(ctrl - cand, ctrl, bw)
        return out

    famA_raw = _build({
        "E1a": (_raw("GL4"), _raw("P2")),
        "E2a": (_raw("R16"), _raw("R4")),
        "E2b": (rand4_raw, _raw("R4")),
    })
    famA_raw["E1b"] = paired_stat_summary(
        (_raw("GL4") - _raw("P2")) - (_raw("P4") - _raw("P1")),
        _raw("P1"),
        bw,
    )
    famA_raw = {k: famA_raw[k] for k in ("E1a", "E1b", "E2a", "E2b")}
    famB_raw = _build({
        **{f"Net_{b}_smooth": (_sm("M0"), _sm(b)) for b in ("P2", "GL4", "P0", "Local", "R4", "A0")},
        **{f"Abs_{b}_smooth": (_sm("G7"), _sm(b)) for b in ("P2", "GL4", "P0", "Local", "R4", "A0")},
    })
    famC_raw = _build({
        "smooth_P2_vs_GL4": (_sm("GL4"), _sm("P2")),
        "smooth_P2_vs_P0": (_sm("P0"), _sm("P2")),
        "smooth_R4_vs_R16": (_sm("R16"), _sm("R4")),
        "smooth_R4_vs_R4Recent": (_sm("R4-Recent"), _sm("R4")),
        "smooth_R4_vs_Rand4mean": (rand4_sm, _sm("R4")),
    })
    _, fA_sim = compute_family_max_t(famA_raw)
    _, fB_sim = compute_family_max_t(famB_raw)
    _, fC_sim = compute_family_max_t(famC_raw)

    t_avail = ("T4", "w100") in grid_cs and ("T-Rand4_0", "w100") in grid_cs
    fD_sim: Optional[Dict[str, Dict[str, Any]]] = None
    fam_checks = [("A", famA_raw, fA_sim), ("B", famB_raw, fB_sim), ("C", famC_raw, fC_sim)]
    if t_avail:
        trand_raw = (_raw("T-Rand4_0") + _raw("T-Rand4_1") + _raw("T-Rand4_2")) / 3.0
        trand_sm = (_sm("T-Rand4_0") + _sm("T-Rand4_1") + _sm("T-Rand4_2")) / 3.0
        famD_raw = _build({
            "raw_T4_vs_T16": (_raw("T16"), _raw("T4")),
            "raw_T4_vs_TRand4mean": (trand_raw, _raw("T4")),
            "Net_T4_smooth": (_sm("M0"), _sm("T4")),
            "Abs_T4_smooth": (_sm("G7"), _sm("T4")),
            "smooth_T4_vs_T16": (_sm("T16"), _sm("T4")),
            "smooth_T4_vs_T4Recent": (_sm("T4-Recent"), _sm("T4")),
            "smooth_T4_vs_TRand4mean": (trand_sm, _sm("T4")),
        })
        _, fD_sim = compute_family_max_t(famD_raw)
        fam_checks.append(("D", famD_raw, fD_sim))

    for fname, raw_d, sim_d in fam_checks:
        for k in raw_d:
            pr = pub_paired[(fname, k)]
            np.testing.assert_allclose(raw_d[k]["gain"], float(pr["gain"]), atol=1e-4, rtol=1e-7)
            np.testing.assert_allclose(sim_d[k]["sim95_lo"], float(pr["sim95_lo"]), atol=1e-4, rtol=1e-7)
            np.testing.assert_allclose(sim_d[k]["sim95_hi"], float(pr["sim95_hi"]), atol=1e-4, rtol=1e-7)
            assert sim_d[k]["classification"] == pr["classification"], f"{fname}/{k} cls mismatch"

    # Recompute exact identity checks: w=0 identical, R16=P1, T16=P0 (if present)
    np.testing.assert_allclose(grid_cs[("P2", "w0")], grid_cs[("G7", "w0")], atol=1e-6)
    np.testing.assert_allclose(_raw("R16"), _raw("P1"), atol=1e-4)
    if ("T16", "w100") in grid_cs:
        np.testing.assert_allclose(_raw("T16"), _raw("P0"), atol=1e-4)

    # Recompute Net(X, smooth) identity from published net_vs_m0.csv
    with (report_dir / "net_vs_m0.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["weight"] == "smooth":
                t1 = float(r["term1_direction"])
                t2 = float(r["term2_magnitude"])
                net_v = float(r["net_vs_m0"])
                np.testing.assert_allclose(t1 + t2, net_v, atol=1e-3, rtol=1e-6)

    # Recompute decision.json
    re_dec = classify_verdicts(
        fA_sim, fB_sim, fC_sim, fD_sim,
        dec_pub.get("edf_match_direction_ok", {}),
        dec_pub.get("incomplete_reasons", []),
        t_available=t_avail,
    )
    assert re_dec["overall_status"] == dec_pub["overall_status"]
    assert re_dec["shared_query_memory"] == dec_pub["shared_query_memory"]
    assert re_dec["low_rank_R_chain"] == dec_pub["low_rank_R_chain"]
    assert re_dec["low_rank_T_chain"] == dec_pub["low_rank_T_chain"]
    assert re_dec["end_to_end_candidate"] == dec_pub["end_to_end_candidate"]

    return {
        "status": "PASS",
        "overall_status": re_dec["overall_status"],
        "t_available": t_avail,
        "grid_pairs_verified": len(grid_cs),
        "families_verified": [f for f, _, _ in fam_checks],
    }
