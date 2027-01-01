"""Bootstrap, Bonferroni simultaneous intervals, decision rules, and compact SVG plotting."""
from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 2026
ANON_GROUP_SEED = 20261231
ALPHA_FAMILY = 0.025
COMPARISONS_PER_FAMILY = 7
BONF_LO = ALPHA_FAMILY / (2.0 * COMPARISONS_PER_FAMILY)       # 0.025 / 14
BONF_HI = 1.0 - BONF_LO                                       # 1 - 0.025 / 14
MIN_GROUPS = 20
MIN_DOMAINS = 3
MIN_FOLDS = 4
MIN_REL_GAIN = 0.05
MIN_P_DIR_GAIN_PP = 3.0
MIN_FOLD_WINS = 4


def make_anon_group_map(groups: Sequence[int] | np.ndarray, seed: int = ANON_GROUP_SEED) -> Dict[int, str]:
    uniq = np.unique(np.asarray(groups, dtype=np.int64))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    return {int(uniq[old]): f"G{new:03d}" for new, old in enumerate(perm)}


def paired_cluster_bonferroni_bootstrap(
    unit_base_loss: np.ndarray,     # [G, C] group mean MSE (P) or cluster sum SSE (T)
    unit_cand_loss: np.ndarray,     # [G, C]
    unit_weights: np.ndarray,       # [G] 1.0 for P (group-equal) or n_cells_in_group for T (cell-equal)
    *,
    mode: str,                      # "P_group_eq" | "T_cell_eq"
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, np.ndarray]:
    """Shared multinomial resampling of aging_condition_id clusters across all C contrasts in a family."""
    b_l = np.asarray(unit_base_loss, dtype=np.float64)
    c_l = np.asarray(unit_cand_loss, dtype=np.float64)
    w_g = np.asarray(unit_weights, dtype=np.float64)
    G, C = b_l.shape
    assert c_l.shape == (G, C) and w_g.shape == (G,) and G >= 2
    assert np.all(np.isfinite(b_l)) and np.all(np.isfinite(c_l)) and np.all(w_g > 0.0)
    gain_g = b_l - c_l

    if mode == "P_group_eq":
        point_base = b_l.mean(axis=0)
        point_cand = c_l.mean(axis=0)
        point_gain = gain_g.mean(axis=0)
    elif mode == "T_cell_eq":
        tot_w = float(w_g.sum())
        point_base = b_l.sum(axis=0) / tot_w
        point_cand = c_l.sum(axis=0) / tot_w
        point_gain = gain_g.sum(axis=0) / tot_w
    else:
        raise ValueError(f"Unknown bootstrap mode: {mode}")

    rng = np.random.default_rng(seed)
    draws_gain = np.empty((n_boot, C), dtype=np.float64)
    draws_rel = np.empty((n_boot, C), dtype=np.float64)
    for st in range(0, n_boot, 1000):
        ed = min(n_boot, st + 1000)
        freq = rng.multinomial(G, np.full(G, 1.0 / float(G)), size=ed - st).astype(np.float64)
        if mode == "P_group_eq":
            den = np.full(ed - st, float(G), dtype=np.float64)
        else:
            den = freq @ w_g
        bg = (freq @ b_l) / den[:, None]
        gg = (freq @ gain_g) / den[:, None]
        draws_gain[st:ed] = gg
        with np.errstate(divide="ignore", invalid="ignore"):
            draws_rel[st:ed] = np.where(np.abs(bg) > 1e-12, gg / bg, np.nan)

    ci95 = np.quantile(draws_gain, [0.025, 0.975], axis=0)
    ci_bonf = np.quantile(draws_gain, [BONF_LO, BONF_HI], axis=0)
    with np.errstate(invalid="ignore"):
        rel_ci95 = np.nanquantile(draws_rel, [0.025, 0.975], axis=0)
        rel_bonf = np.nanquantile(draws_rel, [BONF_LO, BONF_HI], axis=0)
        point_rel = np.where(np.abs(point_base) > 1e-12, point_gain / point_base, np.nan)

    return {
        "base_mse": point_base,
        "cand_mse": point_cand,
        "gain": point_gain,
        "rel_gain": point_rel,
        "ci95_lo": ci95[0],
        "ci95_hi": ci95[1],
        "bonf_lo": ci_bonf[0],
        "bonf_hi": ci_bonf[1],
        "rel_ci95_lo": rel_ci95[0],
        "rel_ci95_hi": rel_ci95[1],
        "rel_bonf_lo": rel_bonf[0],
        "rel_bonf_hi": rel_bonf[1],
    }


def compute_family_from_group_records(
    records: Mapping[str, Mapping[str, Mapping[str, Any]]],  # arm -> anon_group -> dict
    contrasts: Sequence[Mapping[str, Any]],
    *,
    task: str,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute primary 7-contrast table strictly sorted ascending by anon_group."""
    mode = "P_group_eq" if task == "P" else "T_cell_eq"
    needed_arms = sorted({str(c[k]) for c in contrasts for k in ("base", "candidate")})
    missing_arms = [a for a in needed_arms if a not in records or not records[a]]
    if missing_arms:
        return [], {"status": "MISSING_ARMS", "missing_arms": missing_arms, "n_groups": 0, "n_domains": 0, "n_folds": 0}

    common = sorted(set.intersection(*(set(records[a].keys()) for a in needed_arms)))
    if len(common) < 2:
        return [], {"status": "INSUFFICIENT_GROUPS", "missing_arms": [], "n_groups": len(common), "n_domains": 0, "n_folds": 0}

    ref_a = needed_arms[0]
    domains = np.array([str(records[ref_a][g]["domain"]) for g in common])
    folds = np.array([int(records[ref_a][g]["fold"]) for g in common], dtype=np.int64)
    w_g = np.array([float(records[ref_a][g]["n_units"]) for g in common], dtype=np.float64)
    G = len(common)
    C = len(contrasts)

    base_mat = np.zeros((G, C), dtype=np.float64)
    cand_mat = np.zeros((G, C), dtype=np.float64)
    for ci, c in enumerate(contrasts):
        ba, ca = str(c["base"]), str(c["candidate"])
        for gi, g in enumerate(common):
            base_mat[gi, ci] = float(records[ba][g]["loss_sum"] if task == "T" else records[ba][g]["loss_mean"])
            cand_mat[gi, ci] = float(records[ca][g]["loss_sum"] if task == "T" else records[ca][g]["loss_mean"])

    bs = paired_cluster_bonferroni_bootstrap(base_mat, cand_mat, w_g, mode=mode, n_boot=n_boot, seed=seed)
    uniq_d = sorted(set(domains.tolist()))
    uniq_f = sorted(set(folds.tolist()))

    rows: List[Dict[str, Any]] = []
    for ci, c in enumerate(contrasts):
        ba, ca = str(c["base"]), str(c["candidate"])
        bv = base_mat[:, ci]
        cv = cand_mat[:, ci]
        gv = bv - cv

        def _agg(mask: np.ndarray) -> float:
            if not mask.any():
                return float("nan")
            return float(gv[mask].mean()) if task == "P" else float(gv[mask].sum() / w_g[mask].sum())

        fold_gains = {f: _agg(folds == f) for f in uniq_f}
        folds_pos = sum(1 for f in uniq_f if math.isfinite(fold_gains[f]) and fold_gains[f] > 0.0)
        lodo = [(_agg(domains != d), d) for d in uniq_d if (domains != d).any()]
        min_lodo = min(x[0] for x in lodo) if lodo else float("nan")
        max_lodo = max(x[0] for x in lodo) if lodo else float("nan")
        loco = [(_agg(np.arange(G) != idx_g)) for idx_g in range(G)] if G > 1 else [float("nan")]
        min_loco, max_loco = min(loco), max(loco)
        dom_no_snl = _agg(domains != "SNL")
        dom_no_rwth = _agg(domains != "RWTH")
        dom_no_both = _agg((domains != "SNL") & (domains != "RWTH"))

        # Direction gain pp (P only)
        if task == "P":
            d_diffs = []
            for g in common:
                db = records[ba][g].get("dir_all_mean")
                dc = records[ca][g].get("dir_all_mean")
                if db is not None and dc is not None and math.isfinite(float(db)) and math.isfinite(float(dc)):
                    d_diffs.append((float(dc) - float(db)) * 100.0)
            dir_gain_pp = float(np.mean(d_diffs)) if d_diffs else float("nan")
        else:
            dir_gain_pp = float("nan")

        bonf_lo = float(bs["bonf_lo"][ci])
        bonf_hi = float(bs["bonf_hi"][ci])
        gain_pt = float(bs["gain"][ci])
        supported = bool(math.isfinite(bonf_lo) and bonf_lo > 0.0)
        lodo_flip = bool(len(lodo) >= 2 and gain_pt > 0.0 and min_lodo <= 0.0) or bool(len(lodo) >= 2 and gain_pt < 0.0 and max_lodo >= 0.0)
        rel_g = float(bs["rel_gain"][ci]) if math.isfinite(float(bs["rel_gain"][ci])) else float("nan")
        rel_bonf_hi = float(bs["rel_bonf_hi"][ci]) if math.isfinite(float(bs["rel_bonf_hi"][ci])) else float("nan")
        ex5 = bool(math.isfinite(rel_bonf_hi) and rel_bonf_hi < MIN_REL_GAIN)

        rows.append({
            "task": task,
            "contrast_id": int(c["id"]),
            "base": ba,
            "candidate": ca,
            "n_groups": G,
            "n_units": int(w_g.sum()) if task == "T" else int(sum(records[ba][g]["n_pairs"] for g in common)),
            "n_domains": len(uniq_d),
            "n_nonempty_folds": len(uniq_f),
            "base_mse_x1e6": float(bs["base_mse"][ci]),
            "cand_mse_x1e6": float(bs["cand_mse"][ci]),
            "gain_mse_x1e6": gain_pt,
            "rel_gain_pct": rel_g * 100.0 if math.isfinite(rel_g) else float("nan"),
            "dir_gain_pp": dir_gain_pp,
            "ci95_lo": float(bs["ci95_lo"][ci]),
            "ci95_hi": float(bs["ci95_hi"][ci]),
            "bonf_lo": bonf_lo,
            "bonf_hi": bonf_hi,
            "rel_ci95_lo_pct": float(bs["rel_ci95_lo"][ci]) * 100.0 if math.isfinite(float(bs["rel_ci95_lo"][ci])) else float("nan"),
            "rel_ci95_hi_pct": float(bs["rel_ci95_hi"][ci]) * 100.0 if math.isfinite(float(bs["rel_ci95_hi"][ci])) else float("nan"),
            "rel_bonf_hi_pct": rel_bonf_hi * 100.0 if math.isfinite(rel_bonf_hi) else float("nan"),
            "folds_positive": int(folds_pos),
            "min_lodo_gain": min_lodo,
            "max_lodo_gain": max_lodo,
            "min_loco_gain": min_loco,
            "max_loco_gain": max_loco,
            "gain_no_SNL": dom_no_snl,
            "gain_no_RWTH": dom_no_rwth,
            "gain_no_SNL_RWTH": dom_no_both,
            "supported_bonf": supported,
            "lodo_sign_flip": lodo_flip,
            "ex5_excluded": ex5,
            **{f"fold_{f}_gain": fold_gains.get(f, float("nan")) for f in range(5)},
        })

    return rows, {"status": "OK", "missing_arms": [], "n_groups": G, "n_domains": len(uniq_d), "n_folds": len(uniq_f)}


def evaluate_decision(
    p_rows: Sequence[Mapping[str, Any]],
    t_rows: Sequence[Mapping[str, Any]],
    p_cov: Mapping[str, Any],
    t_cov: Mapping[str, Any],
    *,
    t_fold0_exact_flip: bool = False,
    t_fold0_exact_checked: bool = False,
) -> Dict[str, Any]:
    def _eval_one(task: str, rows: Sequence[Mapping[str, Any]], cov: Mapping[str, Any]) -> Dict[str, Any]:
        g_ok = int(cov.get("groups", 0)) >= MIN_GROUPS
        d_ok = int(cov.get("domains", 0)) >= MIN_DOMAINS
        f_ok = int(cov.get("folds", 0)) >= MIN_FOLDS
        cov_ok = bool(g_ok and d_ok and f_ok)
        if not cov_ok:
            return {
                "task": task,
                "status": "INSUFFICIENT_COVERAGE",
                "coverage_ok": False,
                "coverage": dict(cov),
                "shape_increment_pass": False,
                "direction_clue_pass": False,
                "fragile": False,
                "fragile_reasons": [],
            }
        by_id = {int(r["contrast_id"]): r for r in rows}
        if not all(cid in by_id for cid in range(1, 8)):
            return {
                "task": task,
                "status": "INCOMPLETE_CONTRASTS",
                "coverage_ok": True,
                "coverage": dict(cov),
                "shape_increment_pass": False,
                "direction_clue_pass": False,
                "fragile": False,
                "fragile_reasons": [],
            }
        c1, c2, c3, c4, c5, c6, c7 = (by_id[i] for i in range(1, 8))
        req_fw = MIN_FOLD_WINS if int(c1["n_nonempty_folds"]) >= 5 else int(c1["n_nonempty_folds"])
        dir_ok = True if task == "T" else (math.isfinite(float(c1["dir_gain_pp"])) and float(c1["dir_gain_pp"]) >= MIN_P_DIR_GAIN_PP)
        shape_pass = bool(
            bool(c1["supported_bonf"])
            and bool(c2["supported_bonf"])
            and math.isfinite(float(c1["rel_gain_pct"]))
            and float(c1["rel_gain_pct"]) >= MIN_REL_GAIN * 100.0
            and int(c1["folds_positive"]) >= req_fw
            and dir_ok
        )
        dir_clue = bool(bool(c6["supported_bonf"]) and bool(c7["supported_bonf"]))
        fragile_reasons: List[str] = []
        if bool(c1["lodo_sign_flip"]):
            fragile_reasons.append("c1_leave_one_domain_out_sign_flip")
        if bool(c2["lodo_sign_flip"]):
            fragile_reasons.append("c2_leave_one_domain_out_sign_flip")
        if task == "T" and t_fold0_exact_flip:
            fragile_reasons.append("T_fold0_exact_kernel_sign_flip")
        fragile = bool(fragile_reasons)
        status = "FRAGILE" if (shape_pass and fragile) else ("PASS_SHAPE_INCREMENT" if shape_pass else "NOT_CONFIRMED")
        return {
            "task": task,
            "status": status,
            "coverage_ok": True,
            "coverage": dict(cov),
            "shape_increment_pass": shape_pass,
            "direction_clue_pass": dir_clue,
            "axis_U_beats_VZ": bool(c3["supported_bonf"]),
            "axis_U_beats_QV": bool(c4["supported_bonf"]),
            "add1_beats_concat": bool(c5["supported_bonf"]),
            "c1_ex5_excluded": bool(c1["ex5_excluded"]),
            "c2_ex5_excluded": bool(c2["ex5_excluded"]),
            "fragile": fragile,
            "fragile_reasons": fragile_reasons,
            **({"t_fold0_exact_checked": bool(t_fold0_exact_checked), "t_fold0_exact_flip": bool(t_fold0_exact_flip)} if task == "T" else {}),
        }

    p_dec = _eval_one("P", p_rows, p_cov)
    t_dec = _eval_one("T", t_rows, t_cov)
    if p_dec["shape_increment_pass"] and t_dec["shape_increment_pass"]:
        overall = "BOTH_TASKS_SUPPORTED_FRAGILE" if (p_dec["fragile"] or t_dec["fragile"]) else "BOTH_TASKS_SUPPORTED"
    elif t_dec["shape_increment_pass"]:
        overall = "T_ONLY_SUPPORTED_FRAGILE" if t_dec["fragile"] else "T_ONLY_SUPPORTED"
    elif p_dec["shape_increment_pass"]:
        overall = "P_ONLY_LIMITED_TO_WITHIN_CONDITION"
    else:
        overall = "NO_VERIFIED_SHAPE_INCREMENT"
    return {
        "overall_verdict": overall,
        "alpha_family": ALPHA_FAMILY,
        "comparisons_per_family": COMPARISONS_PER_FAMILY,
        "bonferroni_quantiles": [BONF_LO, BONF_HI],
        "P": p_dec,
        "T": t_dec,
    }


def _svg_escape(s: str) -> str:
    return html.escape(str(s), quote=True)


def render_fig1_axes_fusion_svg(p_rows: Sequence[Mapping[str, Any]], t_rows: Sequence[Mapping[str, Any]]) -> str:
    """Compact 2-panel forest plot: 7 preregistered contrasts (Gain = Base - Cand, Bonferroni + 95% CI)."""
    W, H = 980, 420
    labels = {
        1: "1. B - A(U)",
        2: "2. X - A(U)",
        3: "3. A(VZ) - A(U)",
        4: "4. A(QV) - A(U)",
        5: "5. Concat - Add1",
        6: "6. X+M - R",
        7: "7. S(swap) - R",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="11">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="490" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#111">W7-W10 预注册七项主对照（正值 = 候选改善，粗线 95% CI，细线 Bonferroni 族内同时区间）</text>',
    ]
    panels = [
        ("P：同工况 Near 组等权 MSE×10⁶ 改善", p_rows, 150, 455),
        ("T：全轨迹电芯等权 MSE×10⁶ 改善", t_rows, 625, 930),
    ]
    for title, rows, x0, x1 in panels:
        xm = 0.5 * (x0 + x1)
        lines.append(f'<text x="{xm:.1f}" y="52" text-anchor="middle" font-size="12" font-weight="bold" fill="#222">{_svg_escape(title)}</text>')
        lines.append(f'<rect x="{x0}" y="66" width="{x1-x0}" height="295" fill="#fafafa" stroke="#d0d7de"/>')
        by_id = {int(r["contrast_id"]): r for r in rows}
        vals = []
        for r in rows:
            for k in ("bonf_lo", "bonf_hi", "gain_mse_x1e6"):
                v = float(r[k])
                if math.isfinite(v):
                    vals.append(v)
        if not vals:
            lines.append(f'<text x="{xm:.1f}" y="215" text-anchor="middle" fill="#777">无足够覆盖 / 不可拟合</text>')
            continue
        vmin = min(0.0, min(vals))
        vmax = max(0.0, max(vals))
        span = max(vmax - vmin, 1.0)
        lo = vmin - 0.12 * span
        hi = vmax + 0.12 * span

        def _sx(v: float) -> float:
            return x0 + (v - lo) / (hi - lo) * (x1 - x0)

        zx = _sx(0.0)
        lines.append(f'<line x1="{zx:.1f}" y1="66" x2="{zx:.1f}" y2="361" stroke="#444" stroke-dasharray="4,3" stroke-width="1"/>')
        for tk in np.linspace(lo, hi, 5):
            tx = _sx(float(tk))
            lines.append(f'<line x1="{tx:.1f}" y1="361" x2="{tx:.1f}" y2="366" stroke="#666"/>')
            lines.append(f'<text x="{tx:.1f}" y="380" text-anchor="middle" font-size="10" fill="#555">{tk:.1f}</text>')
        for idx, cid in enumerate(range(1, 8)):
            yy = 92 + idx * 38
            if x0 < 300:
                lines.append(f'<text x="{x0-8}" y="{yy+4}" text-anchor="end" font-size="11" fill="#222">{_svg_escape(labels[cid])}</text>')
            r = by_id.get(cid)
            if r is None:
                continue
            pt = float(r["gain_mse_x1e6"])
            b0, b1 = float(r["bonf_lo"]), float(r["bonf_hi"])
            c0, c1 = float(r["ci95_lo"]), float(r["ci95_hi"])
            col = "#1a7f37" if bool(r["supported_bonf"]) else ("#cf222e" if b1 < 0.0 else "#0969da")
            lines.append(f'<line x1="{_sx(b0):.1f}" y1="{yy}" x2="{_sx(b1):.1f}" y2="{yy}" stroke="{col}" stroke-width="1.6"/>')
            lines.append(f'<line x1="{_sx(c0):.1f}" y1="{yy}" x2="{_sx(c1):.1f}" y2="{yy}" stroke="{col}" stroke-width="4.2" opacity="0.55"/>')
            lines.append(f'<circle cx="{_sx(pt):.1f}" cy="{yy}" r="4" fill="{col}"/>')
    lines.append('<text x="490" y="405" text-anchor="middle" font-size="10" fill="#555">注：绿=Bonferroni下界&gt;0，蓝=跨零未确认，红=Bonferroni上界&lt;0。区间仅反映既定OOF工况簇抽样波动。</text>')
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_fig2_domain_horizon_coverage_svg(
    cov_rows: Sequence[Mapping[str, Any]],
    t_band_rows: Sequence[Mapping[str, Any]],
    p_dom_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Compact 2-panel SVG: (left) W8 matched coverage by domain & S, (right) T 4-band & P domain gains."""
    W, H = 980, 420
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="11">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="490" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#111">W8 盲覆盖率与逐跨度/逐域贡献（Contrast #1: B vs AddCV(X, U)）</text>',
    ]
    # Left panel: domain coverage heatmap S=10,25,50,100
    lines.append('<text x="235" y="52" text-anchor="middle" font-size="12" font-weight="bold" fill="#222">左：分域×前缀匹配覆盖率（%，盲审计）</text>')
    doms = sorted({str(r["domain"]) for r in cov_rows if str(r["domain"]) != "ALL_578"})
    prefixes = [10, 25, 50, 100]
    cov_map = {(str(r["domain"]), int(r["S"])): float(r["matched_pct_prim"]) for r in cov_rows if str(r["domain"]) != "ALL_578"}
    lx0, ly0, cw, ch = 120, 74, 72, 26
    for si, S in enumerate(prefixes):
        lines.append(f'<text x="{lx0 + si*cw + cw/2:.1f}" y="{ly0-8}" text-anchor="middle" font-size="11" fill="#333">S={S}</text>')
    for di, d in enumerate(doms):
        yy = ly0 + di * ch
        lines.append(f'<text x="{lx0-8}" y="{yy + 17}" text-anchor="end" font-size="10" fill="#222">{_svg_escape(d)}</text>')
        for si, S in enumerate(prefixes):
            pct = cov_map.get((d, S), 0.0)
            g_col = int(round(240 - 1.5 * pct))
            r_col = int(round(245 - 1.9 * pct))
            b_col = int(round(248 - 0.8 * pct))
            fill = f"rgb({max(r_col,20)},{max(g_col,90)},{max(b_col,140)})"
            txt_col = "#fff" if pct >= 65 else "#111"
            lines.append(f'<rect x="{lx0 + si*cw}" y="{yy}" width="{cw-2}" height="{ch-2}" fill="{fill}" stroke="#e1e4e8"/>')
            lines.append(f'<text x="{lx0 + si*cw + (cw-2)/2:.1f}" y="{yy + 16}" text-anchor="middle" font-size="10" fill="{txt_col}">{pct:.1f}%</text>')

    # Right top: T 4-band additive contribution
    lines.append('<text x="720" y="52" text-anchor="middle" font-size="12" font-weight="bold" fill="#222">右上：T 四个预测跨度可加和贡献（MSE×10⁶）</text>')
    rx0, rx1, ry0, ry1 = 530, 930, 68, 200
    lines.append(f'<rect x="{rx0}" y="{ry0}" width="{rx1-rx0}" height="{ry1-ry0}" fill="#fafafa" stroke="#d0d7de"/>')
    bands = ["1-200", "201-500", "501-1000", "1001+"]
    bmap = {str(r["band"]): float(r["contrib_gain_mse_x1e6"]) for r in t_band_rows}
    bvals = [bmap.get(b, 0.0) for b in bands]
    bmax = max(max(abs(v) for v in bvals), 1.0) * 1.25
    by_zero = 0.5 * (ry0 + ry1)
    lines.append(f'<line x1="{rx0}" y1="{by_zero:.1f}" x2="{rx1}" y2="{by_zero:.1f}" stroke="#555" stroke-width="1"/>')
    bw = 56
    for bi, b in enumerate(bands):
        val = bvals[bi]
        bx = rx0 + 35 + bi * 92
        bh = (abs(val) / bmax) * (0.5 * (ry1 - ry0) - 18)
        yy = by_zero - bh if val >= 0 else by_zero
        col = "#1a7f37" if val >= 0 else "#cf222e"
        lines.append(f'<rect x="{bx}" y="{yy:.1f}" width="{bw}" height="{max(bh,1.0):.1f}" fill="{col}" opacity="0.8"/>')
        ty = yy - 4 if val >= 0 else yy + bh + 12
        lines.append(f'<text x="{bx+bw/2:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="10" fill="#111">{val:+.2f}</text>')
        lines.append(f'<text x="{bx+bw/2:.1f}" y="{ry1+14}" text-anchor="middle" font-size="10" fill="#333">{b}</text>')

    # Right bottom: P domain contribution
    lines.append('<text x="720" y="238" text-anchor="middle" font-size="12" font-weight="bold" fill="#222">右下：P 各域贡献（组等权加权分解，MSE×10⁶）</text>')
    py0, py1 = 250, 380
    lines.append(f'<rect x="{rx0}" y="{py0}" width="{rx1-rx0}" height="{py1-py0}" fill="#fafafa" stroke="#d0d7de"/>')
    if p_dom_rows:
        pvals = [float(r["contrib_gain_mse_x1e6"]) for r in p_dom_rows]
        pmax = max(max(abs(v) for v in pvals), 0.1) * 1.3
        pz = 0.5 * (py0 + py1)
        lines.append(f'<line x1="{rx0}" y1="{pz:.1f}" x2="{rx1}" y2="{pz:.1f}" stroke="#555" stroke-width="1"/>')
        step = (rx1 - rx0 - 20) / max(len(p_dom_rows), 1)
        for pi, r in enumerate(p_dom_rows):
            val = float(r["contrib_gain_mse_x1e6"])
            bx = rx0 + 10 + pi * step + 4
            w_bar = max(step - 10, 12)
            bh = (abs(val) / pmax) * (0.5 * (py1 - py0) - 20)
            yy = pz - bh if val >= 0 else pz
            col = "#1a7f37" if val >= 0 else "#cf222e"
            lines.append(f'<rect x="{bx:.1f}" y="{yy:.1f}" width="{w_bar:.1f}" height="{max(bh,1.0):.1f}" fill="{col}" opacity="0.8"/>')
            ty = yy - 4 if val >= 0 else yy + bh + 11
            lines.append(f'<text x="{bx+w_bar/2:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="9" fill="#111">{val:+.2f}</text>')
            lines.append(f'<text x="{bx+w_bar/2:.1f}" y="{py1+13}" text-anchor="middle" font-size="9" fill="#333">{_svg_escape(str(r["domain"]))}</text>')
    else:
        lines.append(f'<text x="730" y="320" text-anchor="middle" fill="#777">无可用 P 分域贡献</text>')

    lines.append("</svg>\n")
    return "\n".join(lines)
