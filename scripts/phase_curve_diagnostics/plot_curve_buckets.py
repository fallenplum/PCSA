#!/usr/bin/env python3
"""Phase Curve-Diagnostics Module 3: Render 5 High-DPI (300 DPI) Multi-Panel Curve Diagnostic Figures.

Reads val_curves_pack.npz (strictly VAL_183, test_accessed=False) and outputs to reports/phase_curve_diagnostics/figures/:
  1. bucket1_mamba_wins.png           (Top-8: 4 Stanford_2 + 4 non-Stanford_2 by MSE(G7)-MSE(A0), S=100)
  2. bucket2_mlp_wins.png             (Top-8 by MSE(A0)-MSE(G7) covering Tongji/CALCE/MATR, S=100)
  3. bucket3_seed_instability.png     (Top-6 by A0 5-seed SD incl. Stanford_270, with all 5 individual seed thin lines!)
  4. bucket4_both_fail.png            (Top-6 by avg(A0, G7) incl. ISU-ILCC_G49C1, S=100)
  5. special_2cells_all_prefixes.png  (Stanford_270 & ISU-ILCC_G49C1 across ALL 4 prefixes S in {10, 25, 50, 100})
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Consistent, publication-grade colorblind-friendly palette
COL_TRUE = "#111111"
COL_A0 = "#1f77b4"      # Blue: A0 (Mamba2)
COL_G7 = "#d62728"      # Red: G7 (Pointwise MLP)
COL_G2 = "#2ca02c"      # Green: G2 (w/o 4-Region)
COL_G3 = "#ff7f0e"      # Orange: G3 (w/o 4-Stats)
SEED_COLS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]


def _short_cell_label(fn: str) -> str:
    return fn.replace(".pkl", "").replace("Stanford_Nova_Regular_", "Stanford_").replace("ISU-ILCC_", "ISU_")


def _plot_cell_panel(
    ax: plt.Axes,
    pack: Any,
    ci: int,
    si: int,
    *,
    show_individual_a0_seeds: bool = False,
    show_g2_g3: bool = True,
    title_mode: str = "standard",
) -> None:
    S = int(pack["prefix_grid"][si])
    fn = str(pack["file_name"][ci])
    ds = str(pack["dataset"][ci])
    eol = int(pack["eol_cycle"][ci])
    rc = bool(pack["right_censored"][ci])
    y_true = pack["soh_target"][ci].astype(np.float64)
    y_val = pack["soh_label_valid"][ci].astype(bool)
    anc = float(pack["anchor_va"][ci, si])
    edeg = float(pack["early_abs_deg"][ci, si]) * 100.0

    # Valid true SOH cycles up to eol
    max_c = min(len(y_true), eol)
    vc = np.nonzero(y_val[:max_c])[0] + 1
    ax.plot(vc, y_true[vc - 1], color=COL_TRUE, lw=2.0, label="True SOH", zorder=5)

    # Future prediction grid h = 1 .. (max_c - S)
    h_len = max(1, max_c - S)
    x_fut = np.arange(S + 1, S + h_len + 1, dtype=np.int64)

    def _pred_curves(key: str) -> np.ndarray:
        # [5, h_len]
        d = pack[f"{key}_deltas"][:, ci, si, :h_len].astype(np.float64)
        return anc + d

    a0_c = _pred_curves("A0")
    g7_c = _pred_curves("G7")
    g2_c = _pred_curves("G2")
    g3_c = _pred_curves("G3")

    a0_m, a0_sd = a0_c.mean(axis=0), a0_c.std(axis=0, ddof=1)
    g7_m, g7_sd = g7_c.mean(axis=0), g7_c.std(axis=0, ddof=1)

    if show_individual_a0_seeds:
        seeds = [int(s) for s in pack["seeds"]]
        for s_i, sd in enumerate(seeds):
            ms_sd = float(pack["A0_by_S_mse"][s_i, ci, si])
            lw = 1.6 if (s_i == 0 and ms_sd > 5000) else 1.0
            alpha = 0.95 if (s_i == 0 and ms_sd > 5000) else 0.70
            ax.plot(x_fut, a0_c[s_i], color=SEED_COLS[s_i], lw=lw, alpha=alpha, ls="-", label=f"A0 s{sd} ({ms_sd:.0f})")
        ax.plot(x_fut, g7_m, color="#222222", lw=1.6, ls="--", label="G7 MLP mean", zorder=4)
    else:
        ax.fill_between(x_fut, a0_m - a0_sd, a0_m + a0_sd, color=COL_A0, alpha=0.18, zorder=2)
        ax.plot(x_fut, a0_m, color=COL_A0, lw=1.8, label="A0 Mamba2 (±SD)", zorder=4)

        ax.fill_between(x_fut, g7_m - g7_sd, g7_m + g7_sd, color=COL_G7, alpha=0.16, zorder=2)
        ax.plot(x_fut, g7_m, color=COL_G7, lw=1.8, label="G7 MLP (±SD)", zorder=4)

        if show_g2_g3:
            ax.plot(x_fut, g2_c.mean(axis=0), color=COL_G2, lw=1.2, ls="--", alpha=0.85, label="G2 w/o 4-Reg")
            ax.plot(x_fut, g3_c.mean(axis=0), color=COL_G3, lw=1.2, ls=":", alpha=0.90, label="G3 w/o 4-Stat")

    ax.axvline(S, color="#777777", lw=1.1, ls="--", zorder=1)

    a0_mse = float(pack["A0_by_S_mse"][:, ci, si].mean())
    g7_mse = float(pack["G7_by_S_mse"][:, ci, si].mean())
    a0_pool = float(pack["A0_cell_mse_by_seed"][:, ci].mean())
    g7_pool = float(pack["G7_cell_mse_by_seed"][:, ci].mean())
    rc_tag = " [RC]" if rc else ""

    if title_mode == "prefix":
        ax.set_title(
            f"{_short_cell_label(fn)} ({ds}) | S={S}\n"
            f"|ΔSOH_early|={edeg:.2f}% | A0={a0_mse:.0f}, G7={g7_mse:.0f} (×1e-6)",
            fontsize=8.5, pad=4,
        )
    else:
        ax.set_title(
            f"{_short_cell_label(fn)} [{ds}, EOL={eol}{rc_tag}]\n"
            f"S={S}: |ΔSOH|={edeg:.2f}% | A0={a0_pool:.0f} vs G7={g7_pool:.0f} (×1e-6)",
            fontsize=8.5, pad=4,
        )

    # Sensible y-limits without clipping true curve or reasonable preds
    y_min = max(0.45, min(float(np.min(y_true[vc - 1])) - 0.04, float(np.percentile(a0_m, 2)) - 0.03, float(np.percentile(g7_m, 2)) - 0.03))
    y_max = min(1.08, max(float(np.max(y_true[vc - 1])) + 0.03, 1.02))
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(0, max_c * 1.02)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=7.5)
    ax.set_xlabel("Cycle", fontsize=8)
    ax.set_ylabel("SOH", fontsize=8)


def _render_bucket_grid(
    pack: Any,
    cells: Sequence[int],
    si: int,
    nrows: int,
    ncols: int,
    suptitle: str,
    out_png: Path,
    *,
    show_individual_a0_seeds: bool = False,
) -> None:
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.3 * nrows), dpi=300)
    axes_flat = np.asarray(axes).reshape(-1)
    for k, ax in enumerate(axes_flat):
        if k < len(cells):
            _plot_cell_panel(ax, pack, int(cells[k]), si, show_individual_a0_seeds=show_individual_a0_seeds)
            if show_individual_a0_seeds:
                ax.legend(fontsize=6.3, loc="lower left", framealpha=0.82, ncol=2)
        else:
            ax.axis("off")

    if not show_individual_a0_seeds:
        handles, labels = axes_flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=5, fontsize=9, frameon=True)
        fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.925])
    else:
        fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.992)
        fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_png} ({out_png.stat().st_size / 1024:.1f} KB)", flush=True)


def _render_special_2cells(pack: Any, out_png: Path) -> None:
    special = [int(x) for x in pack["special_cells"]]  # [idx_270, idx_g49]
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 6.8), dpi=300)
    for row_i, ci in enumerate(special):
        is_270 = "270" in str(pack["file_name"][ci])
        for si in range(4):
            ax = axes[row_i, si]
            _plot_cell_panel(
                ax, pack, ci, si,
                show_individual_a0_seeds=is_270,
                show_g2_g3=(not is_270),
                title_mode="prefix",
            )
            if si == 0:
                ax.legend(fontsize=6.5, loc="lower left", framealpha=0.85, ncol=(2 if is_270 else 1))
    fig.suptitle(
        "Special Case Deep Dive Across All 4 Prefixes (S = 10, 25, 50, 100)\n"
        "Top: Stanford_270 (A0 5 Individual Seeds vs G7 Mean) | Bottom: ISU_G49C1 (A0/G7/G2/G3 Means)",
        fontsize=12, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_png} ({out_png.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 5 Phase Curve-Diagnostics 300-DPI bucket PNGs")
    ap.add_argument("--pack", type=str, required=True, help="Path to val_curves_pack.npz")
    ap.add_argument("--fig-dir", type=str, default="reports/phase_curve_diagnostics/figures")
    args = ap.parse_args()

    pack = np.load(args.pack, allow_pickle=False)
    assert bool(pack["test_accessed"][0]) is False
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # S=100 (si=3) primary view for the 4 bucket grids
    _render_bucket_grid(
        pack, pack["bucket1_cells"], si=3, nrows=2, ncols=4,
        suptitle="Bucket 1: Mamba2 (A0) Largest Wins over Pointwise MLP (G7) — Top-4 Stanford_2 + Top-4 Non-Stanford_2 (S=100)",
        out_png=fig_dir / "bucket1_mamba_wins.png",
    )
    _render_bucket_grid(
        pack, pack["bucket2_mlp_wins"] if "bucket2_mlp_wins" in pack else pack["bucket2_cells"], si=3, nrows=2, ncols=4,
        suptitle="Bucket 2: Pointwise MLP (G7) Largest Wins over Mamba2 (A0) — Covering Tongji / CALCE / MATR (S=100)",
        out_png=fig_dir / "bucket2_mlp_wins.png",
    )
    _render_bucket_grid(
        pack, pack["bucket3_cells"], si=3, nrows=2, ncols=3,
        suptitle="Bucket 3: Mamba2 (A0) Highest 5-Seed Instability (incl. Stanford_270) — All 5 Individual Seed Trajectories (S=100)",
        out_png=fig_dir / "bucket3_seed_instability.png",
        show_individual_a0_seeds=True,
    )
    _render_bucket_grid(
        pack, pack["bucket4_cells"], si=3, nrows=2, ncols=3,
        suptitle="Bucket 4: Both Mamba2 (A0) & Pointwise MLP (G7) Fail (incl. ISU_G49C1) — Unobserved Knee / Anomaly Diagnosis (S=100)",
        out_png=fig_dir / "bucket4_both_fail.png",
    )
    _render_special_2cells(pack, fig_dir / "special_2cells_all_prefixes.png")
    print("[PLOT_BUCKETS_DONE] All 5 300-DPI PNGs rendered cleanly!", flush=True)


if __name__ == "__main__":
    main()
