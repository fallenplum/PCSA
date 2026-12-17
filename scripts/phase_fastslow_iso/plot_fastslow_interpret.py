#!/usr/bin/env python3
"""Render 300-DPI Interpretability Figures for Phase FastSlow-Iso (ElectroSSM-Iso FS4_Full, s=42).

Outputs to reports/phase_fastslow_iso/figures/:
  1. pa_phaseattn_heatmaps.png : Intra-cycle PA-PhaseAttn weights alpha_{c,m,k} across aging cycles c=1..100
     for Stanford_284 (has rest), HUST_4-7 (NO rest -> graceful full-cycle content attention!), and MATR_b1c41.
  2. ra_expevo_kernels.png     : Cross-cycle RA-ExpEvo continuous exponential-kernel weight curves
     (w1 global drift, w2 endpoint focus, w3_pos - w3_neg continuous differential) across S=100 for 6 cells.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _short_name(fn: str) -> str:
    s = fn.replace(".pkl", "")
    s = s.replace("Stanford_Nova_Regular_", "Stanford_")
    s = s.replace("ISU-ILCC_", "ISU_")
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pack",
        type=str,
        default=r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch\fs4_full_s42_interpret_pack.npz",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=r"d:\develop\patchtst\battery_ai\_eo_ddssm_p1b_preflight\reports\phase_fastslow_iso\figures",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.pack, allow_pickle=False)
    fnames = [str(x) for x in d["file_name"]]
    datasets = [str(x) for x in d["dataset"]]
    cyc_valid = d["cyc_valid"].astype(bool)     # [6, 100]
    step_id = d["step_id"]                      # [6, 100, L]
    alpha_grid = d["alpha_grid"]                # [6, 100, 4, L]
    w1, w2 = d["w1"], d["w2"]                   # [6, 100]
    w3p, w3n = d["w3_pos"], d["w3_neg"]         # [6, 100]

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
    })

    # -------------------------------------------------------------------------
    # Figure 1: PA-PhaseAttn Heatmaps (3 representative cells x 4 phase queries)
    # Rows: [0] Stanford_284, [2] HUST_4-7 (no rest!), [3] MATR_b1c41
    # -------------------------------------------------------------------------
    sel_rows = [0, 2, 3]
    phase_names = [
        "Phase 1: Charge (pi_1)",
        "Phase 2: Rest / Content Fallback (pi_2)",
        "Phase 3: Discharge (pi_3)",
        "Phase 4: Dis. Tail 20% (pi_4)",
    ]
    fig, axes = plt.subplots(len(sel_rows), 4, figsize=(16.5, 9.2), dpi=300)
    for r_i, idx in enumerate(sel_rows):
        cv = cyc_valid[idx]
        c_ids = np.nonzero(cv)[0]
        # Valid token length at median valid cycle
        s_mat = step_id[idx, c_ids]
        max_len = int((s_mat < 3).sum(axis=1).max())
        has_rest = bool((s_mat == 1).any())
        lbl = f"{_short_name(fnames[idx])} [{datasets[idx]}]"
        if not has_rest:
            lbl += " (NO REST)"
        for m in range(4):
            ax = axes[r_i, m]
            A = alpha_grid[idx, c_ids, m, :max_len]  # [n_cyc, max_len]
            vmax = float(np.percentile(A[A > 0], 98)) if (A > 0).any() else 0.05
            im = ax.imshow(
                A,
                aspect="auto",
                origin="lower",
                cmap="magma",
                vmin=0.0,
                vmax=max(vmax, 1e-3),
                extent=[0, max_len, int(c_ids[0]) + 1, int(c_ids[-1]) + 1],
            )
            if r_i == 0:
                ax.set_title(phase_names[m], fontweight="bold")
            if m == 0:
                ax.set_ylabel(f"{lbl}\nCycle c", fontweight="bold")
            if r_i == len(sel_rows) - 1:
                ax.set_xlabel("Intra-cycle Waveform Token k")
            # Mark physical phase boundary (charge->dis) using cycle c_ids[0]
            s0 = s_mat[0, :max_len]
            chg_end = int(np.nonzero(s0 == 0)[0][-1]) if (s0 == 0).any() else -1
            if chg_end > 0:
                ax.axvline(chg_end, color="cyan", ls="--", lw=0.8, alpha=0.7)
            fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)

    fig.suptitle(
        "Fast-Scale PA-PhaseAttn Learned Attention Maps Across Aging Cycles (FS4_Full, seed=42, S=100)\n"
        "Cyan dashed line = Charge/Discharge boundary; HUST_4-7 has NO rest -> Phase 2 degrades gracefully to full-cycle content attention",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    p1 = out_dir / "pa_phaseattn_heatmaps.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {p1} ({p1.stat().st_size / 1024:.1f} KB)")

    # -------------------------------------------------------------------------
    # Figure 2: RA-ExpEvo Cross-Cycle Continuous Kernel Weights (2 x 3 grid)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), dpi=300)
    cycles = np.arange(1, 101)
    for i in range(6):
        ax = axes[i // 3, i % 3]
        cv = cyc_valid[i]
        c_v = cycles[cv]
        ax.plot(c_v, w1[i, cv], color="#1f77b4", lw=2.0, label=r"$w_1$ (Global Drift)")
        ax.plot(c_v, w2[i, cv], color="#d62728", lw=2.0, label=r"$w_2$ (Endpoint Focus)")
        ax.plot(c_v, (w3p[i, cv] - w3n[i, cv]), color="#2ca02c", lw=2.0, ls="-", label=r"$w_3^+ - w_3^-$ (Diff Kernel)")
        ax.axhline(0.0, color="gray", lw=0.8, ls=":")
        ax.set_title(f"{_short_name(fnames[i])} [{datasets[i]}]", fontweight="bold")
        ax.set_xlabel("Cycle c (S=100)")
        ax.set_ylabel("Kernel Weight")
        ax.grid(alpha=0.25)
        if i == 0:
            ax.legend(loc="upper center", frameon=True)

    fig.suptitle(
        "Slow-Scale RA-ExpEvo Learned Continuous Exponential-Kernel Weights Across S=100 (FS4_Full, seed=42)\n"
        "Smooth, content-modulated generalization of global mean, endpoint focus, and continuous early-to-late differential",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    p2 = out_dir / "ra_expevo_kernels.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {p2} ({p2.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
