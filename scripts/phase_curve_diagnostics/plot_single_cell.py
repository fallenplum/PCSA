#!/usr/bin/env python3
"""On-demand single-cell diagnostic plotter verified against real server val_curves_pack.npz schema.

Usage:
  python scripts/phase_curve_diagnostics/plot_single_cell.py --cell_id Stanford_Nova_Regular_270 --pack <path/to/val_curves_pack.npz>
  python scripts/phase_curve_diagnostics/plot_single_cell.py --cell_id 138 --pack <path/to/val_curves_pack.npz> --show-seeds
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.phase_curve_diagnostics.plot_curve_buckets import _plot_cell_panel, _short_cell_label


def resolve_cell_index(pack: np.lib.npyio.NpzFile, cell_id: str) -> int:
    fnames = [str(x) for x in pack["file_name"]]
    if cell_id.isdigit():
        idx = int(cell_id)
        if 0 <= idx < len(fnames):
            return idx
    # Exact or substring match on file_name
    matches = [i for i, f in enumerate(fnames) if cell_id.lower() in f.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        exact = [i for i in matches if fnames[i].replace(".pkl", "").lower() == cell_id.replace(".pkl", "").lower()]
        if len(exact) == 1:
            return exact[0]
        raise ValueError(f"Ambiguous cell_id={cell_id!r}, matched: {[fnames[i] for i in matches[:8]]}")
    raise ValueError(f"cell_id={cell_id!r} not found in VAL_183 ({len(fnames)} cells).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot all 4 prefixes (S=10,25,50,100) for any single VAL_183 cell.")
    ap.add_argument("--cell_id", type=str, required=True, help="Cell index (0..182) or file_name substring (e.g. Stanford_Nova_Regular_270, G49C1)")
    ap.add_argument("--pack", type=str, default="runs/phase_curve_diagnostics/val_curves_pack.npz", help="Path to val_curves_pack.npz")
    ap.add_argument("--out", type=str, default="", help="Output PNG path (defaults to reports/phase_curve_diagnostics/figures/cell_<id>.png)")
    ap.add_argument("--show-seeds", action="store_true", help="Plot A0 5 individual seeds instead of mean +/- SD")
    args = ap.parse_args()

    pack = np.load(args.pack, allow_pickle=False)
    assert bool(pack["test_accessed"][0]) is False, "Refusing pack without test_accessed=False!"
    ci = resolve_cell_index(pack, args.cell_id)
    fn = str(pack["file_name"][ci])
    ds = str(pack["dataset"][ci])
    eol = int(pack["eol_cycle"][ci])

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.8), dpi=300)
    for si in range(4):
        _plot_cell_panel(
            axes[si], pack, ci, si,
            show_individual_a0_seeds=bool(args.show_seeds),
            show_g2_g3=(not args.show_seeds),
            title_mode="prefix",
        )
        if si == 0:
            axes[si].legend(fontsize=6.8, loc="lower left", framealpha=0.85, ncol=(2 if args.show_seeds else 1))

    fig.suptitle(f"Single-Cell Curve Diagnostic: {_short_cell_label(fn)} (idx={ci}, {ds}, EOL={eol})", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_p = Path(args.out) if args.out else Path("reports/phase_curve_diagnostics/figures") / f"cell_{ci}_{_short_cell_label(fn)}.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_p} (cell_idx={ci}, file={fn}, dataset={ds}, EOL={eol})")


if __name__ == "__main__":
    main()
