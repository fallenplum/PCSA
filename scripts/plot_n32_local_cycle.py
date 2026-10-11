"""Generate compact N32 result figures from saved light-weight metrics."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    import matplotlib.pyplot as plt

    out = ROOT / "report/figures/n32_local_cycle"
    out.mkdir(parents=True, exist_ok=True)
    summary = read_csv(ROOT / "results/n32_local_cycle/summary_by_cell.csv")
    if summary:
        cells = [r["cell"] for r in summary]
        values = [float(r["inner_holdout_macro_mape_percent"]) for r in summary]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(np.arange(len(cells)), values, color=["#555555", "#4c78a8", "#f58518", "#54a24b", "#e45756"])
        ax.set_xticks(np.arange(len(cells)), cells, rotation=25, ha="right")
        ax.set_ylabel("inner holdout macro MAPE (%)")
        ax.set_title("N32 P1/P2 local-cycle attribution")
        fig.tight_layout(); fig.savefig(out / "n32_cell_summary.png", dpi=180); plt.close(fig)
    paired = read_csv(ROOT / "results/n32_local_cycle/paired_effects.csv")
    if paired:
        labels = sorted({f"{r['task']} / seed {r['seed']}" for r in paired})
        comparisons = ["B0_SADT→C4_DELTA_K5", "C2_ABS_K5→C4_DELTA_K5", "C3_DELTA_K1→C4_DELTA_K5"]
        lookup = {}
        for row in paired:
            key = (row.get("left"), row.get("right"), f"{row['task']} / seed {row['seed']}")
            lookup[key] = float(row["gain_pp"])
        fig, ax = plt.subplots(figsize=(10, 5))
        for j, (left, right) in enumerate((("B0_SADT", "C4_DELTA_K5"), ("C2_ABS_K5", "C4_DELTA_K5"), ("C3_DELTA_K1", "C4_DELTA_K5"))):
            vals = [lookup.get((left, right, label), np.nan) for label in labels]
            ax.plot(vals, np.arange(len(labels)), "o", label=f"{left}→{right}")
        ax.axvline(0, color="black", linewidth=0.8); ax.set_yticks(np.arange(len(labels)), labels, fontsize=7); ax.set_xlabel("gain (MAPE pp; positive favors right cell)"); ax.legend(); ax.set_title("N32 paired effects")
        fig.tight_layout(); fig.savefig(out / "n32_paired_effect_forest.png", dpi=180); plt.close(fig)
    domain = read_csv(ROOT / "results/n32_local_cycle/per_source_domain.csv")
    if domain:
        fig, ax = plt.subplots(figsize=(9, 4))
        for cell in sorted({r["cell"] for r in domain}):
            rows = [r for r in domain if r["cell"] == cell]
            ax.plot([r["domain"] for r in rows], [float(r["risk_mape_percent"]) for r in rows], "o-", label=cell)
        ax.set_ylabel("source-domain risk MAPE (%)"); ax.set_title("N32 domain risk profile"); ax.tick_params(axis="x", rotation=35); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "n32_domain_risk.png", dpi=180); plt.close(fig)
    horizon = read_csv(ROOT / "results/n32_local_cycle/per_horizon.csv")
    if horizon:
        fig, ax = plt.subplots(figsize=(8, 4))
        for cell in sorted({r["cell"] for r in horizon}):
            rows = [r for r in horizon if r["cell"] == cell]
            for field, color in (("tau50_mape_percent", "#4c78a8"), ("tau100_mape_percent", "#f58518"), ("tau200_mape_percent", "#54a24b"), ("tau400_mape_percent", "#e45756")):
                vals = [float(r[field]) for r in rows if r.get(field) not in (None, "", "nan")]
                if vals: ax.scatter([cell] * len(vals), vals, s=8, alpha=0.25, color=color)
        ax.set_ylabel("single-point MAPE (%)"); ax.set_title("N32 horizon diagnostics"); ax.tick_params(axis="x", rotation=35); fig.tight_layout(); fig.savefig(out / "n32_horizon_diagnostics.png", dpi=180); plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
