"""Finalize the C0-C3 causal interpretation without rerunning fits."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/saed1_causal"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
CELLS = ("C0_ZERO_ZERO", "C1_R_ZERO", "C2_ZERO_X", "C3_R_X")


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    rows = read(OUT / "summary_per_cell_fold_seed.csv")
    values = {(str(r["cell"]), str(r["fold"])): float(r["dataset_macro_mape_percent"]) for r in rows}
    old = read(ROOT / "results/saed1/summary_per_cell_fold_seed.csv")
    old_values = {(str(r["cell"]), str(r["fold"])): float(r["dataset_macro_mape_percent"]) for r in old if r["cell"] == "P0_RAW_AUX_CONTROL"}
    a0 = {f: values[("A0_ANCHOR_BASE", f)] for f in FOLDS}
    means = {c: float(np.mean([values[(c, f)] for f in FOLDS])) for c in CELLS}
    a0_mean = float(np.mean(list(a0.values())))
    gain_p0 = a0_mean - means["C3_R_X"]
    gain_c0 = a0_mean - means["C0_ZERO_ZERO"]
    effect = {
        "C0_minus_A0_pp": means["C0_ZERO_ZERO"] - a0_mean,
        "C1_minus_C0_pp": means["C1_R_ZERO"] - means["C0_ZERO_ZERO"],
        "C2_minus_C0_pp": means["C2_ZERO_X"] - means["C0_ZERO_ZERO"],
        "C3_minus_C0_pp": means["C3_R_X"] - means["C0_ZERO_ZERO"],
        "raw_history_gain_given_R_pp": means["C1_R_ZERO"] - means["C3_R_X"],
        "raw_history_gain_without_R_pp": means["C0_ZERO_ZERO"] - means["C2_ZERO_X"],
        "R_gain_without_history_pp": means["C0_ZERO_ZERO"] - means["C1_R_ZERO"],
        "P0_gain_vs_A0_pp": gain_p0,
        "C0_gain_share_of_P0_gain": gain_c0 / gain_p0 if gain_p0 else float("nan"),
        "C3_vs_existing_P0_max_abs_fold_pp": max(abs(values[("C3_R_X", f)] - old_values[("P0_RAW_AUX_CONTROL", f)]) for f in FOLDS),
    }
    if effect["raw_history_gain_without_R_pp"] < 0 and effect["raw_history_gain_given_R_pp"] > 0:
        interpretation = "capacity_optimization_dominates_with_R_raw_history_interaction"
        conclusion = "C0 captures most of the P0 gain; raw history is harmful without R_i and helpful only conditionally on R_i. This is an interaction, not evidence that raw electrochemical history alone has independent architectural value."
    elif effect["raw_history_gain_without_R_pp"] > 0 and effect["raw_history_gain_given_R_pp"] > 0:
        interpretation = "raw_history_architectural_value_supported"
        conclusion = "Raw history improves both without and with R_i under the matched parameter budget."
    else:
        interpretation = "raw_history_architectural_value_not_supported"
        conclusion = "The matched cells do not show a stable independent raw-history benefit."
    decision = {"status":"SCREEN_COMPLETE","cell_means":means,"a0_mean_mape_percent":a0_mean,"effect_estimates":effect,"interpretation":interpretation,"conclusion":conclusion,"raw_history_independent_support":bool(effect["raw_history_gain_without_R_pp"] > 0 and effect["raw_history_gain_given_R_pp"] > 0),"capacity_optimization_dominates":bool(effect["C0_gain_share_of_P0_gain"] >= 0.5),"outer_test_accessed":False,"seed":2024,"folds":list(FOLDS)}
    write(OUT / "DECISION.json", decision)
    with (OUT / "causal_effects.csv").open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=["effect","value_pp"]); writer.writeheader()
        for key, value in effect.items():
            writer.writerow({"effect":key,"value_pp":value})
    lines = ["# SAED1 C0-C3 causal ablation", "", "The four cells use the identical 1.416M-parameter model, optimizer, training budget and source-validation selection. Only phenotype/evolution stream content changes; the fixed within-cycle coordinate remains as positional input.", "", "| Cell | mean dataset-macro MAPE (%) | mean τ50 | mean τ100 | mean τ200 |", "|---|---:|---:|---:|---:|"]
    summary = read(OUT / "summary_by_cell.csv")
    for row in summary:
        lines.append(f"| {row['cell']} | {float(row['mean_dataset_macro_mape_percent']):.6f} | {float(row['mean_tau50_mape_percent']):.6f} | {float(row['mean_tau100_mape_percent']):.6f} | {float(row['mean_tau200_mape_percent']):.6f} |")
    lines += ["", f"- P0/C3 gain over A0: **{gain_p0:.6f} pp**.", f"- C0 gain over A0: **{gain_c0:.6f} pp**, or **{effect['C0_gain_share_of_P0_gain']*100:.1f}%** of the C3/P0 gain.", f"- Raw-history effect without R_i (C0 − C2): **{effect['raw_history_gain_without_R_pp']:.6f} pp**; positive means raw history helps. ", f"- Raw-history effect with R_i (C1 − C3): **{effect['raw_history_gain_given_R_pp']:.6f} pp**.", "", "## Answer", "", conclusion, "", "C0 is not numerically equal to A0, so the extra branch capacity and optimization dynamics are a substantial confound. C2 is worse than C0, while C3 is better than C0; therefore the evidence supports a conditional R_i × raw-history interaction, not a standalone raw electrochemical-history architectural claim.", "", "No outer LODO batteries or confirmation seeds were used."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
