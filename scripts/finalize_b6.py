"""Finalize B6 with fail-closed stage statuses and P1 plots."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")


def dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")


def main() -> int:
    p1 = json.loads((ROOT / "results/b6_complementarity/P1_SUMMARY.json").read_text(encoding="utf8"))
    invalid = json.loads((ROOT / "audit/B6_INVALIDATED_RUNS.json").read_text(encoding="utf8"))
    p1["gates"]["C_adaptive_oracle_vs_global"] = "NOT_EVALUATED_STRICT_SOURCE_TRAIN_OOF"
    p1["gates"]["status"] = "INCONCLUSIVE_GATE_C_NOT_EVALUATED"
    p1["status"] = "INCONCLUSIVE_GATE_C_NOT_EVALUATED"
    p1["stop_rule"] = "P1 cannot authorize P2 until Gate C is evaluated using valid source-train OOF branch predictions"
    dump(ROOT / "results/b6_complementarity/P1_SUMMARY.json", p1)

    fig_root = ROOT / "report/figures/b6_dsad"
    fig_root.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for fold in FOLDS:
        with (ROOT / f"results/b6_complementarity/{fold}/per_battery_complementarity.csv").open(encoding="utf8") as h:
            all_rows.extend([{**r, "fold": fold} for r in csv.DictReader(h)])
    b0 = np.asarray([float(r["B0_MAPE"]) for r in all_rows])
    b5 = np.asarray([float(r["B5_MAPE"]) for r in all_rows])
    plt.figure(figsize=(5.6, 4.3))
    plt.scatter(b0, b5, s=12, alpha=.6)
    lim = max(float(b0.max()), float(b5.max())) * 1.03
    plt.plot([0, lim], [0, lim], "k--", lw=1)
    plt.xlabel("B0 per-battery MAPE (%)")
    plt.ylabel("B5 per-battery MAPE (%)")
    plt.tight_layout()
    plt.savefig(fig_root / "01_b0_vs_b5_per_battery_error.png", dpi=180)
    plt.close()
    fold_win = [np.mean([float(r["B5_better"]) for r in all_rows if r["fold"] == f]) for f in FOLDS]
    plt.figure(figsize=(5.8, 4.0))
    plt.bar(FOLDS, fold_win)
    plt.axhline(.25, color="gray", ls="--", lw=1)
    plt.axhline(.75, color="gray", ls="--", lw=1)
    plt.ylabel("B5 win fraction")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(fig_root / "02_b5_win_fraction_per_fold.png", dpi=180)
    plt.close()
    p1fold = p1["folds"]
    labels = ["B0", "B5", "Oracle-Hard", "Oracle-Convex-MAPE"]
    vals = [[x["B0_battery_equal_mape_percent"], x["B5_battery_equal_mape_percent"], x["Oracle_Hard_battery_equal_mape_percent"], x["Oracle_Convex_MAPE_battery_equal_mape_percent"]] for x in p1fold]
    arr = np.asarray(vals).T
    plt.figure(figsize=(7.0, 4.2))
    x = np.arange(len(FOLDS))
    w = .19
    for i, label in enumerate(labels):
        plt.bar(x + (i - 1.5) * w, arr[i], w, label=label)
    plt.xticks(x, FOLDS)
    plt.ylabel("Battery-equal MAPE (%)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_root / "03_oracle_headroom_by_fold.png", dpi=180)
    plt.close()
    alpha = np.asarray([float(r["alpha_star_mape"]) for r in all_rows])
    plt.figure(figsize=(5.6, 4.2))
    plt.hist(alpha, bins=np.linspace(0, 1, 21), edgecolor="white")
    plt.xlabel("Oracle MAPE-optimal alpha")
    plt.ylabel("Battery count")
    plt.tight_layout()
    plt.savefig(fig_root / "04_oracle_alpha_distribution.png", dpi=180)
    plt.close()

    (ROOT / "report/B6_COMPLEMENTARITY_REPORT.md").write_text(
        """# B6 DSAD P1 Complementarity Report

## Scope

This report uses only the four locked development validation folds (HUST,
ISU_ILCC, RWTH, MATR), seed 2024, K=100. Outer test remains sealed.

## Harmonized development metric

The primary metric is per-battery future MAPE, averaged within fold and then
equally across the four folds. The recomputed macro values are B0 **1.608389%**,
B4 **1.656864%**, and B5 **1.605091%**.

## Complementarity and post-hoc headroom

| Quantity | Macro value |
|---|---:|
| B0 | 1.608389% |
| B5 ensemble | 1.605091% |
| Oracle-Hard | 1.360556% |
| Oracle-Convex-MAPE | 1.314307% |
| Oracle-Hard gain vs B0 | +0.247833 pp |
| Oracle-Convex-MAPE gain vs B0 | +0.294082 pp |

B5 wins 97 of 191 validation batteries overall. Its fold win fractions are
HUST 0.5385, ISU_ILCC 0.5000, RWTH 0.6275, and MATR 0.3478. Gates A and B
therefore pass: the branches are complementary in this validation audit and
the post-hoc oracle has sufficient headroom.

## Stop boundary

Gate C requires a global scalar mixture selected from valid source-train
cross-fitted branch predictions. The available cross-fit attempt was
invalidated because inner B5 basis fitting and checkpoint selection were not
strictly held out from inner-heldout batteries. Its files are archived under
outputs/b6_invalid_pre_audit and excluded from formal evidence.

Therefore Gate C is **not evaluated**, P1 is **INCONCLUSIVE**, and the prompt
does not authorize P2 gate training, P2B confirmation, or P3 outer testing.

## Strengths and risks

**Strengths:** metric harmonization is explicit; P1 uses complete fixed-horizon
predictions; oracle diagnostics show real per-battery complementarity; all
outer-test artifacts remain sealed.

**Risks:** the adaptive routing mechanism has not been demonstrated; oracle
headroom is post-hoc and not deployable; the invalidated cross-fit cannot be
used to estimate gate predictability.

## Confidence

Confidence is **high** for the reported P1 validation numbers and their stop
boundary, and **low** for any claim that B6 adaptive routing is deployable.
""",
        encoding="utf8",
    )
    (ROOT / "report/B6_GATE_DEV_REPORT.md").write_text(
        """# B6 Gate Development Report

Status: **NOT RUN** under the valid protocol.

P2 requires P1 Gate C to be evaluated using source-train 3-fold OOF branch
predictions. The only attempted cross-fit was invalidated in
audit/B6_INVALIDATED_RUNS.json; no gate performance, alpha correlation, or
ROC-AUC from that attempt is evidence. P2, P2B, and P3 are therefore marked
NOT_RUN_P2_STOP; outer test is sealed_not_evaluated.
""",
        encoding="utf8",
    )
    final = {
        "protocol": "B6_DSAD_V1",
        "p0_status": "PASS",
        "p1_status": "INCONCLUSIVE_GATE_C_NOT_EVALUATED",
        "p2_status": "NOT_RUN_P1_STOP",
        "p2b_status": "NOT_RUN_P1_STOP",
        "p3_status": "NOT_RUN_P1_STOP",
        "formal_paper_metric_b0_percent": 3.430013,
        "outer_test": "sealed_not_evaluated",
        "invalidated_runs": invalid["local_archive"],
    }
    dump(ROOT / "results/B6_FINAL_SUMMARY.json", final)
    print(json.dumps(final, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
