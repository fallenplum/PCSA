from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np

import _bootstrap  # noqa: F401
from finalize_li_lodo import paper_k_rows, write_csv
from paper_bdtf.core import CROSSCHEM_PAPER_MODELS, ROOT, SEEDS, write_json
from paper_bdtf.k_slice_metrics import AUXILIARY_CONTEXTS, PRIMARY_CONTEXT


TARGETS = ("Na-ion", "Zn-ion")


def paired_hierarchical_gain(rows: list[dict[str, object]], target: str) -> dict[str, float | int]:
    paired: dict[tuple[int, str], dict[str, float]] = defaultdict(dict)
    for row in rows:
        if row["chemistry"] == target and int(row["context_cycles"]) == PRIMARY_CONTEXT:
            paired[(int(row["seed"]), str(row["battery_id"]))][str(row["model"])] = float(row["mape_percent"])
    batteries = sorted({battery for _, battery in paired})
    values = np.asarray([
        [paired[(seed, battery)]["A0-PM"] - paired[(seed, battery)]["Full"] for battery in batteries]
        for seed in SEEDS
    ], dtype=np.float64)
    rng = np.random.default_rng(20260910)
    repeats = 10000
    samples = np.empty(repeats, dtype=np.float64)
    for index in range(repeats):
        seed_indices = rng.integers(0, len(SEEDS), len(SEEDS))
        battery_indices = rng.integers(0, len(batteries), len(batteries))
        samples[index] = float(np.mean(values[np.ix_(seed_indices, battery_indices)]))
    estimate = float(np.mean(values))
    return {
        "estimate_mape_points": estimate,
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "probability_full_better": float(np.mean(samples > 0.0)),
        "relative_gain_percent": 100.0 * estimate / float(np.mean(values + np.asarray([
            [paired[(seed, battery)]["Full"] for battery in batteries] for seed in SEEDS
        ], dtype=np.float64))),
        "batteries": len(batteries),
        "seeds": len(SEEDS),
        "repeats": repeats,
    }


def main() -> int:
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    for target in TARGETS:
        corpus = ROOT / "cache/crosschem_corpora" / f"{target}.npz"
        for model in CROSSCHEM_PAPER_MODELS:
            for seed in SEEDS:
                try:
                    source = paper_k_rows(
                        target, model, seed, stage="crosschem", corpus_path=corpus
                    )
                except FileNotFoundError as error:
                    missing.append(str(error.filename))
                    continue
                rows.extend({"chemistry": target, "model": model, "seed": seed, **row} for row in source)
    if missing:
        print(json.dumps({"status": "INCOMPLETE", "missing": missing}, indent=2))
        return 2

    per_seed_groups: dict[tuple[str, str, int, int], list[float]] = defaultdict(list)
    for row in rows:
        per_seed_groups[(
            str(row["chemistry"]), str(row["model"]), int(row["seed"]),
            int(row["context_cycles"]),
        )].append(float(row["mape_percent"]))
    per_seed = [
        {
            "chemistry": chemistry,
            "model": model,
            "seed": seed,
            "context_cycles": context,
            "battery_macro_mape_percent": float(np.mean(values)),
            "battery_count": len(values),
        }
        for (chemistry, model, seed, context), values in sorted(per_seed_groups.items())
    ]
    summary_groups: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row in per_seed:
        summary_groups[(
            str(row["chemistry"]), str(row["model"]), int(row["context_cycles"])
        )].append(float(row["battery_macro_mape_percent"]))
    summary = [
        {
            "chemistry": chemistry,
            "model": model,
            "context_cycles": context,
            "mean_over_seeds_mape_percent": float(np.mean(values)),
            "std_over_seeds_mape_percent": float(np.std(values, ddof=1)),
        }
        for (chemistry, model, context), values in sorted(summary_groups.items())
    ]

    primary = [row for row in summary if row["context_cycles"] == PRIMARY_CONTEXT]
    gains = {}
    gain_audits = {}
    for target in TARGETS:
        selected = {str(row["model"]): row for row in primary if row["chemistry"] == target}
        gains[target] = (
            float(selected["A0-PM"]["mean_over_seeds_mape_percent"])
            - float(selected["Full"]["mean_over_seeds_mape_percent"])
        )
        gain_audits[target] = paired_hierarchical_gain(rows, target)
    write_csv(ROOT / "results/crosschem_paper_k_slices_per_battery_per_seed.csv", rows)
    write_csv(ROOT / "results/crosschem_paper_per_seed.csv", per_seed)
    write_csv(ROOT / "results/crosschem_paper_summary.csv", summary)
    payload = {
        "status": "COMPLETE",
        "models": list(CROSSCHEM_PAPER_MODELS),
        "selected_final_model": "Full",
        "retired_model_not_run": "Final (GRU residual)",
        "primary_context_cycles": PRIMARY_CONTEXT,
        "primary_metric_definition": "battery-macro MAPE over trajectory slice [100:eol), summarized per seed then across three seeds",
        "prohibited_primary_aggregation": "K=1..100 pooled metric",
        "auxiliary_context_cycles": list(AUXILIARY_CONTEXTS),
        "primary_k100": primary,
        "a0_to_full_gain_k100_mape_points": gains,
        "paired_hierarchical_gain_audit": gain_audits,
        "all_fixed_k": summary,
    }
    write_json(ROOT / "results/CROSSCHEM_PAPER_K100.json", payload)

    lookup = {(str(row["chemistry"]), str(row["model"]), int(row["context_cycles"])): row for row in summary}
    report = [
        "# Na/Zn A0-PM 与 Full PCSA 三种子结果", "",
        "主指标固定为 **K=100**；K=10/25/50 仅作为辅助切片。", "",
        "| Chemistry | A0-PM K100 MAPE (%) | Full K100 MAPE (%) | A0→Full gain (pp) |",
        "|---|---:|---:|---:|",
    ]
    for target in TARGETS:
        a0 = lookup[(target, "A0-PM", PRIMARY_CONTEXT)]
        full = lookup[(target, "Full", PRIMARY_CONTEXT)]
        audit = gain_audits[target]
        report.append(
            f"| {target} | {a0['mean_over_seeds_mape_percent']:.3f} ± {a0['std_over_seeds_mape_percent']:.3f} | "
            f"{full['mean_over_seeds_mape_percent']:.3f} ± {full['std_over_seeds_mape_percent']:.3f} | {gains[target]:.3f} |"
        )
    report.extend(["", "## 配对层次 bootstrap", "", "| Chemistry | Gain (pp) | 95% CI (pp) | P(Full better) |", "|---|---:|---:|---:|"])
    for target in TARGETS:
        audit = gain_audits[target]
        report.append(
            f"| {target} | {audit['estimate_mape_points']:.3f} | "
            f"[{audit['ci95_low']:.3f}, {audit['ci95_high']:.3f}] | {audit['probability_full_better']:.4f} |"
        )
    report.extend(["", "## 辅助固定 K", "", "| Chemistry | Model | K=10 | K=25 | K=50 |", "|---|---|---:|---:|---:|"])
    for target in TARGETS:
        for model in CROSSCHEM_PAPER_MODELS:
            values = [lookup[(target, model, context)]["mean_over_seeds_mape_percent"] for context in AUXILIARY_CONTEXTS]
            report.append(f"| {target} | {model} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} |")
    report.extend([
        "", "## 解释边界", "",
        f"- Na-ion：Full 相对 A0 降低 {gain_audits['Na-ion']['relative_gain_percent']:.1f}%，配对层次 bootstrap 95% CI 为 [{gain_audits['Na-ion']['ci95_low']:.3f}, {gain_audits['Na-ion']['ci95_high']:.3f}] pp。",
        f"- Zn-ion：Full 相对 A0 降低 {gain_audits['Zn-ion']['relative_gain_percent']:.1f}%，配对层次 bootstrap 95% CI 为 [{gain_audits['Zn-ion']['ci95_low']:.3f}, {gain_audits['Zn-ion']['ci95_high']:.3f}] pp。它在 K=100 有改善，但绝对误差仍高，不能表述为 Zn-ion 已解决。",
        "- Zn-ion 在辅助 K=50 上 Full 明显差于 A0，说明 PCSA 的收益随可见上下文长度变化；主结论必须继续限定在预先锁定的 K=100。",
        "- Na-ion、Zn-ion 各自只有一个 target dataset，因此这里只能称为 battery-macro 零样本跨 chemistry 结果，不能称为多数据集 chemistry-macro 结论。",
        "- A0 与 Full 使用完全相同的当前源域划分、随机种子和封存 target；历史 Na/Zn 数值不参与本表。",
        "- GRU residual 因历史跨 chemistry 与当前 Li 证据均不足，不参与本轮训练与主表。",
    ])
    (ROOT / "report/CROSSCHEM_PAPER_K100_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "primary_rows": len(primary), "gains": gains}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
