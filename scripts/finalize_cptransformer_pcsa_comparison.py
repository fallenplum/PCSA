from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import _bootstrap  # noqa: F401
from finalize_li_lodo import baseline_k_rows, paper_k_rows, write_csv
from paper_bdtf.core import DATA, ROOT, SEEDS, read_json, write_json
from paper_bdtf.k_slice_metrics import PRIMARY_CONTEXT, REPORT_CONTEXTS


MODELS = (
    "CPTransformer",
    "CPTransformer-FM",
    "Full",
    "CPTransformer-PCSA",
)
COMPARISONS = {
    "feature_gain_CPTransformer_to_FM": ("CPTransformer", "CPTransformer-FM"),
    "pcsa_gain_on_CP_backbone": ("CPTransformer-FM", "CPTransformer-PCSA"),
    "backbone_contrast_CPPCSA_minus_MoiraiPCSA": ("CPTransformer-PCSA", "Full"),
}


def li_datasets() -> list[str]:
    return [
        row["dataset"]
        for row in read_json(DATA / "splits/li_lodo/INDEX.json")["folds"]
    ]


def collect() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    scopes = [
        ("Li-ion", "li_lodo", dataset, ROOT / f"cache/fold_corpora/{dataset}.npz")
        for dataset in li_datasets()
    ] + [
        (target, "crosschem", target, ROOT / f"cache/crosschem_corpora/{target}.npz")
        for target in ("Na-ion", "Zn-ion")
    ]
    missing: list[str] = []
    for chemistry, stage, dataset, corpus in scopes:
        for model in MODELS:
            for seed in SEEDS:
                try:
                    source = (
                        baseline_k_rows(dataset, model, seed, stage)
                        if model in {"CPTransformer", "CPTransformer-FM"}
                        else paper_k_rows(dataset, model, seed, stage, corpus)
                    )
                except FileNotFoundError as error:
                    missing.append(str(error.filename))
                    continue
                rows.extend(
                    {
                        "chemistry": chemistry,
                        "stage": stage,
                        "dataset": dataset,
                        "model": model,
                        "seed": seed,
                        **row,
                    }
                    for row in source
                )
    if missing:
        raise FileNotFoundError(
            "Comparison matrix is incomplete; first missing artifacts: "
            + ", ".join(missing[:10])
        )
    return rows


def per_seed_macro(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    battery_groups: dict[tuple[str, str, int, int, str, str], list[float]] = defaultdict(list)
    for row in rows:
        battery_groups[
            (
                str(row["chemistry"]), str(row["model"]), int(row["seed"]),
                int(row["context_cycles"]), str(row["dataset"]),
                str(row["battery_id"]),
            )
        ].append(float(row["mape_percent"]))
    dataset_groups: dict[tuple[str, str, int, int, str], list[float]] = defaultdict(list)
    for key, values in battery_groups.items():
        chemistry, model, seed, context, dataset, _ = key
        dataset_groups[(chemistry, model, seed, context, dataset)].append(
            float(np.mean(values))
        )
    macro_groups: dict[tuple[str, str, int, int], list[float]] = defaultdict(list)
    for key, values in dataset_groups.items():
        chemistry, model, seed, context, _ = key
        macro_groups[(chemistry, model, seed, context)].append(float(np.mean(values)))
    return [
        {
            "chemistry": chemistry,
            "model": model,
            "seed": seed,
            "context_cycles": context,
            "equal_dataset_macro_mape_percent": float(np.mean(values)),
            "dataset_count": len(values),
        }
        for (chemistry, model, seed, context), values in sorted(macro_groups.items())
    ]


def summarize(per_seed: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row in per_seed:
        groups[(str(row["chemistry"]), str(row["model"]), int(row["context_cycles"]))].append(
            float(row["equal_dataset_macro_mape_percent"])
        )
    return [
        {
            "chemistry": chemistry,
            "model": model,
            "context_cycles": context,
            "mean_over_seeds_mape_percent": float(np.mean(values)),
            "std_over_seeds_mape_percent": float(np.std(values, ddof=1)),
            "seeds": len(values),
        }
        for (chemistry, model, context), values in sorted(groups.items())
    ]


def effects(per_seed: list[dict[str, object]]) -> list[dict[str, object]]:
    lookup = {
        (str(row["chemistry"]), str(row["model"]), int(row["seed"]), int(row["context_cycles"])):
        float(row["equal_dataset_macro_mape_percent"])
        for row in per_seed
    }
    output = []
    for chemistry in ("Li-ion", "Na-ion", "Zn-ion"):
        for name, (left, right) in COMPARISONS.items():
            values = np.asarray(
                [
                    lookup[(chemistry, left, seed, PRIMARY_CONTEXT)]
                    - lookup[(chemistry, right, seed, PRIMARY_CONTEXT)]
                    for seed in SEEDS
                ],
                dtype=np.float64,
            )
            output.append(
                {
                    "chemistry": chemistry,
                    "comparison": name,
                    "left": left,
                    "right": right,
                    "gain_mape_points_mean": float(values.mean()),
                    "gain_mape_points_std": float(values.std(ddof=1)),
                    "positive_seeds": int(np.sum(values > 0)),
                    "seeds": len(values),
                }
            )
    return output


def main() -> int:
    try:
        rows = collect()
    except FileNotFoundError as error:
        print(json.dumps({"status": "INCOMPLETE", "error": str(error)}, indent=2))
        return 2
    seeds = per_seed_macro(rows)
    summary = summarize(seeds)
    comparisons = effects(seeds)
    write_csv(ROOT / "results/cptransformer_pcsa_per_battery.csv", rows)
    write_csv(ROOT / "results/cptransformer_pcsa_per_seed.csv", seeds)
    write_csv(ROOT / "results/cptransformer_pcsa_summary.csv", summary)
    write_csv(ROOT / "results/cptransformer_pcsa_effects_k100.csv", comparisons)
    payload = {
        "status": "COMPLETE",
        "protocol": "cptransformer_pcsa_comparison_v1",
        "primary_context_cycles": PRIMARY_CONTEXT,
        "auxiliary_context_cycles": [k for k in REPORT_CONTEXTS if k != PRIMARY_CONTEXT],
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "summary": summary,
        "k100_effects": comparisons,
        "interpretation": {
            "feature_gain": "CPTransformer minus CPTransformer-FM; positive favors equal physical inputs",
            "pcsa_gain": "CPTransformer-FM minus CPTransformer-PCSA; positive favors the full PCSA structure",
            "backbone_contrast": "CPTransformer-PCSA minus Full; positive favors the Moirai backbone",
        },
        "claim_boundary": (
            "CPTransformer-PCSA and Full share the PCSA head and physical inputs, "
            "but their backbone architectures and backbone-training objectives differ."
        ),
    }
    write_json(ROOT / "results/CPTRANSFORMER_PCSA_COMPARISON_K100.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
