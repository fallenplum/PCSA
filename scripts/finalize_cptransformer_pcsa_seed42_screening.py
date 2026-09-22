"""Aggregate the completed seed-42 CPTransformer screening cells only.

This is intentionally separate from the formal multi-seed finalizer. It reuses
the existing row extraction and fixed-K definitions, but restricts collection
to seed 42 and labels the output as screening evidence.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import _bootstrap  # noqa: F401
from finalize_cptransformer_pcsa_comparison import li_datasets
from finalize_li_lodo import baseline_k_rows, paper_k_rows, write_csv
from paper_bdtf.core import ROOT, read_json, write_json
from paper_bdtf.k_slice_metrics import PRIMARY_CONTEXT, REPORT_CONTEXTS


SEED = 42
MODELS = ("CPTransformer-FM", "CPTransformer-PCSA")
COMPARISONS = {"pcsa_gain_on_CP_backbone": ("CPTransformer-FM", "CPTransformer-PCSA")}


def collect() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    scopes = [("Li-ion", "li_lodo", dataset, ROOT / f"cache/fold_corpora/{dataset}.npz") for dataset in li_datasets()]
    scopes += [(target, "crosschem", target, ROOT / f"cache/crosschem_corpora/{target}.npz") for target in ("Na-ion", "Zn-ion")]
    missing: list[str] = []
    for chemistry, stage, dataset, corpus in scopes:
        for model in MODELS:
            try:
                source = (
                    baseline_k_rows(dataset, model, SEED, stage)
                    if model in {"CPTransformer", "CPTransformer-FM"}
                    else paper_k_rows(dataset, model, SEED, stage, corpus)
                )
            except (FileNotFoundError, ValueError) as error:
                missing.append(str(error))
                continue
            rows.extend({"chemistry": chemistry, "stage": stage, "dataset": dataset, "model": model, "seed": SEED, **row} for row in source)
    if missing:
        raise FileNotFoundError("Seed-42 screening matrix is incomplete: " + ", ".join(missing[:10]))
    return rows


def per_seed_macro(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    battery: dict[tuple[str, str, int, str, str], list[float]] = defaultdict(list)
    for row in rows:
        battery[(str(row["chemistry"]), str(row["model"]), int(row["context_cycles"]), str(row["dataset"]), str(row["battery_id"]))].append(float(row["mape_percent"]))
    datasets: dict[tuple[str, str, int, str], list[float]] = defaultdict(list)
    for (chemistry, model, context, dataset, _), values in battery.items():
        datasets[(chemistry, model, context, dataset)].append(float(np.mean(values)))
    macro: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for (chemistry, model, context, _), values in datasets.items():
        macro[(chemistry, model, context)].append(float(np.mean(values)))
    return [{"chemistry": c, "model": m, "seed": SEED, "context_cycles": k, "equal_dataset_macro_mape_percent": float(np.mean(v)), "dataset_count": len(v)} for (c, m, k), v in sorted(macro.items())]


def effects(per_seed: list[dict[str, object]]) -> list[dict[str, object]]:
    lookup = {(str(r["chemistry"]), str(r["model"]), int(r["context_cycles"])): float(r["equal_dataset_macro_mape_percent"]) for r in per_seed}
    return [{"chemistry": c, "comparison": name, "left": left, "right": right, "gain_mape_points": lookup[(c, left, PRIMARY_CONTEXT)] - lookup[(c, right, PRIMARY_CONTEXT)], "seed": SEED} for c in ("Li-ion", "Na-ion", "Zn-ion") for name, (left, right) in COMPARISONS.items()]


def main() -> int:
    try:
        rows = collect()
    except (FileNotFoundError, ValueError) as error:
        print(json.dumps({"status": "INCOMPLETE", "selection_mode": "seed42_only", "error": str(error)}, indent=2))
        return 2
    per_seed = per_seed_macro(rows)
    summary = [{**row, "mean_over_seeds_mape_percent": row["equal_dataset_macro_mape_percent"], "std_over_seeds_mape_percent": 0.0, "seeds": 1} for row in per_seed]
    comparison = effects(per_seed)
    out = ROOT / "results"
    write_csv(out / "cptransformer_pcsa_seed42_per_battery.csv", [{k: row[k] for k in ("chemistry", "stage", "dataset", "model", "seed", "battery_id", "context_cycles", "valid_points", "mape_percent", "metric_source") if k in row} for row in rows])
    write_csv(out / "cptransformer_pcsa_seed42_per_seed.csv", per_seed)
    write_csv(out / "cptransformer_pcsa_seed42_summary.csv", summary)
    write_csv(out / "cptransformer_pcsa_seed42_effects_k100.csv", comparison)
    payload = {"status": "COMPLETE", "protocol": "cptransformer_pcsa_comparison_v1", "selection_mode": "seed42_only", "paper_multiseed_complete": False, "primary_context_cycles": PRIMARY_CONTEXT, "auxiliary_context_cycles": [k for k in REPORT_CONTEXTS if k != PRIMARY_CONTEXT], "models": list(MODELS), "seeds": [SEED], "summary": summary, "k100_effects": comparison, "claim_boundary": "Seed-42 screening only; not a three-seed formal conclusion."}
    write_json(out / "CPTRANSFORMER_PCSA_SEED42_SCREENING_K100.json", payload)
    print(json.dumps({"status": "COMPLETE", "files": [str(p) for p in sorted(out.glob("cptransformer_pcsa_seed42_*") )] + [str(out / "CPTRANSFORMER_PCSA_SEED42_SCREENING_K100.json")]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
