from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np

import _bootstrap  # noqa: F401
from finalize_li_lodo import BASELINE_MODELS, baseline_k_rows, paper_k_rows, write_csv
from paper_bdtf.core import CROSSCHEM_MODELS, ROOT, SEEDS, write_json
from paper_bdtf.k_slice_metrics import AUXILIARY_CONTEXTS, PRIMARY_CONTEXT, REPORT_CONTEXTS


def main() -> int:
    li = ROOT / "results/LI_LODO_FINAL.json"
    if not li.is_file():
        raise SystemExit("Missing finalized Li LODO results")
    li_payload = json.loads(li.read_text(encoding="utf-8"))
    if li_payload.get("primary_context_cycles") != PRIMARY_CONTEXT:
        raise SystemExit("Li LODO result is not a K=100-primary finalization")

    battery_rows = []
    missing = []
    for target in ("Na-ion", "Zn-ion"):
        corpus = ROOT / "cache/crosschem_corpora" / f"{target}.npz"
        for model in CROSSCHEM_MODELS:
            for seed in SEEDS:
                try:
                    source_rows = (
                        baseline_k_rows(target, model, seed, stage="crosschem")
                        if model in BASELINE_MODELS
                        else paper_k_rows(
                            target,
                            model,
                            seed,
                            stage="crosschem",
                            corpus_path=corpus,
                        )
                    )
                except FileNotFoundError as error:
                    missing.append(str(error.filename))
                    continue
                for row in source_rows:
                    battery_rows.append(
                        {
                            "chemistry": target,
                            "model": model,
                            "seed": seed,
                            "battery_id": row["battery_id"],
                            "context_cycles": int(row["context_cycles"]),
                            "mape_percent": float(row["mape_percent"]),
                        }
                    )
    if missing:
        print(json.dumps({"status": "INCOMPLETE", "missing_count": len(missing)}, indent=2))
        return 2

    per_seed = []
    grouped: dict[tuple[str, str, int, int], list[float]] = defaultdict(list)
    for row in battery_rows:
        grouped[
            (
                str(row["chemistry"]),
                str(row["model"]),
                int(row["seed"]),
                int(row["context_cycles"]),
            )
        ].append(float(row["mape_percent"]))
    for (chemistry, model, seed, context), values in grouped.items():
        per_seed.append(
            {
                "chemistry": chemistry,
                "model": model,
                "seed": seed,
                "context_cycles": context,
                "battery_macro_mape_percent": float(np.mean(values)),
                "battery_count": len(values),
            }
        )

    summary_groups: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row in per_seed:
        summary_groups[
            (str(row["chemistry"]), str(row["model"]), int(row["context_cycles"]))
        ].append(float(row["battery_macro_mape_percent"]))
    summary = [
        {
            "chemistry": chemistry,
            "model": model,
            "context_cycles": context,
            "mean_over_seeds_mape_percent": float(np.mean(values)),
            "std_over_seeds": float(np.std(values, ddof=1)),
        }
        for (chemistry, model, context), values in summary_groups.items()
    ]
    primary = [row for row in summary if row["context_cycles"] == PRIMARY_CONTEXT]
    auxiliary = [row for row in summary if row["context_cycles"] in AUXILIARY_CONTEXTS]
    write_csv(ROOT / "results/crosschem_summary.csv", primary)
    write_csv(ROOT / "results/crosschem_k_slices_summary.csv", summary)
    payload = {
        "status": "COMPLETE",
        "primary_context_cycles": PRIMARY_CONTEXT,
        "primary_metric_definition": "battery macro MAPE after observing the first 100 cycles, over trajectory slice [100:eol)",
        "prohibited_primary_aggregation": "K=1..100 pooled metric",
        "auxiliary_context_cycles": list(AUXILIARY_CONTEXTS),
        "selected_final_model": "Full",
        "retired_historical_ablation": "Final (Full PCSA + GRU residual); not scheduled for Na-ion/Zn-ion",
        "li_lodo": li_payload,
        "crosschem_primary_k100": primary,
        "crosschem_auxiliary_fixed_k": auxiliary,
        "scope_warning": "Na-ion and Zn-ion are each one target dataset; these are battery-macro zero-shot results, not multi-dataset chemistry macro claims.",
    }
    write_json(ROOT / "results/PAPER_TABLES_FINAL.json", payload)
    print(json.dumps({"status": "COMPLETE", "crosschem_primary_rows": len(primary)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
