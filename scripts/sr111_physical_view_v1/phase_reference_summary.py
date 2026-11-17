"""Summarize the existing 576 prefix-observable caches without reconstruction."""
from collections import Counter
import csv
from pathlib import Path
import time

import numpy as np

from . import common as c
from . import io


def distribution(prefix, values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("FINITE_EXISTING_REFERENCE_STATISTICS_REQUIRED")
    result = {prefix + "_count": len(values)}
    names = ("minimum", "q05", "q25", "median", "q75", "q95", "maximum", "mean", "population_std")
    statistics = ([float(np.min(values)), *np.quantile(values, [.05, .25, .5, .75, .95]).tolist(),
                   float(np.max(values)), float(np.mean(values)), float(np.std(values, ddof=0))]
                  if len(values) else [None] * len(names))
    result.update({prefix + "_" + name: value for name, value in zip(names, statistics)})
    return result


def run():
    started = time.perf_counter()
    registered = c.bindings()
    p0_path = c.REPORT / "P0_SOURCE_SUPPORT.json"
    p0_before = c.sha(p0_path)
    summaries = {(domain, phase): dict(cells=0, available=0, reasons=Counter(),
                                     windows=[], q_star=[], current=[])
                 for domain in c.DOMAIN_COUNTS for phase in (0, 1)}
    for name, entry in registered["cells"].items():
        view, created = io.load_observable(name, registered, construct=False)
        if created:
            raise RuntimeError("REFERENCE_SUPPORT_SUMMARY_MUST_REUSE_CACHE_ONLY")
        reference = view["reference"]
        for phase in (0, 1):
            group = summaries[(entry["domain"], phase)]
            group["cells"] += 1
            valid = bool(reference["valid"][phase])
            if valid:
                group["available"] += 1
                group["windows"].append(int(reference["window"][phase].sum()))
                group["q_star"].append(float(reference["q_star"][phase]))
                group["current"].append(float(reference["I_ref"][phase]))
            else:
                group["reasons"][str(reference["reasons"][phase])] += 1
    rows = []
    for (domain, phase), group in summaries.items():
        if group["cells"] != c.DOMAIN_COUNTS[domain]:
            raise RuntimeError("UNIQUE_DOMAIN_PHASE_COHORT_SIZE_MISMATCH")
        row = dict(domain=domain, phase=phase, unique_batteries=group["cells"],
            reference_available_batteries=group["available"],
            reference_fallback_batteries=group["cells"] - group["available"],
            reference_available_fraction=group["available"] / group["cells"],
            distribution_support="valid_reference_phase_only;fallback_placeholders_excluded",
            phase_semantics="original_cached_phase_index;no_charge_discharge_rename")
        import json
        row["fallback_reason_counts"] = json.dumps(dict(sorted(group["reasons"].items())),
                                                    ensure_ascii=False, sort_keys=True)
        row.update(distribution("window_bins", group["windows"]))
        row.update(distribution("window_width_V", np.asarray(group["windows"]) * .1))
        row.update(distribution("q_star_Ah", group["q_star"]))
        row.update(distribution("I_ref_signed_A", group["current"]))
        row.update(distribution("I_ref_abs_A", np.abs(group["current"])))
        rows.append(row)
    destination = c.PUBLIC / "postprocessing/DOMAIN_PHASE_REFERENCE_SUPPORT.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)
    if c.sha(p0_path) != p0_before:
        raise RuntimeError("ORIGINAL_P0_DOMAIN_REASON_REPORT_CHANGED")
    result = dict(status="COMPLETE_CACHED_PREFIX_OBSERVABLE_SUMMARY", unique_batteries=576,
        domain_phase_rows=20, phase_observations=1152, phases=[0, 1],
        statistic_support="available_reference_phases;fallbacks_counted_separately",
        current_statistics="signed_and_absolute_within_each_domain_phase;no_cross_phase_cancellation",
        q_star_meaning="transferred_Ah_in_each_frozen_reference_voltage_window;not_rated_capacity",
        population_std_ddof=0, missing_distribution_values="NA;count_zero",
        CSV_relative_path=destination.relative_to(c.ROOT).as_posix(), CSV_sha256=c.sha(destination),
        code_relative_path=Path(__file__).relative_to(c.ROOT).as_posix(), code_sha256=c.sha(Path(__file__)),
        original_P0_SOURCE_SUPPORT_sha256_before=p0_before,
        original_P0_SOURCE_SUPPORT_sha256_after=c.sha(p0_path),
        original_P0_domain_reason_counts_preserved=True,
        cached_observables_loaded=576, new_observable_constructions=0,
        model_forwards=0, target_label_array_decodes=0, new_fits=0,
        source_or_target_SOH_values_used=False,
        wall_seconds=time.perf_counter() - started)
    c.write(c.REPORT / "DOMAIN_PHASE_REFERENCE_SUPPORT_RECEIPT.json", result)
    print(result["status"], result["CSV_sha256"], result["code_sha256"], flush=True)
    return result


if __name__ == "__main__":
    run()
