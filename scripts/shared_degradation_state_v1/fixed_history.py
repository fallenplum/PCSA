"""Run archived estimators under frozen last-record and history load interventions."""
import argparse
import csv

import numpy as np
import torch

from .data import FORECAST, PRIVATE, PUBLIC, RESEARCH, read, sha, write
from .evaluate import seal_sources, table
from .fit import spec, units
from .model import PhysicalNet
from .observations import geometry, make_view

DESIGNS = ("old_history80", "frozen_history80", "frozen_last_only")


def build_inputs(traces, last_only, device):
    scenarios = []
    mask = np.zeros((100, 2, 150), dtype=bool)
    mask[:, 1] = True
    for trace in traces:
        raw = np.zeros((*mask.shape, 3), dtype=np.float32)
        raw[:, 1] = traces[1]
        raw[99 if last_only else 20:, 1] = trace
        view = make_view(geometry(raw, mask, already_discharge_positive=True), "full")
        scenarios.append(view)
    if last_only:
        for key in ("features", "valid"):
            for scenario in scenarios[1:]:
                np.testing.assert_array_equal(scenarios[0][key][:99], scenario[key][:99])
        for key in ("ref_idx", "ref_span", "ref_q", "ref_v"):
            for scenario in scenarios[1:]:
                np.testing.assert_array_equal(scenarios[0][key], scenario[key])
    return {key: torch.as_tensor(np.stack([s[key] for s in scenarios]), device=device)
            for key in FORECAST}


def load_traces(filename, certificate):
    path = PRIVATE / filename
    assert sha(path) == certificate["probe_artifact_sha256"]
    with np.load(path, allow_pickle=False) as f:
        return f["traces"], f["ages"], f["rates"]


def run(device):
    seal = seal_sources()
    old = read(RESEARCH / "INDEPENDENT_SIMULATION.json")
    fixed = read(RESEARCH / "FROZEN_PROBE_SIMULATION.json")
    old_raw, ages, rates = load_traces("PYBAMM_PROBES.npz", old)
    fixed_raw, rechecked_ages, rechecked_rates = load_traces("PYBAMM_FROZEN_PROBES.npz", fixed)
    np.testing.assert_array_equal(ages, rechecked_ages)
    np.testing.assert_array_equal(rates, rechecked_rates)
    with np.load(PRIVATE / "PYBAMM_FROZEN_PROBES.npz", allow_pickle=False) as f:
        d_rpt = f["d_rpt"]
    inputs = {
        "old_history80": build_inputs(old_raw, False, device),
        "frozen_history80": build_inputs(fixed_raw, False, device),
        "frozen_last_only": build_inputs(fixed_raw, True, device),
    }
    queries = torch.tensor(spec()["queries"], dtype=torch.float32, device=device)
    rows, effects = [], []
    max_d99_batch_roundoff = 0.0
    shapes = (len(ages), len(rates))
    for unit in units():
        model = PhysicalNet(unit["arm"]).to(device).eval()
        state = torch.load(PRIVATE / "fits" / unit["name"] / "selected.pt",
                           map_location=device, weights_only=False)
        assert state["unit"] == unit
        model.load_state_dict(state["model"], strict=True)
        for design in DESIGNS:
            with torch.inference_mode():
                out = model(inputs[design], queries, voltage=False)
            d = out["damage"][:, -1].cpu().numpy().reshape(shapes).astype(np.float64)
            previous = out["damage"][:, -2].cpu().numpy().reshape(shapes).astype(np.float64)
            if design == "frozen_last_only":
                max_d99_batch_roundoff = max(max_d99_batch_roundoff, float(np.ptp(previous)))
                np.testing.assert_allclose(previous, previous[0, 0], rtol=0, atol=1e-7)
            film = out["film"][:, -1].cpu().numpy().reshape(shapes).astype(np.float64)
            anchor = out["anchor"].cpu().numpy().reshape(shapes).astype(np.float64)
            forecast = out["soh"].cpu().numpy().reshape(*shapes, len(queries)).astype(np.float64)
            for i, j in np.ndindex(*shapes):
                truth = (old["stress_probe_truth"][i * len(rates) + j]["effective_RPT_capacity_loss"]
                         if design == "old_history80" else float(d_rpt[i]))
                rows.append(dict(unit, design=design, aging_cycles=int(ages[i]),
                                 probe_C_rate=float(rates[j]), d_rpt=truth, d_99=previous[i, j],
                                 d_100=d[i, j], last_step_increment=d[i, j] - previous[i, j],
                                 film_100_Ohm=film[i, j], predicted_anchor=anchor[i, j],
                                 query_101_soh=forecast[i, j, 0], query_5000_soh=forecast[i, j, -1]))
            load_span = np.ptp(d, axis=1)
            age_delta = float((d[-1] - d[0]).mean())
            effects.append(dict(unit, design=design,
                                mean_same_age_load_range_d=float(load_span.mean()),
                                maximum_same_age_load_range_d=float(load_span.max()),
                                mean_old_minus_new_d=age_delta,
                                mean_absolute_old_minus_new_d=float(np.abs(d[-1] - d[0]).mean()),
                                age_ordered_all_loads=bool((np.diff(d, axis=0) > 0).all()),
                                load_range_gt_abs_age_delta=bool(load_span.mean() > abs(age_delta)),
                                mean_same_age_load_range_anchor=float(np.ptp(anchor, axis=1).mean()),
                                mean_same_age_load_range_forecast=float(np.ptp(forecast, axis=1).mean()),
                                mean_old_minus_new_film_Ohm=float((film[-1] - film[0]).mean()),
                                max_abs_d99_minus_d100=float(np.abs(d-previous).max())))

    historical = PUBLIC / "SIMULATOR_MATCHED_EFFECTS.csv"
    with historical.open(encoding="utf-8-sig", newline="") as stream:
        prior = {r["name"]: r for r in csv.DictReader(stream)}
    comparable = [
        abs(row["mean_same_age_load_range_d"] - float(prior[row["name"]]["average_same_state_load_range_d"]))
        for row in effects if row["design"] == "old_history80"
    ]
    assert max(comparable) < 1e-7
    table(PUBLIC / "FROZEN_LAST_LOAD_ASSAY.csv", rows)
    table(PUBLIC / "FROZEN_LAST_LOAD_EFFECTS.csv", effects)
    write(RESEARCH / "FROZEN_LAST_LOAD_RECEIPT.json", dict(
        status="COMPLETE", source_seal_sha256=seal, new_optimizer_updates=0,
        designs=list(DESIGNS), rows=len(rows), units=len(units()), matched_rows=len(effects),
        fixed_history="all nine scenarios share first 99 slots with age-0 0.55C frozen trace",
        history80="first 20 reference slots shared; 80 slots replaced simultaneously",
        rpts_passed_to_network=False, fixed_99_features_exact=True,
        fixed_99_state_atol=1e-7, fixed_99_state_max_abs_batch_spread=max_d99_batch_roundoff,
        legacy_effect_replay_max_abs_difference=max(comparable),
        legacy_effect_table_sha256=sha(historical),
        input_artifact_sha256=fixed["probe_artifact_sha256"],
        results_sha256={name: sha(PUBLIC / name) for name in
                        ("FROZEN_LAST_LOAD_ASSAY.csv", "FROZEN_LAST_LOAD_EFFECTS.csv")}))
    print("FROZEN_LAST_LOAD_COMPLETE", len(rows), "legacy replay", max(comparable), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.device)
