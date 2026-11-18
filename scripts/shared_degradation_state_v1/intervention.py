"""Read out inferred d under independent, fixed-timing simulator interventions."""
import argparse

import numpy as np
import torch

from .data import PRIVATE, PUBLIC, RESEARCH, read, sha, write
from .evaluate import seal_sources, table
from .fit import spec, units
from .model import PhysicalNet
from .observations import geometry, make_view
from .data import FORECAST


def run(device):
    seal = seal_sources()
    report = read(RESEARCH/"INDEPENDENT_SIMULATION.json")
    path = PRIVATE/"PYBAMM_PROBES.npz"
    assert sha(path)==report["probe_artifact_sha256"]
    with np.load(path,allow_pickle=False) as probe:
        traces, ages, rates = (probe[k] for k in ("traces","ages","rates"))
    scenarios = []
    for n, trace in enumerate(traces):
        raw = np.zeros((100,2,150,3),dtype=np.float32)
        raw[:20,1] = traces[1]
        raw[20:,1] = trace
        mask = np.zeros(raw.shape[:-1],dtype=bool)
        mask[:,1] = True
        scenarios.append(make_view(geometry(raw,mask,already_discharge_positive=True),"full"))
    given = {k:torch.as_tensor(np.stack([sc[k] for sc in scenarios]),device=device) for k in FORECAST}
    queries = torch.as_tensor(spec()["queries"],device=device,dtype=torch.float32)
    rows, summary = [], []
    for unit in units():
        model = PhysicalNet(unit["arm"]).to(device).eval()
        ck = torch.load(PRIVATE/"fits"/unit["name"]/"selected.pt",map_location=device,weights_only=False)
        model.load_state_dict(ck["model"])
        with torch.inference_mode():
            out = model(given,queries,voltage=False)
        inferred = out["damage"][:,-1].cpu().numpy().reshape(len(ages),len(rates))
        film = out["film"][:,-1].cpu().numpy().reshape(inferred.shape)
        for i,j in np.ndindex(*inferred.shape):
            row = report["stress_probe_truth"][i*len(rates)+j]
            rows.append(dict(unit,age_cycles=int(ages[i]),probe_C_rate=float(rates[j]),
                             effective_RPT_capacity_loss=row["effective_RPT_capacity_loss"],
                             simulated_SEI_overpotential_over_I_Ohm=row["effective_SEI_overpotential_over_I_Ohm"],
                             inferred_effective_damage=float(inferred[i,j]),inferred_film_Ohm=float(film[i,j])))
        summary.append(dict(unit,average_same_state_load_range_d=float(np.ptp(inferred,axis=1).mean()),
                           mean_old_minus_new_d=float((inferred[-1]-inferred[0]).mean()),
                           age_ordered_at_all_loads=bool((np.diff(inferred,axis=0)>0).all()),
                           mean_old_minus_new_film_Ohm=float((film[-1]-film[0]).mean())))
    table(PUBLIC/"SIMULATOR_ASSAY.csv",rows)
    table(PUBLIC/"SIMULATOR_MATCHED_EFFECTS.csv",summary)
    write(RESEARCH/"SIMULATOR_INFERENCE_RECEIPT.json",dict(status="COMPLETE",seal_sha256=seal,units=len(summary),
        scenario_design="20 identical reference probe slots plus 80 repeats of the tested snapshot",
        repeats_are_synthetic_history_slots_not_aging_cycles=True, rows=len(rows),
        does_not_use_labels_for_inference=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(2)
    run(args.device)
