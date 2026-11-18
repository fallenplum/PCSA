"""Independent dense SOH replay and matched same-battery effect tables."""
import csv

import numpy as np

from .data import FOLDS, PRIVATE, PUBLIC, RESEARCH, read, sha, write
from .evaluate import table
from .fit import WINDOWS, spec, units
from .model import ARMS


def verify():
    scored = read(RESEARCH/"TARGET_EVALUATION.json")
    if scored["status"] != "COMPLETE" or scored["source_seal_sha256"] != sha(RESEARCH/"SOURCE_SELECTIONS_SEALED.json"):
        raise ValueError("Target evaluation has not been authenticated")
    for name,digest in scored["tables"].items():
        assert sha(PUBLIC/name)==digest
    matrix = {(m,s,d,w):[] for d in FOLDS for w in WINDOWS for m in ARMS for s in spec()["seeds"]}
    matrix.update({("Ridge","deterministic",d,w):[] for d in FOLDS for w in WINDOWS})
    maximum_replay_discrepancy = 0.
    with (PUBLIC/"TRAJECTORY_RISK.csv").open(encoding="utf-8-sig",newline="") as stream:
        observed = {(r["model"],r["seed"],r["domain"],r["window"]):r
                    for r in csv.DictReader(stream) if r["domain"] and r["seed"]}
    roster = units() + [dict(name=f"{d}__Ridge",fold=d,arm="Ridge",seed="deterministic") for d in FOLDS]
    q = np.asarray(spec()["queries"])
    ref = {}
    state_rows = []
    anchor_rows = []
    for u in roster:
        with np.load(PRIVATE/"evaluations"/f'{u["name"]}.npz',allow_pickle=False) as a:
            labels, masks, ids, queries = (a[x] for x in ("target","mask","ids","queries"))
            anchor_ok = a["anchor_capacity_state"].reshape(-1)==1
            anchor_e = (a["anchor"] - a["anchor_label"].reshape(-1))[anchor_ok]
            meta = dict(model=u["arm"],seed=u["seed"],domain=u["fold"])
            anchor_rows.append(dict(**meta,cells=len(anchor_e),
                                    anchor_MAE=float(np.abs(anchor_e).mean()) if len(anchor_e) else None,
                                    anchor_bias=float(anchor_e.mean()) if len(anchor_e) else None))
            if "voltage_diagnostics" in a:
                d = a["voltage_diagnostics"]
                z = d[d[:,0]>0]
                state_rows.append(dict(**meta,cells=len(z),voltage_points=int(z[:,0].sum()),
                    gamma_below_1mOhm=int((z[:,2]<.001).sum()),
                    gamma_over_170mOhm=int((z[:,2]>.17).sum()),
                    mean_gamma_Ohm=float(z[:,2].mean()) if len(z) else None,
                    mean_end_damage=float(z[:,3].mean()) if len(z) else None,
                    mean_abs_offset_Ah=float(z[:,4].mean()) if len(z) else None,
                    mean_abs_p_init_V=float(z[:,5].mean()) if len(z) else None,
                    mean_ref_projection_V=float(z[:,6].mean()) if len(z) else None))
            if u["fold"] not in ref:
                ref[u["fold"]] = labels, masks, ids
            for expected,current in zip(ref[u["fold"]],(labels,masks,ids)):
                np.testing.assert_array_equal(expected,current)
            assert len(ids)==FOLDS[u["fold"]]
            for i,pred in enumerate(queries):
                for w,(left,right) in WINDOWS.items():
                    points = [j for j in range(left-1,right) if masks[i,j] and labels[i,j]>.01]
                    if not points:
                        matrix[u["arm"],u["seed"],u["fold"],w].append(None)
                        continue
                    e = np.interp(np.asarray(points)+1,q,pred) - labels[i,points]
                    matrix[u["arm"],u["seed"],u["fold"],w].append(
                        (100*np.mean(np.abs(e)/labels[i,points]),np.mean(np.abs(e)),np.sqrt(np.mean(e**2))))
    for (m,s,d,w), risks in matrix.items():
        row = observed[m,str(s),d,w]
        chosen = [r for r in risks if r is not None]
        assert len(chosen)==int(row["batteries"])
        if chosen:
            for k,val in zip(("MAPE","MAE","RMSE"),np.mean(chosen,0)):
                maximum_replay_discrepancy=max(maximum_replay_discrepancy,abs(float(row[k])-val))
    assert maximum_replay_discrepancy <= 1e-11

    rows = []
    for model in (*ARMS[1:],"Ridge"):
        for window in WINDOWS:
            all_vals = []
            for fold in FOLDS:
                good = np.asarray([value is not None for value in matrix["P-Shared",spec()["seeds"][0],fold,window]])
                candidate = np.asarray([[vals for vals in matrix["P-Shared",s,fold,window] if vals is not None]
                                        for s in spec()["seeds"]]).mean(0)
                control = np.asarray([[vals for vals in matrix[model,s,fold,window] if vals is not None]
                                      for s in (["deterministic"] if model=="Ridge" else spec()["seeds"])]).mean(0)
                assert candidate.shape==control.shape
                delta = control-candidate
                if good.any():
                    all_vals.append(delta)
                rows.append(effect(model,window,fold,delta))
            rows.append(effect(model,window,"pooled",np.concatenate(all_vals) if all_vals else np.empty((0,3))))
    table(PUBLIC/"SAME_BATTERY_EFFECTS.csv",rows)
    table(PUBLIC/"STATE_DIAGNOSTICS.csv",state_rows)
    table(PUBLIC/"ANCHOR_RISK.csv",anchor_rows)
    write(RESEARCH/"INDEPENDENT_SCORE_REPLAY.json",dict(status="PASS",units=len(roster),
          maximum_absolute_difference=maximum_replay_discrepancy,common_label_masks_checked=True,
          derived_tables={n:sha(PUBLIC/n) for n in ("SAME_BATTERY_EFFECTS.csv","STATE_DIAGNOSTICS.csv","ANCHOR_RISK.csv")}))
    print("INDEPENDENT_REPLAY_COMPLETE",len(roster),maximum_replay_discrepancy,flush=True)


def effect(control,window,fold,delta):
    return dict(baseline=control,window=window,domain=fold,batteries=len(delta),
                **{f"control_minus_shared_{k}":float(delta[:,i].mean()) if len(delta) else None
                   for i,k in enumerate(("MAPE","MAE","RMSE"))},
                improved=int((delta[:,0]>0).sum()) if len(delta) else 0,
                worsened=int((delta[:,0]<0).sum()) if len(delta) else 0)


if __name__=="__main__":
    verify()
