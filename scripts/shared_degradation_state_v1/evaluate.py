"""Seal all source selections, then perform the common target-only scoring."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
import torch

from .data import FOLDS, PRIVATE, PUBLIC, RESEARCH, read, role, sha, write
from .fit import Store, dense, metrics, native, predict, save, spec, summarize, units
from .model import ARMS, PhysicalNet
from .observations import _blocks
from .ridge import ALPHAS, fit_predictions, summary


def table(path, rows):
    cols = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        out = csv.DictWriter(f,cols)
        out.writeheader()
        out.writerows(rows)


def source_ridge(baseline):
    with np.load(PRIVATE/"OBSERVATIONS.npz", allow_pickle=False) as pack:
        features = summary(pack["full/features"])
        lookup = {name:i for i,name in enumerate(pack["ids"].astype(str))}
    for fold in FOLDS:
        selected = PRIVATE/"ridge"/f"{fold}.npz"
        receipt = PUBLIC/"ridge"/f"{fold}.json"
        if receipt.is_file():
            if sha(selected)!=read(receipt)["checkpoint_sha256"]:
                raise ValueError("Ridge checkpoint differs")
            continue
        train,val = role(baseline,fold,"train"),role(baseline,fold,"val")
        train_x,val_x = (features[[lookup[str(name)] for name in p["ids"]]] for p in (train,val))
        mu,scale = train_x.mean(0),train_x.std(0).clip(1e-6)
        train_x,val_x = (train_x-mu)/scale,(val_x-mu)/scale
        q = train["query_records"]-1
        y = np.column_stack((native(train["anchor_label_encoded"]).reshape(-1),
                             native(train["target_encoded"][:,q])))
        mask = np.column_stack((train["anchor_capacity_state"].reshape(-1)==1,train["loss_mask"][:,q]))
        vy = native(val["target_encoded"])
        results = []
        best, pick = float("inf"), None
        for alpha in ALPHAS:
            p, params = fit_predictions(train_x,y,mask,val_x,alpha)
            val_risk = summarize(metrics(vy,val["score_mask"],dense(q+1,p[:,1:])))["full"]["MAPE"]
            results.append(dict(alpha=alpha,validation_MAPE=val_risk))
            if val_risk < best:
                best,pick = val_risk,(alpha,*params)
        alpha,coefficients,bias = pick
        save(selected,mean=mu,std=scale,weights=coefficients,anchor_and_query_bias=bias)
        write(receipt,dict(status="COMPLETE",fold=fold,model="Ridge",selected_alpha=alpha,
                          source_validation=results,target_label_reads=0,checkpoint_sha256=sha(selected)))
        print("RIDGE_SOURCE_COMPLETE",fold,alpha,flush=True)


def seal_sources():
    actual = {}
    lock = sha(RESEARCH/"SOURCE_EXECUTION_LOCK.json")
    for unit in units():
        name = unit["name"]
        receipt = PUBLIC/"fits"/f"{name}.json"
        out = read(receipt)
        folder = PRIVATE/"fits"/name
        if out["unit"] != unit or out["lock_sha256"] != lock or out["target_label_reads"] != 0:
            raise ValueError("Source identity mismatch")
        for path,field in (("selected.pt","checkpoint_sha256"),("history.json","history_sha256"),
                           ("source_val.npz","source_prediction_sha256")):
            if sha(folder/path) != out[field]:
                raise ValueError(f"Inconsistent source artifact {name}/{path}")
        actual[name] = sha(receipt)
    for fold in FOLDS:
        receipt = PUBLIC/"ridge"/f"{fold}.json"
        row = read(receipt)
        if row["target_label_reads"] or sha(PRIVATE/"ridge"/f"{fold}.npz") != row["checkpoint_sha256"]:
            raise ValueError("Inconsistent Ridge source identity")
        actual[f"{fold}__Ridge"] = sha(receipt)
    report = dict(status="SEALED", source_lock_sha256=lock, neural_fits=len(units()), ridge_fits=len(FOLDS),
                  fit_receipts=actual,target_label_reads_before_seal=0)
    path = RESEARCH/"SOURCE_SELECTIONS_SEALED.json"
    if path.exists():
        if report != read(path):
            raise ValueError("Previous source selections differ")
    else:
        write(path,report)
    return sha(path)


def append_risks(accumulator, model, seed, fold, ids, scores):
    for window, risk in scores.items():
        for j,battery in enumerate(ids.astype(str)):
            record = dict(model=model,seed=seed,domain=fold,window=window,cell=battery,
                          points=int(risk["points"][j]))
            record.update({key:float(risk[key][j]) if risk["points"][j] else None
                           for key in ("MAPE","MAE","RMSE")})
            accumulator.append(record)


def aggregate(rows):
    summary = []
    for by in (("model","seed","domain","window"),("model","seed","window"),
               ("model","domain","window"),("model","window")):
        grouped = defaultdict(list)
        for row in rows:
            grouped[tuple(row[k] for k in by)].append(row)
        for key, members in grouped.items():
            configs = dict(zip(by,key))
            supported = [r for r in members if r["points"]]
            by_domain = defaultdict(list)
            for r in supported:
                by_domain[r["domain"]].append(r)
            summary.append(dict(**configs, domains=len(by_domain),batteries=len({r["cell"] for r in supported}),
                point_seed_presentations=sum(r["points"] for r in supported),
                **{k:float(np.mean([r[k] for r in supported])) if supported else None
                   for k in ("MAPE","MAE","RMSE")},
                **{f"domain_equal_{k}":float(np.mean([np.mean([r[k] for r in values])
                    for values in by_domain.values()])) if supported else None for k in ("MAPE","MAE","RMSE")}))
    return summary


def masked_linear_voltage(store, positions):
    voltage = store.base["gt_voltage"][positions].cpu().numpy()
    valid = store.base["valid"][positions].cpu().numpy()
    q = store.base["q"][positions].cpu().numpy()
    support = store.views["evaluation_blocks"]["voltage_mask"][positions].cpu().numpy()
    counts = support.reshape(len(q),-1).sum(-1)
    totals = np.zeros(len(q))
    for j in range(len(q)):
        available = valid[j] & ~_blocks(valid[j],"evaluation_blocks")
        for k,p in np.ndindex(100,2):
            t, s = available[k,p], support[j,k,p]
            if s.any():
                y = np.interp(q[j,k,p,s], q[j,k,p,t], voltage[j,k,p,t])
                totals[j] += np.abs(y-voltage[j,k,p,s]).sum()
    return counts, totals / counts.clip(1)


def evaluate(baseline, device):
    seal = seal_sources()
    store = Store(device)
    cell_rows, diagnostics, changes = [], [], []
    for fold in FOLDS:
        pack = role(baseline,fold,"test",sealed=True)
        y = native(pack["target_encoded"])
        p = store.positions(pack["ids"])
        positions = np.arange(5000)[None]
        support = pack["score_mask"] & (y>.01) & (positions>=100)
        pairs = support[:,1:] & support[:,:-1]
        rises = (np.diff(y,axis=-1)>.0001) & pairs
        changes.append(dict(domain=fold,registered_cells=len(y),adjacent_legal_pairs=int(pairs.sum()),
                            rises_over_0_0001_SOH=int(rises.sum()),cells_with_rise=int(rises.any(1).sum())))
        counts, errors = masked_linear_voltage(store,p)
        good = counts>0
        diagnostics.append(dict(model="Q-linear interpolation",seed="deterministic",domain=fold,
                                cells=int(good.sum()),points=int(counts.sum()),
                                heldout_voltage_MAE_V=float(errors[good].mean()) if good.any() else None))
        with np.load(PRIVATE/"ridge"/f"{fold}.npz",allow_pickle=False) as ridge:
            x = summary(store.views["full"]["features"][p].cpu().numpy())
            r = (x-ridge["mean"])/ridge["std"]@ridge["weights"]+ridge["anchor_and_query_bias"]
        pred = dense(store.queries_np,r[:,1:])
        append_risks(cell_rows,"Ridge","deterministic",fold,pack["ids"],metrics(y,pack["score_mask"],pred))
        save(PRIVATE/"evaluations"/f"{fold}__Ridge.npz",ids=pack["ids"],queries=r[:,1:],anchor=r[:,0],
             target=y,mask=pack["score_mask"],anchor_label=native(pack["anchor_label_encoded"]),
             anchor_capacity_state=pack["anchor_capacity_state"])
        for unit in (u for u in units() if u["fold"]==fold):
            name = unit["name"]
            model = PhysicalNet(unit["arm"]).to(store.device)
            selected = torch.load(PRIVATE/"fits"/name/"selected.pt",map_location=device,weights_only=False)
            if selected["unit"] != unit:
                raise ValueError("Selected identity differs")
            model.load_state_dict(selected["model"])
            out = predict(model,store,pack)
            append_risks(cell_rows,unit["arm"],unit["seed"],fold,pack["ids"],out["scores"])
            d = out["voltage_diagnostics"]
            take = d[:,0]>0
            row = dict(model=unit["arm"],seed=unit["seed"],domain=fold,cells=int(take.sum()),
                       points=int(d[:,0].sum()),heldout_voltage_MAE_V=float(d[take,1].mean()) if take.any() else None)
            for j,key in enumerate(("coupling_Ohm","d_100","abs_offset_Ah","abs_run_p_init_V","reference_projection_adjustment_V"),2):
                row[key] = float(np.median(d[take,j])) if take.any() else None
            diagnostics.append(row)
            save(PRIVATE/"evaluations"/f"{name}.npz",ids=pack["ids"],queries=out["queries"],anchor=out["anchor"],
                 target=y,mask=pack["score_mask"],anchor_label=native(pack["anchor_label_encoded"]),
                 anchor_capacity_state=pack["anchor_capacity_state"],voltage_diagnostics=d)
        print("TARGET_FOLD_COMPLETE",fold,flush=True)
    table(PRIVATE/"CELL_METRICS_PRIVATE.csv",cell_rows)
    table(PUBLIC/"TRAJECTORY_RISK.csv",aggregate(cell_rows))
    table(PUBLIC/"HELDOUT_VOLTAGE.csv",diagnostics)
    table(PUBLIC/"TARGET_NONMONOTONIC.csv",changes)
    write(RESEARCH/"TARGET_EVALUATION.json",dict(status="COMPLETE",source_seal_sha256=seal,folds=len(FOLDS),
          models=[*ARMS,"Ridge"],neurally_fitted_units=len(units()),deterministic_ridge_units=len(FOLDS),
          rows=len(cell_rows),tables={name:sha(PUBLIC/name) for name in
             ("TRAJECTORY_RISK.csv","HELDOUT_VOLTAGE.csv","TARGET_NONMONOTONIC.csv")}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--ridge-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    source_ridge(args.baseline)
    if not args.ridge_only:
        evaluate(args.baseline,args.device)


if __name__ == "__main__":
    main()
