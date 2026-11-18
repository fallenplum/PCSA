"""Source-only training, split-preserving prediction and selected-weight audit."""
import argparse
import csv
import os
from pathlib import Path
import time

import numpy as np
import torch

from .data import CONFIG, FOLDS, FORECAST, GEOMETRY, PRIVATE, PUBLIC, RESEARCH, read, role, sha, write
from .model import ARMS, INPUTS, PhysicalNet

WINDOWS = dict(full=(101,5000), near=(101,200), mid=(201,500),
               far800=(501,800), far1000=(501,1000), tail=(1001,5000))


def spec():
    return read(CONFIG/"SPEC.json")


def units():
    return [dict(arm=arm, fold=fold, seed=seed, name=f"{fold}__{arm}__{seed}")
            for seed in spec()["seeds"] for fold in FOLDS for arm in ARMS]


def runtime_hashes():
    folder = Path(__file__).parent
    return {p.name:sha(p) for p in sorted(folder.glob("*.py")) if p.name in
            ("model.py", "observations.py", "data.py", "fit.py", "ridge.py")}


def authorize():
    receipt = read(PRIVATE/"OBSERVATIONS_RECEIPT.json")
    gate = read(RESEARCH/"EQUATION_ACCEPTANCE.json")
    if gate["status"] != "PASS" or sha(PRIVATE/"OBSERVATIONS.npz") != receipt["sha256"]:
        raise ValueError("Code and input acceptance required")
    resultant = dict(code=runtime_hashes(), spec_sha256=sha(CONFIG/"SPEC.json"),
                     observations=receipt["sha256"], auth_sha256=sha(CONFIG/"BENCHMARK_SOURCE_AUTHENTICATION.json"),
                     units=units(), target_labels_opened=0)
    p = RESEARCH/"SOURCE_EXECUTION_LOCK.json"
    if p.exists() and read(p) != resultant:
        raise ValueError("Execution identity already registered")
    write(p, resultant)
    return resultant


class Store:
    def __init__(self, device):
        self.device = torch.device(device)
        with np.load(PRIVATE/"OBSERVATIONS.npz", allow_pickle=False) as array:
            self.ids = {name:j for j,name in enumerate(array["ids"].astype(str))}
            self.base = {k:torch.from_numpy(array[k]).to(self.device) for k in GEOMETRY}
            self.views = {}
            for mode in ("full", "train_blocks", "evaluation_blocks"):
                keys = [k for k in (FORECAST if mode == "full" else INPUTS+("voltage_mask",))
                        if k not in self.base]
                self.views[mode] = {k:torch.from_numpy(array[f"{mode}/{k}"]).to(self.device) for k in keys}
        self.queries_np = np.asarray(spec()["queries"], dtype=np.int64)
        self.queries = torch.as_tensor(self.queries_np, device=self.device, dtype=torch.float32)

    def positions(self, ids):
        return torch.as_tensor([self.ids[str(name)] for name in ids], device=self.device)

    def inputs(self, idx, mode):
        view = self.views[mode]
        keys = FORECAST if mode == "full" else INPUTS
        return {k:(self.base[k] if k in self.base else view[k])[idx] for k in keys}


def native(encoded):
    return (.8 + .2 * encoded.astype(np.float32)).astype(np.float64)


def dense(queries, prediction):
    return np.stack([np.interp(np.arange(1,5001), queries, x) for x in prediction])


def metrics(y, mask, prediction):
    support = mask & (y > .01) & (np.arange(5000)[None] >= 100)
    error = prediction - y
    rows = {}
    for name, (left, right) in WINDOWS.items():
        m = support[:,left-1:right]
        e = error[:,left-1:right]
        yy = y[:,left-1:right]
        count = m.sum(1)
        valid = count > 0
        size = count.clip(1)
        rr = dict(MAPE=100*np.where(m, np.abs(e)/np.where(m,yy,1),0).sum(1)/size,
                  MAE=np.where(m,np.abs(e),0).sum(1)/size,
                  RMSE=np.sqrt(np.where(m,e**2,0).sum(1)/size))
        rows[name] = dict(points=count, **{k: np.where(valid,v,np.nan) for k,v in rr.items()})
    return rows


def summarize(rows):
    return {w:dict(batteries=int((r["points"]>0).sum()), points=int(r["points"].sum()),
                   **{k:float(np.nanmean(r[k])) if (r["points"]>0).any() else None
                      for k in ("MAPE", "MAE", "RMSE")}) for w,r in rows.items()}


def masked_cell_mse(error, mask):
    count = mask.sum(-1)
    active = count > 0
    means = torch.where(mask, error.square(), 0.).sum(-1) / count.clamp_min(1)
    return (means * active).sum() / active.sum().clamp_min(1)


@torch.no_grad()
def predict(model, store, pack, *, voltage_diagnostics=True):
    indices = store.positions(pack["ids"])
    queries, anchors, diagnostics = [], [], []
    model.eval()
    for positions in indices.split(16):
        out = model(store.inputs(positions,"full"), store.queries, voltage=False)
        queries.append(out["soh"].cpu().numpy())
        anchors.append(out["anchor"].cpu().numpy())
        if voltage_diagnostics:
            masked = model(store.inputs(positions,"evaluation_blocks"), store.queries)
            mask = store.views["evaluation_blocks"]["voltage_mask"][positions]
            count = mask.flatten(1).sum(-1)
            voltage_error = (masked["voltage"] - store.base["gt_voltage"][positions]).abs()
            mae = torch.where(mask,voltage_error,0).flatten(1).sum(-1) / count.clamp_min(1)
            adjustment = (masked["reference_potential"]-masked["reference_unprojected"]).abs().flatten(1).mean(-1)
            diagnostics.append(torch.stack((count, mae, masked["gamma"], masked["damage"][:,-1],
                                            masked["offset"].abs().flatten(1).mean(-1),
                                            masked["initial_p"].abs().flatten(1).mean(-1),
                                            adjustment),1).cpu().numpy())
    out = dict(queries=np.concatenate(queries), anchor=np.concatenate(anchors))
    if diagnostics:
        out["voltage_diagnostics"] = np.concatenate(diagnostics)
    out["prediction"] = dense(store.queries_np, out["queries"])
    out["scores"] = metrics(native(pack["target_encoded"]), pack["score_mask"], out["prediction"])
    if not np.isfinite(out["prediction"]).all() or (out["scores"]["full"]["points"]==0).any():
        raise ValueError("Nonfinite prediction or empty registered battery score")
    return out


def save(path, **arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state,temp)
    temp.replace(path)


def fit(store, baseline, unit):
    cfg = spec()
    arm, fold, seed, name = (unit[k] for k in ("arm","fold","seed","name"))
    receipt = PUBLIC/"fits"/f"{name}.json"
    folder = PRIVATE/"fits"/name
    folder.mkdir(parents=True,exist_ok=True)
    lock_hash = sha(RESEARCH/"SOURCE_EXECUTION_LOCK.json")
    if receipt.exists():
        done = read(receipt)
        if done["lock_sha256"] != lock_hash or sha(folder/"selected.pt") != done["checkpoint_sha256"]:
            raise ValueError("Historical selected checkpoint or run identity differs")
        return
    train, val = role(baseline,fold,"train"), role(baseline,fold,"val")
    x = store.positions(train["ids"])
    q = store.queries_np - 1
    y_np = native(train["target_encoded"][:,q]).astype(np.float32)
    query_mask = torch.as_tensor(train["loss_mask"][:,q], device=store.device)
    y = torch.where(query_mask,torch.as_tensor(y_np,device=store.device),0.)
    anchor_mask = torch.as_tensor(train["anchor_capacity_state"].reshape(-1)==1, device=store.device)
    anchors = torch.where(anchor_mask, torch.as_tensor(native(train["anchor_label_encoded"]).reshape(-1),
                              device=store.device,dtype=torch.float32),0.)
    v = store.base["gt_voltage"][x][store.base["valid"][x]]
    voltage_var = max(float(v.var(unbiased=False)),1e-4)
    del v
    torch.manual_seed(seed)
    model = PhysicalNet(arm).to(store.device)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["optimizer"]["lr"],weight_decay=cfg["optimizer"]["weight_decay"])
    rng = np.random.default_rng(seed)
    update, best, best_update, stale, epoch, cursor, seen = 0, float("inf"), 0, 0, 0, 0, 0
    order = rng.permutation(len(x))
    history = []
    last_path = folder/"last.pt"
    if last_path.exists():
        state = torch.load(last_path,map_location=store.device,weights_only=False)
        if state["lock"] != lock_hash or state["unit"] != unit:
            raise ValueError("Resume with incompatible lock")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        update,best,best_update,stale,epoch,cursor,seen = state["progress"]
        order, history = state["order"], state["history"]
        rng.bit_generator.state = state["rng"]
    began = time.perf_counter()
    prior = float(state["elapsed"]) if last_path.exists() else 0.
    losses = np.zeros(4, dtype=np.float64)
    while update < cfg["max_updates"] and (update < cfg["earliest_stop"] or stale < cfg["patience"]):
        model.train()
        if cursor == len(x):
            cursor, epoch = 0, epoch+1
            order = rng.permutation(len(x))
        idx = torch.as_tensor(order[cursor:cursor+cfg["batch_size"]],device=store.device)
        pos = x[idx]
        opt.zero_grad(set_to_none=True)
        output = model(store.inputs(pos,"full"),store.queries,voltage=False)
        future = masked_cell_mse(output["soh"]-y[idx],query_mask[idx])
        anchor_loss = masked_cell_mse((output["anchor"]-anchors[idx])[:,None],anchor_mask[idx,None])
        masked = model(store.inputs(pos,"train_blocks"),store.queries)
        vm = store.views["train_blocks"]["voltage_mask"][pos].flatten(1)
        voltage = masked_cell_mse((masked["voltage"]-store.base["gt_voltage"][pos]).flatten(1),vm) / voltage_var
        loss = future + anchor_loss + cfg["objective"]["lambda_voltage"] * voltage
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite training objective")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["optimizer"]["clip"],error_if_nonfinite=True)
        opt.step()
        update += 1
        cursor += len(idx)
        seen += len(idx)
        losses += torch.stack((future, anchor_loss, voltage, grad)).detach().cpu().numpy()
        if update % cfg["validate_every"] != 0:
            continue
        validation = predict(model,store,val)
        source = summarize(validation["scores"])
        risk = source["full"]["MAPE"]
        improved = risk < best-1e-12
        if improved:
            best,best_update,stale = risk,update,0
            checkpoint(folder/"selected.pt",dict(model=model.state_dict(),unit=unit,update=update,lock=lock_hash))
        else:
            stale += 1 if update >= cfg["earliest_stop"]-cfg["patience"]*cfg["validate_every"] else 0
        diag = validation["voltage_diagnostics"]
        supported = diag[:,0] > 0
        row = dict(update=update, validation_MAPE=risk,best=best,best_update=best_update,stale=stale,
                   loss_components=(losses/cfg["validate_every"]).tolist(),
                   source_heldout_voltage_MAE=float(diag[supported,1].mean()) if supported.any() else None)
        history.append(row)
        losses[:] = 0
        checkpoint(last_path,dict(model=model.state_dict(),optimizer=opt.state_dict(),unit=unit,
            lock=lock_hash,elapsed=prior+time.perf_counter()-began, history=history,order=order,
            rng=rng.bit_generator.state,progress=(update,best,best_update,stale,epoch,cursor,seen)))
        write(PUBLIC/"progress"/f"{name}.json",row)
        print("SOURCE_VALIDATION",name,update,round(risk,5),round(best,5),flush=True)
    selected = torch.load(folder/"selected.pt",map_location=store.device,weights_only=False)
    assert selected["update"] == best_update and best_update > 0
    model.load_state_dict(selected["model"])
    output = predict(model,store,val)
    exact = summarize(output["scores"])["full"]["MAPE"]
    if abs(exact-best)>1e-8:
        raise ValueError("Selected checkpoint does not reproduce source validation")
    save(folder/"source_val.npz",ids=val["ids"],queries=output["queries"],anchor=output["anchor"],
         voltage_diagnostics=output["voltage_diagnostics"])
    write(folder/"history.json",history)
    write(receipt, dict(status="COMPLETE",unit=unit,lock_sha256=lock_hash,updates=update,
        selected_update=best_update,source_validation=summarize(output["scores"]),
        source_voltage_variance_V2=voltage_var,samples=seen,training_seconds=prior+time.perf_counter()-began,
        parameters=sum(p.numel() for p in model.parameters()),target_label_reads=0,
        checkpoint_sha256=sha(folder/"selected.pt"),history_sha256=sha(folder/"history.json"),
        source_prediction_sha256=sha(folder/"source_val.npz"),
        device=torch.cuda.get_device_name(store.device) if store.device.type=="cuda" else "CPU",
        torch_version=str(torch.__version__)))
    print("SOURCE_FIT_COMPLETE",name,update,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", default=1, type=int)
    parser.add_argument("--worker", default=0, type=int)
    parser.add_argument("--unit")
    parser.add_argument("--seal-input-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    if args.seal_input_only:
        authorize()
        return
    lock = read(RESEARCH/"SOURCE_EXECUTION_LOCK.json")
    if lock["code"] != runtime_hashes() or lock["spec_sha256"] != sha(CONFIG/"SPEC.json"):
        raise ValueError("Registered source lock differs")
    candidates = ([u for u in units() if u["name"]==args.unit] if args.unit else
                  units()[args.worker::args.workers])
    store = Store(args.device)
    for unit in candidates:
        fit(store,args.baseline,unit)


if __name__ == "__main__":
    main()
