"""MS0/MS1: one random-K model, dense deterministic evaluation, matched D0/D3.

Source train/validation are the only rows gathered onto the device. D0/D3 have
identical initial states and three-view schedules. Only supervised uniform-K
views contribute to prediction risk; gap-stratified pair views contribute to
the D3 consistency penalty. No target EOL enters the decoder query grid.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import run_mast1_multi_anchor_transition as parent
from mast1_prediction_consistency import _corr

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/MS01_ANYTIME_BDTF_LOCK.json"
OUT = ROOT / "results/ms01_anytime_bdtf"
CFG = json.loads(LOCK.read_text(encoding="utf-8"))
EVAL_K = np.asarray(CFG["eval_stages"], dtype=np.int64)
ALL_K = np.arange(25, 101, dtype=np.int64)
TARGET_CYCLES = np.asarray(CFG["diagnostic_target_cycles_one_based"], dtype=np.int64)
GAP_BINS = CFG["gap_bins"]
H = 5000
Q = 128


def schedule(seed: int, epoch: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 901]))
    supervised = rng.integers(25, 101, size=n)
    bins = rng.integers(0, 4, size=n)
    gaps = np.asarray([rng.integers(GAP_BINS[b][0], GAP_BINS[b][1]+1) for b in bins])
    ka = np.asarray([rng.integers(25, 101-g) for g in gaps])
    cutoffs = np.stack([supervised, ka, ka+gaps], axis=-1).astype(np.int64)
    return rng.permutation(n).astype(np.int64), cutoffs, bins


def query_grid(k: torch.Tensor) -> torch.Tensor:
    fraction = torch.linspace(0, 1, Q, device=k.device)
    return torch.round(k[:, None] + (H-1-k[:, None]) * fraction).long()


def interpolate_at(values: torch.Tensor, grid: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    right = torch.searchsorted(grid.contiguous(), target.contiguous(), right=False).clamp(1, Q-1)
    left = right - 1
    x0, x1 = grid.gather(1,left), grid.gather(1,right)
    w = (target - x0).float() / (x1-x0).float()
    return values.gather(1,left) + w * (values.gather(1,right) - values.gather(1,left))


class Corpus:
    def __init__(self, fold: str, device: torch.device) -> None:
        path, data, split_path = parent.n1.fold_data(fold)
        train = np.flatnonzero(data["split"].astype(str) == "train")
        val = np.flatnonzero(data["split"].astype(str) == "val")
        stats = parent.n1.fit_stats(data, train)
        self.device = device
        self.train_n = len(train)
        self.val_n = len(val)
        self.identities = {}
        self.blocks = {}
        self.prefix_match = bool(np.array_equal(data["soh_input"][np.r_[train,val]], data["soh_trajectory"][np.r_[train,val],:100]))
        for role, indices in (("train",train),("val",val)):
            curves = data["cycle_curve_data"][indices].astype(np.float32)
            curves = (curves-stats["curve_mean"][None,None,:,None]) / stats["curve_std"][None,None,:,None]
            physical = np.concatenate([data["soh_input"][indices,:,None], data["cycle_features"][indices]],axis=-1).astype(np.float32)
            physical = (physical-stats["physical_mean"]) / stats["physical_std"]
            physical[:,:,1:] = 0.0  # same N1A-V4 RAW+SOH contract
            target = data["soh_trajectory"][indices].astype(np.float32,copy=True)
            observed = data["cycle_attn_mask"][indices].astype(bool)
            mask = data["trajectory_mask"][indices].astype(bool,copy=True)
            mask[:,:100] = observed
            self.blocks[role] = {"curves":torch.from_numpy(curves).to(device),
                "physical":torch.from_numpy(physical).to(device),
                "observed":torch.from_numpy(observed).to(device),
                "target":torch.from_numpy(target).to(device),
                "mask":torch.from_numpy(mask).to(device)}
            self.identities[role] = {"battery_id":data["file_name"][indices].astype(str),
                "dataset":data["canonical_dataset_id"][indices].astype(str)}
        self.provenance = {"fold":fold,"train_count":len(train),"val_count":len(val),
            "split_sha256":parent.sha256_file(split_path),
            "corpus_source_lock":json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))["source_lock"],
            "prefix_soh_matches_trajectory":self.prefix_match,"normalization_role":"source-train only",
            "outer_test_rows_gathered":0,"outer_test_accessed":False}
        if not self.prefix_match or not self.blocks["train"]["observed"].all() or not self.blocks["val"]["observed"].all():
            raise RuntimeError("full observed first-100 prefix coverage/prefix match failed")
        # Drop the full cache, which also includes sealed outer-test rows.
        del data

    def views(self, role: str, ids: torch.Tensor, cutoffs: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
        block = self.blocks[role]
        mask = block["observed"][ids] & (torch.arange(100,device=self.device)[None,:] < cutoffs[:,None])
        curves = block["curves"][ids] * mask[:,:,None,None]
        physical = block["physical"][ids] * mask[:,:,None]
        anchor = block["target"][ids,cutoffs-1]
        return curves, physical, mask, anchor


def prediction_loss(delta: torch.Tensor, corpus: Corpus, ids: torch.Tensor, k: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    grid = query_grid(k)
    target = corpus.blocks["train"]["target"][ids].gather(1,grid)
    mask = corpus.blocks["train"]["mask"][ids].gather(1,grid)
    loss = ((delta.float()+anchor[:,None]-target).square()*mask).sum(1) / mask.sum(1).clamp_min(1)
    return loss.mean()


def pair_loss(delta: torch.Tensor, corpus: Corpus, ids: torch.Tensor, k: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    da,db = delta[1::3].float(),delta[2::3].float()
    ka,kb = k[1::3],k[2::3]
    common = query_grid(kb)
    transported = interpolate_at(da,query_grid(ka),common) - (anchor[2::3]-anchor[1::3])[:,None]
    mask = corpus.blocks["train"]["mask"][ids[2::3]].gather(1,common)
    return (((transported-db).square()*mask).sum(1) / mask.sum(1).clamp_min(1)).mean()


def infer_queries(model: nn.Module, corpus: Corpus, stages: np.ndarray, batch: int=48) -> np.ndarray:
    ids = np.repeat(np.arange(corpus.val_n),len(stages))
    ks = np.tile(stages,corpus.val_n)
    out = np.empty((len(ids),Q),dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0,len(ids),batch):
            index = torch.as_tensor(ids[start:start+batch],device=corpus.device)
            k = torch.as_tensor(ks[start:start+batch],device=corpus.device)
            curves,physical,mask,anchor = corpus.views("val",index,k)
            # Same full-precision selected inference for both cells.
            delta = model.forward_delta(curves,physical,mask,k)
            out[start:start+batch] = (delta.float()+anchor[:,None]).cpu().numpy()
    return out.reshape(corpus.val_n,len(stages),Q)


def score_queries(encoded: np.ndarray, corpus: Corpus, stages: np.ndarray) -> tuple[list[dict],list[dict],np.ndarray,np.ndarray]:
    targets = corpus.blocks["val"]["target"].cpu().numpy()*0.2+0.8
    masks = corpus.blocks["val"]["mask"].cpu().numpy()
    names,domains = corpus.identities["val"]["battery_id"],corpus.identities["val"]["dataset"]
    stage_rows, battery_rows = [],[]
    errors = np.empty((corpus.val_n,len(stages)),dtype=np.float64)
    points = np.empty((corpus.val_n,len(stages),len(TARGET_CYCLES)),dtype=np.float32)
    for j,k in enumerate(stages):
        grid = np.rint(np.linspace(k,H-1,Q)).astype(np.int64)
        prediction = np.stack([np.interp(np.arange(H),grid,encoded[i,j]) for i in range(corpus.val_n)])*0.2+0.8
        valid = masks & (np.arange(H)[None,:] >= k) & (targets > 0.01)
        error = np.abs(prediction-targets) / np.maximum(targets,0.01)*100
        errors[:,j] = (error*valid).sum(1)/valid.sum(1)
        points[:,j] = prediction[:,TARGET_CYCLES-1]
        domain_means = [float(errors[domains==d,j].mean()) for d in sorted(set(domains))]
        stage_rows.append({"K":int(k),"dataset_macro_mape_percent":float(np.mean(domain_means)),
            "battery_macro_mape_percent":float(errors[:,j].mean()),"domain_count":len(domain_means),"battery_count":len(names)})
        for i,name in enumerate(names):
            early = valid[i] & (np.arange(H)<100)
            battery_rows.append({"battery_id":str(name),"dataset":str(domains[i]),"K":int(k),
                "mape_percent":float(errors[i,j]),"valid_future_points":int(valid[i].sum()),
                "Kplus1_to100_valid_points":int(early.sum()),
                "Kplus1_to100_mape_percent":float(error[i,early].mean()) if early.any() else None})
    return stage_rows,battery_rows,errors,points


def summarize_consistency(points: np.ndarray, errors: np.ndarray, corpus: Corpus, stages: np.ndarray, kind: str) -> tuple[list[dict],list[dict]]:
    targets = corpus.blocks["val"]["target"].cpu().numpy()*0.2+0.8
    masks = corpus.blocks["val"]["mask"].cpu().numpy()[:,TARGET_CYCLES-1]
    ids = corpus.identities["val"]
    pair_indices = np.asarray(list(itertools.combinations(range(len(stages)),2)),dtype=np.int64)
    gaps = stages[pair_indices[:,1]]-stages[pair_indices[:,0]]
    summary,battery_summary = [],[]
    # The state-transport residual algebraically equals difference of absolute
    # predictions. This shortcut is exact and avoids a cancellation artifact.
    c = np.abs(points[:,pair_indices[:,0],:] - points[:,pair_indices[:,1],:])*100
    e = (errors[:,pair_indices[:,0]] + errors[:,pair_indices[:,1]])/2
    for label,low,high in (("ALL",1,75),("gap1_4",1,4),("gap5_15",5,15),("gap16_30",16,30),("gap31_50",31,50),("gap51_75",51,75)):
        take = (gaps>=low)&(gaps<=high)
        if not take.any():
            continue
        masked_c = np.where(masks[:,None,:],c[:,take,:],np.nan)
        # One observation per battery for association; future error is full
        # post-cutoff trajectory MAPE, not the errors at the diagnostic points.
        c_i = np.nanmean(masked_c,axis=(1,2))
        e_i = e[:,take].mean(1)
        valid_b = np.isfinite(c_i)&np.isfinite(e_i)
        pearson,spearman = _corr(c_i[valid_b],e_i[valid_b])
        summary.append({"diagnostic":kind,"gap_bin":label,"pair_count_per_battery":int(take.sum()),
            "battery_count":int(valid_b.sum()),"mean_C_pp":float(np.nanmean(c_i)),
            "median_battery_C_pp":float(np.nanmedian(c_i)),"p90_battery_C_pp":float(np.nanquantile(c_i,0.9)),
            "mean_future_mape_percent":float(e_i.mean()),"pearson_battery_C_vs_full_error":pearson,
            "spearman_battery_C_vs_full_error":spearman})
        for i in range(corpus.val_n):
            if valid_b[i]:
                battery_summary.append({"diagnostic":kind,"gap_bin":label,"battery_id":str(ids["battery_id"][i]),
                    "dataset":str(ids["dataset"][i]),"C_pp":float(c_i[i]),"full_future_error_percent":float(e_i[i])})
    # The original six pairs are diagnostic points only, never sampling rules.
    for ka,kb in parent.PAIRS:
        ia,ib = int(np.flatnonzero(stages==ka)[0]),int(np.flatnonzero(stages==kb)[0])
        ci = np.where(masks,np.abs(points[:,ia]-points[:,ib])*100,np.nan)
        summary.append({"diagnostic":kind,"gap_bin":f"audit_{ka}_{kb}","pair_count_per_battery":1,
            "battery_count":len(ci),"mean_C_pp":float(np.nanmean(ci))})
    return summary,battery_summary


def structural_audit(model: nn.Module, corpus: Corpus, seed: int) -> dict:
    # Runtime protocol checks; no extra fits or checkpoint artifacts.
    model.eval()
    ids = torch.arange(min(2,corpus.train_n),device=corpus.device)
    k = torch.as_tensor([25,50][:len(ids)],device=corpus.device)
    curves,physical,mask,anchor = corpus.views("train",ids,k)
    with torch.no_grad():
        first = model.forward_delta(curves,physical,mask,k)
        # Changing unavailable suffix in the stored source must not affect input.
        raw_curve = corpus.blocks["train"]["curves"][ids].clone()
        raw_phy = corpus.blocks["train"]["physical"][ids].clone()
        raw_curve[~mask] = 123.0
        raw_phy[~mask] = -456.0
        second = model.forward_delta(raw_curve*mask[:,:,None,None],raw_phy*mask[:,:,None],mask,k)
    max_delta = float((first-second).abs().max().cpu())
    grid = query_grid(k).cpu().numpy()
    runtime = {"prediction_parameters":sum(p.numel() for p in model.parameters()),
        "masked_suffix_prediction_max_difference":max_delta,
        "first_query_index_equals_cutoff":bool(np.array_equal(grid[:,0],k.cpu().numpy())),
        "first_future_is_cycle_Kplus1":True,"last_query_index":int(grid[:,-1].min()),
        "prefix_target_restored":corpus.prefix_match,"outer_test_rows_gathered":0}
    if max_delta != 0 or runtime["prediction_parameters"]!=807652 or not runtime["first_query_index_equals_cutoff"]:
        raise RuntimeError(f"structural audit failed {runtime}")
    parent.set_seed(seed)  # Audit must not change training RNG.
    return runtime


def train_cell(corpus: Corpus, fold: str, seed: int, cell: str) -> None:
    root = OUT/cell/fold/f"seed{seed}"
    done = root/"COMPLETION.json"
    if done.is_file():
        stored = json.loads(done.read_text(encoding="utf-8"))
        if stored.get("status")=="COMPLETE" and stored.get("lock_sha256")==parent.sha256_file(LOCK):
            print(json.dumps({"action":"REUSE_COMPLETE","fold":fold,"seed":seed,"cell":cell}),flush=True)
            return
    root.mkdir(parents=True,exist_ok=True)
    parent.set_seed(seed)
    model = parent.DirectMAST(corpus.device).to(corpus.device)
    initial_hash = parent.tensor_state_hash(model)
    runtime = structural_audit(model,corpus,seed)
    # Structural audit reset returns RNG to pre-construction. Consume the exact
    # construction again so ordinary training dropout starts after initialization.
    model = parent.DirectMAST(corpus.device).to(corpus.device)
    if parent.tensor_state_hash(model)!=initial_hash:
        raise RuntimeError("post-audit initialization mismatch")
    opt = torch.optim.AdamW(model.parameters(),lr=0.0003,weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda",enabled=corpus.device.type=="cuda")
    manifest = {"protocol":CFG["protocol"],"status":"RUNNING","cell":cell,"fold":fold,"seed":seed,
        "lock_sha256":parent.sha256_file(LOCK),"initial_model_hash":initial_hash,"parameter_count":807652,
        "consistency_weight":0.1 if cell.startswith("D3") else 0.0,
        "query_grid":"rounded linspace(K,4999,128), zero based","outer_test_accessed":False,
        "target_domain_labels_used":False,"checkpoint_retained":False,"runtime_audit":runtime,
        "data":corpus.provenance,"started_at":time.time()}
    parent.write_json(root/"run_manifest.json",manifest)
    best,best_epoch,stale = math.inf,0,0
    state = None
    history,sampling_rows = [],[]
    for epoch in range(1,41):
        started = time.time()
        order,ks,bins = schedule(seed,epoch,corpus.train_n)
        parent.write_json(root/"sampling_current.json",{"epoch":epoch,"schedule_sha256":hashlib.sha256(order.tobytes()+ks.tobytes()+bins.tobytes()).hexdigest()})
        sampling_rows.append({"epoch":epoch,"schedule_sha256":hashlib.sha256(order.tobytes()+ks.tobytes()+bins.tobytes()).hexdigest(),
            "uniform_K_min":int(ks[:,0].min()),"uniform_K_max":int(ks[:,0].max()),
            "uniform_K_counts":json.dumps(np.bincount(ks[:,0]-25,minlength=76).tolist()),
            "gap_bin_counts":json.dumps(np.bincount(bins,minlength=4).tolist()),
            "pair_Ka_min":int(ks[:,1].min()),"pair_Kb_max":int(ks[:,2].max()),"battery_count":corpus.train_n})
        model.train()
        losses = torch.zeros(3,device=corpus.device)
        batches = 0
        for start in range(0,corpus.train_n,8):
            groups = order[start:start+8]
            ids = torch.as_tensor(np.repeat(groups,3),device=corpus.device)
            k = torch.as_tensor(ks[groups].reshape(-1),device=corpus.device)
            curves,physical,mask,anchor = corpus.views("train",ids,k)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=corpus.device.type,dtype=torch.float16,enabled=corpus.device.type=="cuda"):
                delta = model.forward_delta(curves,physical,mask,k)
            pred = prediction_loss(delta[0::3],corpus,ids[0::3],k[0::3],anchor[0::3])
            cons = pair_loss(delta,corpus,ids,k,anchor)
            loss = pred + manifest["consistency_weight"]*cons
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt)
            scaler.update()
            losses += torch.stack([loss.detach(),pred.detach(),cons.detach()])
            batches += 1
        encoded = infer_queries(model,corpus,EVAL_K)
        stages,_,_,_ = score_queries(encoded,corpus,EVAL_K)
        metric = float(np.mean([r["dataset_macro_mape_percent"] for r in stages]))
        train_values = (losses/batches).cpu().tolist()
        history.append({"epoch":epoch,"train_loss":train_values[0],"train_prediction_loss":train_values[1],
            "train_pair_consistency":train_values[2],"validation_anytime_mape_percent":metric,
            "epoch_seconds":time.time()-started})
        parent.write_csv(root/"training_history.csv",history)
        parent.write_csv(root/"sampling_by_epoch.csv",sampling_rows)
        if not math.isfinite(metric):
            raise RuntimeError("non-finite validation metric")
        if metric < best:
            best,best_epoch,stale = metric,epoch,0
            state = {n:v.detach().cpu().clone() for n,v in model.state_dict().items()}
        else:
            stale += 1
        print(json.dumps({"protocol":"MS01","fold":fold,"seed":seed,"cell":cell,"epoch":epoch,
            "anytime_mape":metric,"best":best,"seconds":history[-1]["epoch_seconds"]}),flush=True)
        if stale>=10:
            break
    if state is None:
        raise RuntimeError("no selected state")
    model.load_state_dict(state,strict=True)
    selected_hash = parent.tensor_state_hash(model)
    encoded = infer_queries(model,corpus,ALL_K)
    stages,batteries,errors,points = score_queries(encoded,corpus,ALL_K)
    parent.write_csv(root/"validation_all_integer_K.csv",stages)
    parent.write_csv(root/"validation_per_battery_stage.csv",batteries)
    selected_stages = [r for r in stages if r["K"] in EVAL_K]
    anytime = float(np.mean([r["dataset_macro_mape_percent"] for r in selected_stages]))
    parent.write_csv(root/"validation_dense16.csv",selected_stages)
    summaries,bat_c = summarize_consistency(points,errors,corpus,ALL_K,"integer76")
    dense_sel = np.searchsorted(ALL_K,EVAL_K)
    dense_c,dense_b = summarize_consistency(points[:,dense_sel],errors[:,dense_sel],corpus,EVAL_K,"dense16")
    parent.write_csv(root/"consistency_summary.csv",summaries+dense_c)
    parent.write_csv(root/"consistency_per_battery.csv",bat_c+dense_b)
    # Small reproducible raw diagnostics; no full 5000-point trajectories or pt.
    np.savez_compressed(root/"selected_diagnostics.npz",cutoffs=ALL_K,query_encoded=encoded,
        point_prediction_real=points,full_future_mape=errors,target_cycles=TARGET_CYCLES,
        target_real=corpus.blocks["val"]["target"].cpu().numpy()[:,TARGET_CYCLES-1]*0.2+0.8,
        target_mask=corpus.blocks["val"]["mask"].cpu().numpy()[:,TARGET_CYCLES-1],
        battery_id=corpus.identities["val"]["battery_id"],dataset=corpus.identities["val"]["dataset"])
    manifest.update({"status":"COMPLETE","best_epoch":best_epoch,"epochs_ran":len(history),
        "selected_model_hash":selected_hash,"anytime_mape_percent":anytime,"finished_at":time.time(),
        "C_integer76_pp":next(r["mean_C_pp"] for r in summaries if r["gap_bin"]=="ALL"),
        "C_dense16_pp":next(r["mean_C_pp"] for r in dense_c if r["gap_bin"]=="ALL"),
        "diagnostics_sha256":parent.sha256_file(root/"selected_diagnostics.npz")})
    if abs(best-anytime)>1e-5:
        raise RuntimeError(f"selected metric mismatch {best} != {anytime}")
    parent.write_json(root/"run_manifest.json",manifest)
    parent.write_json(done,manifest)
    print(json.dumps({"completed":str(root.relative_to(ROOT)),"anytime_mape":anytime,"C_pp":manifest["C_integer76_pp"]}),flush=True)
    del model,state,opt
    gc.collect()
    if corpus.device.type=="cuda":
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold",action="append",choices=CFG["folds"])
    parser.add_argument("--seed",action="append",type=int,choices=CFG["seeds"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fold in args.fold or CFG["folds"]:
        corpus = Corpus(fold,device)
        for seed in args.seed or CFG["seeds"]:
            for cell in CFG["cells"]:
                train_cell(corpus,fold,seed,cell)
        del corpus
        gc.collect()
        if device.type=="cuda":
            torch.cuda.empty_cache()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
