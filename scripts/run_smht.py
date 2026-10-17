"""Frozen, serial FP32 SMHT S0. Select all40 before any new inner evaluation."""
from __future__ import annotations
import argparse
import gc
import hashlib
import math
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from smht_common import *
from src.models.smht import FlatSOHMLP, SMHT, dense_future, support_prior, objective


def build(variant, sd, device="cuda"):
    seed(sd)
    parent = FlatSOHMLP(256 if variant == "F_WIDE_DENSE" else 128)
    model = SMHT(parent) if variant.startswith("H") else parent
    return model.to(device)


def atomic_torch(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); torch.save(payload, tmp); tmp.replace(path)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def to_device(data, device="cuda"):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}


def batch(data, ix):
    return {k: v[ix.to(v.device)] for k, v in data.items() if torch.is_tensor(v)}


@torch.no_grad()
def evaluate(model, data, diagnostics=False, prior=None):
    model.eval(); rows=[]; behavior=[]
    for start in range(0, len(data["ids"]), 32):
        ix = torch.arange(start, min(start+32, len(data["ids"])))
        b = batch(data, ix)
        output = model(b["standardized_soh"], b["encoded_prefix"], b["observed"])
        pred = dense_future(output.queries)
        if not torch.isfinite(pred).all():
            raise RuntimeError("NONFINITE_SELECTED_PREDICTION")
        ids, domains = data["ids"][start:start+len(ix)], data["domains"][start:start+len(ix)]
        rows.extend(metric_rows(pred,b["target"],b["mask"],ids,domains))
        if diagnostics:
            if output.coefficients is not None:
                theta=output.coefficients
            else:
                from src.models.smht import fixed_basis
                inv=torch.linalg.inv(fixed_basis()[0]).float().to(pred.device)
                theta=(output.queries-b["encoded_prefix"][:,99,None])@inv.T
            y=torch.where(b["mask"],b["target"],0.)
            for i,bid in enumerate(ids):
                weights=prior["weights"].to(pred.device); energy=prior["energy"].to(pred.device)
                q1,q3=torch.quantile(weights,.25),torch.quantile(weights,.75)
                low,high=weights<=q1,weights>=q3
                coeff_energy=theta[i,8:].square()*energy
                row={"battery_id":bid,"dataset":domains[i],"detail_energy":float(coeff_energy.sum()),
                     "well_supported_detail_energy":float(coeff_energy[low].sum()),
                     "low_supported_detail_energy":float(coeff_energy[high].sum()),
                     "well_supported_detail_count":int(low.sum()),"low_supported_detail_count":int(high.sum())}
                for width in (16,64,256,512):
                    n=4900//(2*width); npoints=n*2*width
                    pp=pred[i,:npoints].reshape(n,2,width); yy=y[i,:npoints].reshape(n,2,width)
                    vv=b["mask"][i,:npoints].reshape(n,2*width).all(-1)
                    dp=pp[:,1].mean(-1)-pp[:,0].mean(-1); dy=yy[:,1].mean(-1)-yy[:,0].mean(-1)
                    row[f"delta{width}_pairs"]=int(vv.sum())
                    row[f"delta{width}_mse"]=float((dp[vv]-dy[vv]).square().mean()) if vv.any() else None
                    if width==16:
                        recovery=vv&(dy>0.)
                        row["recovery16_pairs"]=int(recovery.sum())
                        row["recovery16_change_mse"]=float((dp[recovery]-dy[recovery]).square().mean()) if recovery.any() else None
                n=4900//192; pp=pred[i,:n*192].reshape(n,3,64).mean(-1)
                yy=y[i,:n*192].reshape(n,3,64).mean(-1); vv=b["mask"][i,:n*192].reshape(n,192).all(-1)
                err=(pp[:,2]-2*pp[:,1]+pp[:,0])-(yy[:,2]-2*yy[:,1]+yy[:,0])
                row["curvature64_triples"]=int(vv.sum()); row["curvature64_mse"]=float(err[vv].square().mean()) if vv.any() else None
                behavior.append(row)
    return rows,summarize(rows),behavior


def train_epoch(model, data, loader, optimizer, variant, prior):
    model.train(); losses=[]; point=[]; delta=[]; support=[]; norms=[]; order=[]; steps=0; skipped=0; received=set()
    for ix in loader:
        b=batch(data,ix); order.extend(b["source_index"].detach().cpu().tolist())
        if not b["mask"].any():
            skipped+=1; continue
        optimizer.zero_grad(set_to_none=True)
        output=model(b["standardized_soh"],b["encoded_prefix"],b["observed"])
        loss,terms=objective(output,b["target"],b["mask"],variant,prior)
        if not torch.isfinite(loss):
            raise RuntimeError("NONFINITE_TRAIN_LOSS")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm):
            raise RuntimeError("NONFINITE_TRAIN_GRADIENT")
        received.update(name for name,p in model.named_parameters() if p.grad is not None)
        # Exactly one parameter update per valid batch; no scaler or scheduler.
        optimizer.step(); steps+=1
        losses.append(float(loss.detach())); point.append(float(terms.get("point",loss).detach()))
        delta.append(float(terms["delta"].detach()) if "delta" in terms else 0.)
        support.append(float(terms["support"].detach()) if "support" in terms else 0.)
        norms.append(float(norm))
    if not steps:
        raise RuntimeError("NO_VALID_TRAIN_BATCHES")
    return {"train_loss":float(np.mean(losses)),"point_loss":float(np.mean(point)),
            "delta_loss":float(np.mean(delta)),"support_loss":float(np.mean(support)),
            "preclip_gradient_norm_mean":float(np.mean(norms)),"preclip_gradient_norm_max":max(norms),
            "optimizer_steps":steps,"skipped_no_labels_batches":skipped,
            "training_order_sha256":hashlib.sha256(np.asarray(order,np.int64).tobytes()).hexdigest(),
            "received_gradient_names":sorted(received)}


def selected_valid(run):
    if not (run/"SELECTED.json").is_file():
        return False
    marker=read_json(run/"SELECTED.json")
    if marker["execution_lock_sha256"]!=sha(EXECUTION_LOCK):
        raise ValueError("Completed selection has a different execution lock")
    for path,digest in marker["artifact_sha256"].items():
        if sha(run/path)!=digest:
            raise ValueError(f"Selected source artifact changed: {path}")
    for path,digest in marker["checkpoint_file_sha256"].items():
        if sha(ROOT/path)!=digest:
            raise ValueError(f"Selected local checkpoint changed: {path}")
    return True


def fit(task, variant, sd, data, prior):
    run=run_path(variant,task,sd)
    if selected_valid(run):
        return
    run.mkdir(parents=True,exist_ok=True)
    model=build(variant,sd); initial=state_sha(model)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    gen=torch.Generator().manual_seed(sd)
    loader=DataLoader(torch.arange(len(data["train"]["ids"])),batch_size=32,shuffle=True,drop_last=False,num_workers=0,generator=gen)
    directory=STATE/variant/taskname(task)/f"seed{sd}"
    resume=directory/"resume.pt"; chosen=directory/"selected.pt"; budget=directory/"budget40_selected.pt"
    history=[]; best=math.inf; best40=math.inf; selected_epoch=0; stale=0; start_epoch=1; previous_seconds=0.; updates=0; received=set()
    manifest={"status":"RUNNING_SOURCE_ONLY","stage":"S0","variant":variant,"task":task,"seed":sd,
              "execution_lock_sha256":sha(EXECUTION_LOCK),"design_sha256":sha(DESIGN_LOCK),
              "implementation_revision":"I01_REFERENCE_PARITY","initial_state_sha256":initial,
              "parameter_count":sum(p.numel() for p in model.parameters()),"source_contract":read_json(EXECUTION_LOCK)["source_contracts"][taskname(task)],
              "inner_used_for_training":False,"inner_used_for_selection":False,"outer_evaluation_run":False,
              "selected_checkpoint_path":chosen.relative_to(ROOT).as_posix(),"budget40_checkpoint_path":budget.relative_to(ROOT).as_posix(),
              "resume_checkpoint_path":resume.relative_to(ROOT).as_posix(),
              "precision":"FP32","AMP":False,"TF32":False,"source_selection_started_unix":time.time()}
    if resume.exists():
        saved=torch.load(resume,map_location="cpu",weights_only=False)
        if saved["execution_lock_sha256"]!=sha(EXECUTION_LOCK) or saved["initial_state_sha256"]!=initial:
            raise ValueError("Resume checkpoint has another source/initialization identity")
        model.load_state_dict(saved["model"]); opt.load_state_dict(saved["optimizer"])
        gen.set_state(saved["loader_rng"]); torch.set_rng_state(saved["cpu_rng"]);torch.cuda.set_rng_state_all(saved["cuda_rng"])
        np.random.set_state(saved["numpy_rng"]);random.setstate(saved["python_rng"])
        history=saved["history"];best=saved["best"];best40=saved["best40"];selected_epoch=saved["selected_epoch"];stale=saved["stale"]
        start_epoch=saved["epoch"]+1;previous_seconds=saved["training_seconds"];updates=saved["updates"];received=set(saved["received"])
        manifest["resumed_from_epoch"]=saved["epoch"]
    write_json(run/"run_manifest.json",manifest)
    torch.cuda.reset_peak_memory_stats(); started=time.perf_counter()
    try:
        for epoch in range(start_epoch,301):
            if epoch>40 and stale>=30:
                break
            at=time.perf_counter()
            epoch_values=train_epoch(model,data["train"],loader,opt,variant,prior)
            updates+=epoch_values["optimizer_steps"];received.update(epoch_values.pop("received_gradient_names"))
            rows,score,_=evaluate(model,data["val"]); value=score["dataset_macro_mape_percent"]
            if value is None or not math.isfinite(value):
                raise RuntimeError("NONFINITE_SOURCE_SELECTION_SCORE")
            if value<best:
                best=value;selected_epoch=epoch;stale=0
                atomic_torch(chosen,{"model":cpu_state(model),"epoch":epoch,"execution_lock_sha256":sha(EXECUTION_LOCK),
                                     "initial_state_sha256":initial,"source_val_mape_percent":best,"state_sha256":state_sha(model)})
            else:
                stale+=1
            if epoch<=40 and value<best40:
                best40=value
                atomic_torch(budget,{"model":cpu_state(model),"epoch":epoch,"execution_lock_sha256":sha(EXECUTION_LOCK),
                                     "initial_state_sha256":initial,"source_val_mape_percent":best40,"state_sha256":state_sha(model)})
            history.append({"epoch":epoch,**epoch_values,"source_val_mape_percent":value,"selected_epoch_so_far":selected_epoch,
                            "epoch_seconds":time.perf_counter()-at,"cumulative_optimizer_updates":updates})
            wall=previous_seconds+time.perf_counter()-started
            atomic_torch(resume,{"model":cpu_state(model),"optimizer":opt.state_dict(),"epoch":epoch,
                "execution_lock_sha256":sha(EXECUTION_LOCK),"initial_state_sha256":initial,"history":history,
                "loader_rng":gen.get_state(),"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),
                "numpy_rng":np.random.get_state(),"python_rng":random.getstate(),"best":best,"best40":best40,
                "selected_epoch":selected_epoch,"stale":stale,"training_seconds":wall,"updates":updates,"received":sorted(received)})
            manifest.update(last_epoch=epoch,optimizer_updates=updates,source_training_seconds=wall)
            write_json(run/"run_manifest.json",manifest)
            if epoch==1 or epoch%25==0:
                print(f"{variant}/{taskname(task)}/{sd} epoch={epoch} source_val={value:.6f} best={best:.6f}",flush=True)
        selected=torch.load(chosen,map_location="cpu",weights_only=False);model.load_state_dict(selected["model"])
        rows,score,_=evaluate(model,data["val"])
        write_csv(run/"source_validation_per_battery.csv",rows);write_json(run/"source_validation_metrics.json",score)
        write_csv(run/"training_history.csv",history)
        write_json(run/"PARAMETER_AUDIT.json",{"total_parameters":sum(p.numel() for p in model.parameters()),
                   "received_gradient_parameters":sum(p.numel() for n,p in model.named_parameters() if n in received),"gradient_names":sorted(received)})
        manifest.update(status="SOURCE_SELECTION_COMPLETE",selected_epoch=selected_epoch,epochs_executed=len(history),
                        source_val_mape_percent=best,budget40_source_val_mape_percent=best40,optimizer_updates=updates,
                        selected_state_sha256=selected["state_sha256"],source_training_seconds=previous_seconds+time.perf_counter()-started,
                        training_peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),source_selection_completed_unix=time.time())
        write_json(run/"run_manifest.json",manifest)
        names=("run_manifest.json","source_validation_per_battery.csv","source_validation_metrics.json","training_history.csv","PARAMETER_AUDIT.json")
        write_json(run/"SELECTED.json",{"status":"SOURCE_SELECTION_COMPLETE","execution_lock_sha256":sha(EXECUTION_LOCK),
                   "artifact_sha256":{p:sha(run/p) for p in names},"checkpoint_file_sha256":{p.relative_to(ROOT).as_posix():sha(p) for p in (chosen,budget,resume)}})
        print(f"SELECTED {variant}/{taskname(task)}/{sd} epoch={selected_epoch} executed={len(history)}",flush=True)
    except BaseException as exc:
        manifest.update(status="INTERRUPTED_OR_FAILED_SOURCE_ONLY",exception=repr(exc));write_json(run/"run_manifest.json",manifest)
        raise
    finally:
        del model,opt;gc.collect();torch.cuda.empty_cache()


@torch.no_grad()
def inference_cost(model, data):
    model.eval(); rows=[]
    for size in (1,32):
        b=batch(data,torch.arange(min(size,len(data["ids"]))))
        for _ in range(5):
            dense_future(model(b["standardized_soh"],b["encoded_prefix"],b["observed"]).queries)
        torch.cuda.synchronize();resident=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        samples=[]
        for _ in range(20):
            torch.cuda.synchronize();at=time.perf_counter()
            dense_future(model(b["standardized_soh"],b["encoded_prefix"],b["observed"]).queries)
            torch.cuda.synchronize();samples.append(time.perf_counter()-at)
        rows.append({"batch_size":len(b["encoded_prefix"]),"forward_calls_per_prediction":1,"warmup":5,"repeats":20,
                     "mean_latency_ms":float(np.mean(samples))*1000.,"sd_latency_ms":float(np.std(samples))*1000.,
                     "resident_GPU_bytes":resident,"additional_peak_GPU_bytes":torch.cuda.max_memory_allocated()-resident,
                     "includes_fixed_interpolation":True,"precision":"FP32"})
    return rows


def assessment_barrier():
    markers={}
    for task in TASKS:
        for sd in SEEDS:
            for variant in VARIANTS:
                run=run_path(variant,task,sd)
                if not selected_valid(run):
                    raise ValueError("ALL40_SOURCE_SELECTIONS_REQUIRED_BEFORE_INNER")
                markers[(run/"SELECTED.json").relative_to(ROOT).as_posix()]=sha(run/"SELECTED.json")
    path=REPORT/"ALL_SOURCE_SELECTIONS_COMPLETE.json"
    if not path.exists():
        write_json(path,{"status":"ALL40_SOURCE_SELECTIONS_COMPLETE","source_selections":40,
                        "execution_lock_sha256":sha(EXECUTION_LOCK),"sealed_before_inner_unix":time.time(),"marker_sha256":markers})
    else:
        old=read_json(path)
        if old["marker_sha256"]!=markers or old["execution_lock_sha256"]!=sha(EXECUTION_LOCK):
            raise ValueError("Source selection barrier changed")
    return path


def assess_all():
    barrier=assessment_barrier()
    for task in TASKS:
        dataset=SourceTask(task);inner=to_device(dataset.role("inner",all_source_selections_complete=True));train=dataset.role("train")
        prior=support_prior(train["mask"],train["domains"],"source_train",train["ids"],dataset.contract["roles"]["train"]["ids"])
        for sd in SEEDS:
            for variant in VARIANTS:
                run=run_path(variant,task,sd)
                if (run/"DONE.json").exists():
                    continue
                model=build(variant,sd);manifest=read_json(run/"run_manifest.json")
                chosen=ROOT/manifest["selected_checkpoint_path"]
                state=torch.load(chosen,map_location="cpu",weights_only=False);model.load_state_dict(state["model"])
                rows,metrics,behavior=evaluate(model,inner,True,prior)
                write_csv(run/"inner_per_battery.csv",rows);write_json(run/"inner_metrics.json",metrics)
                write_csv(run/"inner_behavior_diagnostics.csv",behavior);write_csv(run/"inference_cost.csv",inference_cost(model,inner))
                write_json(run/"ASSESSMENT_IDENTITY.json",{"variant":variant,"task":task,"seed":sd,
                    "execution_lock_sha256":sha(EXECUTION_LOCK),"selected_state_sha256":state_sha(model),
                    "selected_checkpoint_file_sha256":sha(chosen),"inner_ids_sha256":ids_sha(inner["ids"]),
                    "barrier_sha256":sha(barrier),"assessment_started_after_barrier":True,
                    "assessment_completed_unix":time.time(),"formal_inner_prediction_passes":1,"outer_evaluation_run":False})
                files=("inner_per_battery.csv","inner_metrics.json","inner_behavior_diagnostics.csv","inference_cost.csv","ASSESSMENT_IDENTITY.json","SELECTED.json")
                write_json(run/"DONE.json",{"status":"COMPLETE","execution_lock_sha256":sha(EXECUTION_LOCK),
                          "artifact_sha256":{p:sha(run/p) for p in files}})
                print(f"DONE {variant}/{taskname(task)}/{sd} inner={metrics['dataset_macro_mape_percent']:.6f}",flush=True)
                del model;torch.cuda.empty_cache()
        del inner,train,dataset;gc.collect();torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("screen","assess","status"));args=parser.parse_args()
    if args.action=="status":
        print({"selected":len(list(OUT.glob("**/SELECTED.json"))),"complete":len(list(OUT.glob("**/DONE.json"))),"expected":40});return
    verify_execution_registration()
    if args.action=="screen":
        for task in TASKS:
            dataset=SourceTask(task);train=dataset.role("train");val=dataset.role("val")
            prior=support_prior(train["mask"],train["domains"],"source_train",train["ids"],dataset.contract["roles"]["train"]["ids"])
            data={"train":to_device(train),"val":to_device(val)}
            for sd in SEEDS:
                for variant in VARIANTS:
                    fit(task,variant,sd,data,prior)
            del data,train,val,dataset;gc.collect();torch.cuda.empty_cache()
    assess_all()
    from finalize_smht import finalize
    finalize()


if __name__=="__main__":
    main()
