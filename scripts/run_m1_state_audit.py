"""M1 P0 -> P1 -> gated P2. Serial GPU, resumable cells, sealed targets."""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# Reuse the verified compiler, without reinstalling/upgrading the runtime.
CC=ROOT/"cache/m0_toolchain/cc"
if not CC.exists():
    original=ROOT.parent/"_m0_anchored_mamba2_worktree/cache/m0_toolchain/cc"
    if original.exists(): CC.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(original,CC); CC.chmod(0o755)
if CC.exists(): os.environ.setdefault("CC",str(CC))
import numpy as np
import torch
from torch.utils.data import DataLoader
from m1_common import *
from src.models.m1_state_audit import M1Model,trend_features
from src.models.m0_anchored_mamba2 import masked_future_mse,query_indices
from run_m0_anchored_mamba2 import environment


def evaluate(model,loader,override=None):
    model.eval(); rows=[]
    with torch.no_grad():
        for raw in loader:
            b=batch_device(raw,"cuda"); features=None
            if override:
                features=trend_features(b["soh_prefix"])
                if override=="ZERO_ALL": features.zero_()
                elif override.startswith("REMOVE_"):
                    features[:,{"REMOVE_RECENT":0,"REMOVE_MEDIUM":1,"REMOVE_CHANGE":2}[override]]=0
                elif override=="DOMAIN_PERMUTE":
                    # Fixed within-domain small-batch roll; counts and unavailable
                    # permutations are documented. No labels enter the operation.
                    for domain in set(b["dataset"]):
                        indices=[i for i,d in enumerate(b["dataset"]) if d==domain]
                        if len(indices)>1: features[indices]=features[indices].roll(1,0)
            output=model(b["curves"],b["physical"],b["cycle_mask"],b["soh_prefix"],feature_override=features)
            full=model.full_trajectory(output)
            if not torch.isfinite(full).all(): raise RuntimeError("NONFINITE_EVALUATION")
            rows.extend(metric_rows(full.cpu().numpy(),b["target"].cpu().numpy(),b["target_mask"].cpu().numpy(),b["battery_id"],b["dataset"]))
    return rows,summarize(rows)


def benchmark(model):
    g=torch.Generator().manual_seed(20261008); result=[]
    for batch in (1,16,32):
        physical=torch.randn(batch,100,3,generator=g); physical[:,:,1:]=0.  # fixed current/CEEE compatibility channels
        args=(torch.randn(batch,100,4,300,generator=g).cuda(),physical.cuda(),
            torch.ones(batch,100,dtype=torch.bool,device="cuda"),torch.randn(batch,100,generator=g).cuda())
        times=[]
        with torch.no_grad():
            for _ in range(5): model.full_trajectory(model(*args))
            torch.cuda.synchronize()
            for _ in range(30):
                t=time.perf_counter(); model.full_trajectory(model(*args)); torch.cuda.synchronize(); times.append((time.perf_counter()-t)*1000)
        result.append({"batch":batch,"median_ms":float(np.median(times)),"iqr_ms":float(np.percentile(times,75)-np.percentile(times,25)),
            "iterations":30,"warmup":5,"precision":"FP32","same_synthetic_input_seed":20261008,"mode":"trajectory5000"})
    return result


def freeze_capacity():
    config=read_json(LOCK)
    if config["status"]=="LOCKED_BEFORE_TRAINING": return config
    if list(OUT.glob("**/run_manifest.json")): raise RuntimeError("cannot change lock after fits")
    set_seed(2024); target=sum(p.numel() for p in M1Model("R2_SPLIT",{}).parameters() if p.requires_grad)
    grid=[]; selected={}
    for variant in ("TOKEN_MLP","LOCAL_CONV"):
        for hidden in range(config["capacity_grid_hidden"]["start"],config["capacity_grid_hidden"]["stop"]+1,config["capacity_grid_hidden"]["step"]):
            set_seed(2024); model=M1Model(variant,{variant:hidden})
            count=sum(p.numel() for p in model.parameters() if p.requires_grad)
            grid.append({"variant":variant,"hidden":hidden,"active_trainable_parameters":count,"relative_difference":abs(count-target)/target})
        candidate=min((r for r in grid if r["variant"]==variant),key=lambda r:(r["relative_difference"],r["hidden"]))
        assert candidate["relative_difference"]<=config["capacity_grid_hidden"]["maximum_relative_error"]
        selected[variant]=candidate["hidden"]
    config["capacity"]=selected; config["status"]="LOCKED_BEFORE_TRAINING"
    write_json(ROOT/"audit/M1_CAPACITY_GRID.json",{"status":"PASS","label_access":False,"R2_target":target,"candidates":grid,"selected":selected})
    write_json(LOCK,config); return config


def preflight():
    config=freeze_capacity(); env=dict(os.environ)
    env["PYTHONPATH"]=os.pathsep.join([str(ROOT),str(ROOT.parent/"_m0_anchored_mamba2_worktree/cache/m0_test_dependencies"),env.get("PYTHONPATH","")])
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
    r=subprocess.run([sys.executable,"-m","pytest","tests/test_m1_state_audit.py","-q","--junitxml=audit/M1_TEST_RESULTS.xml"],cwd=ROOT,env=env,capture_output=True,text=True)
    (ROOT/"audit/M1_TEST_RESULTS.log").write_text(r.stdout+r.stderr,encoding="utf-8"); print(r.stdout,flush=True)
    if r.returncode: raise RuntimeError("M1_PREFLIGHT_TEST_FAILED")
    suite=ET.parse(ROOT/"audit/M1_TEST_RESULTS.xml").getroot().find("testsuite")
    assert int(suite.get("skipped","0"))==0
    lineage={f:load_fold(f)[-1] for f in FOLDS}; architectures={}
    for v in config["P0_variants"]+config["P1_variants"]:
        set_seed(2024); model=M1Model(v,config["capacity"])
        architectures[v]={"active_trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "instantiated_parameters":sum(p.numel() for p in model.parameters()),
            "encoder_sha256":module_hash(model.base.core.cycle_encoder),"head_sha256":module_hash(model.base.core.direct_head),
            "position":"shared learned zero-init 100x128","SSM_carry":v not in ("TOKEN_MLP","LOCAL_CONV","R2_NO_SSM"),
            "cross_cycle_receptive_field":1 if v=="TOKEN_MLP" else (13 if v in ("LOCAL_CONV","R2_NO_SSM") else "full causal prefix")}
    assert len({r["encoder_sha256"] for r in architectures.values()})==1 and len({r["head_sha256"] for r in architectures.values()})==1
    write_json(ROOT/"audit/M1_ARCHITECTURE_AUDIT.json",{"status":"PASS","architectures":architectures,
        "no_ssm_inactive_A_log":16,"P1_adapter_parameters":4416,"P1_transition_modified":False})
    write_json(ROOT/"audit/M1_PREFLIGHT.json",{"status":"PASS","tests":{k:int(suite.get(k,"0")) for k in ("tests","errors","failures","skipped")},
        "source_sha256":code_hashes(),"lock_sha256":sha(LOCK),"environment":environment(),"lineage":lineage,"outer_test":"SEALED_NOT_RUN"})
    print("M1 PREFLIGHT PASS",flush=True)


def train_cell(stage,variant,fold,seed,resume=False,smoke=False):
    config=read_json(LOCK); root=run_path(stage,variant,fold,seed)
    if smoke: root=ROOT/"results/m1_state_audit_smoke"/variant/fold/f"seed{seed}"
    if (root/"COMPLETE.json").exists():
        if not resume: raise RuntimeError("complete cell exists; use resume")
        verify(root); return
    root.mkdir(parents=True,exist_ok=True); set_seed(seed)
    data,train,val,stats,lineage=load_fold(fold)
    if smoke: train,val=train[:32],val[:16]
    generator=torch.Generator().manual_seed(seed)
    train_loader=DataLoader(SourceDataset(data,train,stats),batch_size=32,shuffle=True,num_workers=0,generator=generator)
    val_loader=DataLoader(SourceDataset(data,val,stats),batch_size=32,shuffle=False,num_workers=0)
    model=M1Model(variant,config["capacity"]).cuda()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=config["lr"],weight_decay=config["weight_decay"])
    scaler=torch.amp.GradScaler("cuda"); query=torch.tensor(query_indices(),device="cuda")
    manifest={"status":"PARTIAL","stage":stage,"variant":variant,"fold":fold,"seed":seed,"scope":"development_source_validation",
        "source_commit":read_json(ROOT/"audit/M1_EXECUTION_SOURCE_COMMIT.json")["head"],"source_sha256":code_hashes(),"lock_sha256":sha(LOCK),
        "lineage":lineage,"environment":environment(),"optimizer_protocol":{k:config[k] for k in ("lr","weight_decay","batch_size","max_epochs","patience","gradient_clip","precision")},
        "shared_initial_sha256":{"encoder":module_hash(model.base.core.cycle_encoder),"head":module_hash(model.base.core.direct_head)},
        "initial_full_state_sha256":module_hash(model),"active_trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "outer_test_accessed":False,"started_at":time.time()}
    checkpoint=root/"resume.pt"; history=[]; orders=[]; best=float("inf"); state_best=None; best_epoch=0; stale=0; start_epoch=1; previous_wall=0
    if checkpoint.exists():
        if not resume: raise RuntimeError("partial fit exists; use resume")
        prior=read_json(root/"run_manifest.json")
        assert all(prior[k]==manifest[k] for k in ("source_sha256","lock_sha256","lineage","shared_initial_sha256"))
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"]); scaler.load_state_dict(saved["scaler"])
        generator.set_state(saved["generator"]); torch.set_rng_state(saved["cpu_rng"]); torch.cuda.set_rng_state_all(saved["cuda_rng"]); np.random.set_state(saved["numpy_rng"])
        history=saved["history"]; orders=saved["orders"]; best=saved["best"]; state_best=saved["state_best"]; best_epoch=saved["best_epoch"]; stale=saved["stale"]
        start_epoch=saved["epoch"]+1; previous_wall=saved["wall"]; manifest=prior
    write_json(root/"run_manifest.json",manifest); started=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(start_epoch,(1 if smoke else config["max_epochs"])+1):
            if stale>=config["patience"]: break
            model.train(); losses=[]; order=[]; loader_s=0; fb_s=0; es=time.perf_counter(); wait_start=es
            for raw in train_loader:
                loader_s+=time.perf_counter()-wait_start; b=batch_device(raw,"cuda"); order.extend(b["source_index"].tolist())
                optimizer.zero_grad(set_to_none=True); torch.cuda.synchronize(); fb_start=time.perf_counter()
                with torch.autocast("cuda",dtype=torch.float16):
                    output=model(b["curves"],b["physical"],b["cycle_mask"],b["soh_prefix"])
                    loss=masked_future_mse(output.trajectory_queries,b["target"][:,query],b["target_mask"][:,query])
                if not torch.isfinite(loss): raise RuntimeError(f"NONFINITE_LOSS epoch={epoch}")
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config["gradient_clip"])
                if not torch.isfinite(norm): raise RuntimeError(f"NONFINITE_GRADIENT epoch={epoch}")
                scaler.step(optimizer); scaler.update(); torch.cuda.synchronize(); fb_s+=time.perf_counter()-fb_start
                losses.append(float(loss.detach().cpu())); wait_start=time.perf_counter()
            epoch_s=time.perf_counter()-es; _,metrics=evaluate(model,val_loader); score=metrics["dataset_macro_mape_percent"]
            if score<best:
                best=score; best_epoch=epoch; stale=0; state_best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else: stale+=1
            history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"source_val_mape_percent":score,"train_epoch_seconds":epoch_s,
                "dataloader_seconds":loader_s,"forward_backward_seconds":fb_s,"selected_epoch_so_far":best_epoch,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved()})
            orders.append({"epoch":epoch,"sha256":hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest()})
            write_csv(root/"training_history.csv",history); write_json(root/"training_order_hashes.json",orders)
            saved={"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),"generator":generator.get_state(),
                "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),"numpy_rng":np.random.get_state(),"history":history,"orders":orders,
                "best":best,"state_best":state_best,"best_epoch":best_epoch,"stale":stale,"wall":previous_wall+time.perf_counter()-started}
            temporary=checkpoint.with_suffix(".tmp"); torch.save(saved,temporary); temporary.replace(checkpoint)
            manifest.update({"status":"PARTIAL","last_epoch":epoch,"train_wall_s":saved["wall"]}); write_json(root/"run_manifest.json",manifest)
            print(f"{stage}/{variant}/{fold}/{seed} epoch={epoch} loss={losses[-1]:.6f} val={score:.6f}",flush=True)
        assert state_best is not None; model.load_state_dict(state_best); wall=previous_wall+time.perf_counter()-started
        torch.save(state_best,root/"selected_model.pt"); rows,metrics=evaluate(model,val_loader)
        write_csv(root/"validation_per_battery.csv",rows); write_json(root/"validation_metrics.json",metrics)
        manifest.update({"status":"SMOKE_ONLY" if smoke else "COMPLETE","selected_epoch":best_epoch,"epochs_ran":len(history),"train_wall_s":wall,
            "peak_allocated_bytes":max(h["peak_allocated_bytes"] for h in history),"peak_reserved_bytes":max(h["peak_reserved_bytes"] for h in history)})
        if not smoke:
            ds=[]
            if stage=="P1":
                for perturbation in config["P1_diagnostics"]:
                    _,d=evaluate(model,val_loader,perturbation)
                    ds.append({"perturbation":perturbation,"interpretation":"inference sensitivity, not retrained feature necessity",**d})
            write_json(root/"feature_diagnostics.json",ds); write_json(root/"runtime_profile.json",benchmark(model))
        write_json(root/"run_manifest.json",manifest)
        if not smoke:
            names=("run_manifest.json","training_history.csv","training_order_hashes.json","validation_per_battery.csv","validation_metrics.json","feature_diagnostics.json","runtime_profile.json")
            write_json(root/"COMPLETE.json",{"status":"COMPLETE","artifacts":{p:sha(root/p) for p in names},"selected_checkpoint_sha256":sha(root/"selected_model.pt")})
        print(f"CELL_DONE {stage}/{variant}/{fold}/{seed} {manifest['status']} {best:.6f}",flush=True)
    except BaseException as exc:
        manifest.update({"status":"PARTIAL","exception":repr(exc)}); write_json(root/"run_manifest.json",manifest); raise


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--preflight",action="store_true"); parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--stage",choices=("p0","p1","pipeline")); parser.add_argument("--resume",action="store_true"); args=parser.parse_args()
    torch.set_num_threads(4)
    if args.preflight: preflight(); return
    config=read_json(LOCK); p0=read_json(ROOT/"audit/M1_PREFLIGHT.json")
    assert p0["status"]=="PASS" and p0["source_sha256"]==code_hashes() and p0["lock_sha256"]==sha(LOCK)
    if args.smoke: train_cell("SMOKE","R2_NO_SSM","HUST",2024,args.resume,True); return
    from audit_m1_state_audit import aggregate
    stages=["P0","P1"] if args.stage=="pipeline" else [args.stage.upper()]
    for stage in stages:
        if stage=="P1":
            current=aggregate(); assert current["P0_all_complete"],"P0 incomplete"
        for seed in config["seeds"]:
            for fold in FOLDS:
                for variant in config[stage+"_variants"]: train_cell(stage,variant,fold,seed,args.resume)
        aggregate()
    result=aggregate()
    if result.get("P2_authorized"):
        print("P2_AUTHORIZED: implement only the predeclared matched causal-delta experiment now",flush=True)


if __name__=="__main__": main()
