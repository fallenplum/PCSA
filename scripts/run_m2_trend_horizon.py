"""M2 screen then gated three-seed confirmation. No new baseline fits."""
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
from m2_common import *
from src.models.m2_trend_horizon import M2Model
from src.models.m1_state_audit import M1Model
import m1_common
from src.models.m0_anchored_mamba2 import masked_future_mse,query_indices
from run_m0_anchored_mamba2 import environment


def evaluate(model,loader):
    model.eval(); rows=[]
    with torch.no_grad():
        for raw in loader:
            b=batch_device(raw,"cuda")
            output=model(b["curves"],b["physical"],b["cycle_mask"],b["soh_prefix"])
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


def reuse_baselines(seeds):
    # No fit and no target evaluation. Source-only FP32 replay must match M1.
    config=read_json(LOCK)
    for seed in seeds:
        for fold in FOLDS:
            data,train,val,stats,lineage=load_fold(fold)
            loader=DataLoader(SourceDataset(data,val,stats),batch_size=32,shuffle=False,num_workers=0)
            for variant,old in (("B0","R2_NO_SSM"),("R2_DIRECT_CONTEXT","R2_SPLIT")):
                dest=cell_path(variant,fold,seed)
                if (dest/"COMPLETE.json").exists(): verify(dest); continue
                original=ORIGINAL/"results/m1_selective_state_audit/P0"/old/fold/f"seed{seed}"
                prior,metrics=m1_common.verify(original)
                assert prior["lineage"]==lineage
                assert prior["optimizer_protocol"]=={k:config[k] for k in PROTOCOL_KEYS}
                set_seed(seed); model=M1Model(old,{}).cuda()
                assert module_hash(model)==prior["initial_full_state_sha256"]
                before_environment=prior["environment"]; current_environment=environment()
                # Only the compiler wrapper's checkout path changes; content,
                # runtime, compiler audit and official kernels must be identical.
                assert {k:v for k,v in before_environment.items() if k!='CC'}=={k:v for k,v in current_environment.items() if k!='CC'}, "baseline runtime drift"
                model.load_state_dict(torch.load(original/"selected_model.pt",map_location="cpu",weights_only=True))
                replay_rows,replay_metrics=evaluate(model,loader)
                saved_rows=csv_rows(original/"validation_per_battery.csv")
                assert len(replay_rows)==len(saved_rows)
                maximum=0.
                for a,b in zip(replay_rows,saved_rows):
                    assert a["battery_id"]==b["battery_id"] and a["dataset"]==b["dataset"]
                    for key,value in a.items():
                        if value is None: assert b[key]==""
                        elif isinstance(value,(int,float)):
                            difference=abs(float(value)-float(b[key])); maximum=max(maximum,difference)
                            assert difference<=config['baseline_replay_absolute_metric_tolerance'],(key,difference)
                        else: assert value==b[key]
                def replay_match(a,b):
                    nonlocal maximum
                    if isinstance(a,dict):
                        assert a.keys()==b.keys()
                        for k in a: replay_match(a[k],b[k])
                    elif isinstance(a,(int,float)) and not isinstance(a,bool):
                        difference=abs(float(a)-float(b));maximum=max(maximum,difference)
                        assert difference<=config['baseline_replay_absolute_metric_tolerance'],difference
                    else: assert a==b
                replay_match(replay_metrics,metrics)
                dest.mkdir(parents=True,exist_ok=True)
                for name in ("training_history.csv","training_order_hashes.json","validation_per_battery.csv","validation_metrics.json"):
                    shutil.copyfile(original/name,dest/name)
                shutil.copyfile(original/'run_manifest.json',dest/'original_run_manifest.json')
                shutil.copyfile(original/'COMPLETE.json',dest/'original_complete.json')
                m=dict(prior); m.update(status="REUSED_BASELINE",stage="BASELINES",variant=variant,
                    source_sha256=code_hashes(),lock_sha256=sha(LOCK),original_run=str(original),original_variant=old,
                    original_source_commit=prior["source_commit"],original_source_sha256=prior["source_sha256"],
                    original_lock_sha256=prior["lock_sha256"],original_complete_sha256=sha(original/"COMPLETE.json"),
                    source_commit=read_json(ROOT/"audit/M2_EXECUTION_SOURCE_COMMIT.json")["head"],new_fit=False,
                    correction_initial_sha256=None,initial_backbone_sha256=prior["initial_full_state_sha256"])
                write_json(dest/"run_manifest.json",m)
                write_json(dest/"reuse_audit.json",{"status":"PASS","no_new_fit":True,"source_only_checkpoint_replay":True,
                    "maximum_absolute_metric_difference":maximum,"source_environment_exact_match":True,
                    "absolute_metric_tolerance":config['baseline_replay_absolute_metric_tolerance'],
                    "new_candidates_warm_started":False,"rng_path_proof":"M2_TEST_RESULTS.xml zero-start two-batch global RNG and independent correction checkpoint tests"})
                names=("run_manifest.json","training_history.csv","training_order_hashes.json","validation_per_battery.csv","validation_metrics.json","reuse_audit.json","original_run_manifest.json","original_complete.json")
                write_json(dest/"COMPLETE.json",{"status":"REUSED_BASELINE","artifacts":{n:sha(dest/n) for n in names},
                    "selected_checkpoint_sha256":sha(original/"selected_model.pt")})
                print(f"BASELINE_REUSE_PASS {variant}/{fold}/{seed}",flush=True)


def preflight():
    config=read_json(LOCK); assert config["status"]=="LOCKED_BEFORE_TRAINING"
    env=dict(os.environ)
    env["PYTHONPATH"]=os.pathsep.join([str(ROOT),str(ROOT/'scripts'),str(ROOT.parent/"_m0_anchored_mamba2_worktree/cache/m0_test_dependencies"),env.get("PYTHONPATH","")])
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
    r=subprocess.run([sys.executable,"-m","pytest","tests/test_m2_trend_horizon.py","-q","--junitxml=audit/M2_TEST_RESULTS.xml"],cwd=ROOT,env=env,capture_output=True,text=True)
    (ROOT/"audit/M2_TEST_RESULTS.log").write_text(r.stdout+r.stderr,encoding="utf-8"); print(r.stdout,flush=True)
    if r.returncode: raise RuntimeError("M2_PREFLIGHT_TEST_FAILED")
    suite=ET.parse(ROOT/"audit/M2_TEST_RESULTS.xml").getroot().find("testsuite")
    assert all(int(suite.get(k,"0"))==0 for k in ("errors","failures","skipped"))
    lineage={f:load_fold(f)[-1] for f in FOLDS}; architectures={}
    for v in ("B0","B1","B2","B3"):
        set_seed(2024); model=M2Model(v,2024)
        architectures[v]={"active_trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "instantiated_parameters":sum(p.numel() for p in model.parameters()),
            "initial_backbone_sha256":module_hash(model.base),
            "correction_initial_sha256":module_hash(model.correction) if model.correction is not None else None,
            "encoder_sha256":module_hash(model.base.base.core.cycle_encoder),"head_sha256":module_hash(model.base.base.core.direct_head)}
    assert architectures["B1"]["correction_initial_sha256"]==architectures["B2"]["correction_initial_sha256"]==architectures["B3"]["correction_initial_sha256"]
    assert len({a["initial_backbone_sha256"] for a in architectures.values()})==1
    write_json(ROOT/"audit/M2_ARCHITECTURE_AUDIT.json",{"status":"PASS","architectures":architectures,
        "nominal_correction_parameters":225,"B1_zero_feature_functionally_inactive_weights":96,
        "capacity_caveat":"same nominal network, generic zero inputs render 96 input weights functionally inactive; cannot exclude all function-class differences"})
    write_json(ROOT/"audit/M2_PREFLIGHT.json",{"status":"PASS","tests":{k:int(suite.get(k,"0")) for k in ("tests","errors","failures","skipped")},
        "source_sha256":code_hashes(),"lock_sha256":sha(LOCK),"environment":environment(),"lineage":lineage,"outer_test":"SEALED_NOT_RUN"})
    print("M2 PREFLIGHT PASS",flush=True)


def train_cell(stage,variant,fold,seed,resume=False,smoke=False):
    config=read_json(LOCK); root=run_path(stage,variant,fold,seed)
    if smoke: root=ROOT/"results/m2_trend_horizon_smoke"/variant/fold/f"seed{seed}"
    if (root/"COMPLETE.json").exists():
        if not resume: raise RuntimeError("complete cell exists; use resume")
        verify(root); return
    root.mkdir(parents=True,exist_ok=True); set_seed(seed)
    data,train,val,stats,lineage=load_fold(fold)
    if smoke: train,val=train[:32],val[:16]
    generator=torch.Generator().manual_seed(seed)
    train_loader=DataLoader(SourceDataset(data,train,stats),batch_size=32,shuffle=True,num_workers=0,generator=generator)
    val_loader=DataLoader(SourceDataset(data,val,stats),batch_size=32,shuffle=False,num_workers=0)
    model=M2Model(variant,seed).cuda()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=config["lr"],weight_decay=config["weight_decay"])
    scaler=torch.amp.GradScaler("cuda"); query=torch.tensor(query_indices(),device="cuda")
    manifest={"status":"PARTIAL","stage":stage,"variant":variant,"fold":fold,"seed":seed,"scope":"development_source_validation",
        "source_commit":read_json(ROOT/"audit/M2_EXECUTION_SOURCE_COMMIT.json")["head"],"source_sha256":code_hashes(),"lock_sha256":sha(LOCK),
        "lineage":lineage,"environment":environment(),"optimizer_protocol":{k:config[k] for k in ("lr","weight_decay","batch_size","max_epochs","patience","gradient_clip","precision")},
        "shared_initial_sha256":{"encoder":module_hash(model.base.base.core.cycle_encoder),"head":module_hash(model.base.base.core.direct_head)},
        "initial_full_state_sha256":module_hash(model),"initial_backbone_sha256":module_hash(model.base),
        "correction_initial_sha256":module_hash(model.correction),"correction_rng_policy":config["correction"]["rng"],"active_trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "outer_test_accessed":False,"started_at":time.time()}
    checkpoint=root/"resume.pt"; history=[]; orders=[]; best=float("inf"); state_best=None; best_epoch=0; stale=0; start_epoch=1; previous_wall=0
    if checkpoint.exists():
        if not resume: raise RuntimeError("partial fit exists; use resume")
        prior=read_json(root/"run_manifest.json")
        assert all(prior[k]==manifest[k] for k in ("source_sha256","lock_sha256","lineage","shared_initial_sha256"))
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"]); scaler.load_state_dict(saved["scaler"])
        generator.set_state(saved["generator"]); torch.set_rng_state(saved["cpu_rng"]); torch.cuda.set_rng_state_all(saved["cuda_rng"]); np.random.set_state(saved["numpy_rng"]); model.correction_rng=saved["correction_rng"]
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
                "correction_rng":model.correction_rng,"best":best,"state_best":state_best,"best_epoch":best_epoch,"stale":stale,"wall":previous_wall+time.perf_counter()-started}
            temporary=checkpoint.with_suffix(".tmp"); torch.save(saved,temporary); temporary.replace(checkpoint)
            manifest.update({"status":"PARTIAL","last_epoch":epoch,"train_wall_s":saved["wall"]}); write_json(root/"run_manifest.json",manifest)
            print(f"{stage}/{variant}/{fold}/{seed} epoch={epoch} loss={losses[-1]:.6f} val={score:.6f}",flush=True)
        assert state_best is not None; model.load_state_dict(state_best); wall=previous_wall+time.perf_counter()-started
        torch.save(state_best,root/"selected_model.pt"); rows,metrics=evaluate(model,val_loader)
        write_csv(root/"validation_per_battery.csv",rows); write_json(root/"validation_metrics.json",metrics)
        manifest.update({"status":"SMOKE_ONLY" if smoke else "COMPLETE","selected_epoch":best_epoch,"epochs_ran":len(history),"train_wall_s":wall,
            "peak_allocated_bytes":max(h["peak_allocated_bytes"] for h in history),"peak_reserved_bytes":max(h["peak_reserved_bytes"] for h in history)})
        if not smoke:
            write_json(root/"feature_diagnostics.json",{"status":"NOT_RUN","reason":"no new attribution search; predeclared B1/B2 retrained controls"})
            write_json(root/"runtime_profile.json",{"status":"TRAINING_PROFILE_ONLY","wall_s":wall,"GPU_concurrency":1})
        write_json(root/"run_manifest.json",manifest)
        if not smoke:
            names=("run_manifest.json","training_history.csv","training_order_hashes.json","validation_per_battery.csv","validation_metrics.json","feature_diagnostics.json","runtime_profile.json")
            write_json(root/"COMPLETE.json",{"status":"COMPLETE","artifacts":{p:sha(root/p) for p in names},"selected_checkpoint_sha256":sha(root/"selected_model.pt")})
        print(f"CELL_DONE {stage}/{variant}/{fold}/{seed} {manifest['status']} {best:.6f}",flush=True)
    except BaseException as exc:
        manifest.update({"status":"PARTIAL","exception":repr(exc)}); write_json(root/"run_manifest.json",manifest); raise


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--preflight",action="store_true"); parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--stage",choices=("screen","confirm","pipeline")); parser.add_argument("--resume",action="store_true"); args=parser.parse_args()
    torch.set_num_threads(4)
    if args.preflight: preflight(); return
    config=read_json(LOCK); p0=read_json(ROOT/"audit/M2_PREFLIGHT.json")
    assert p0["status"]=="PASS" and p0["source_sha256"]==code_hashes() and p0["lock_sha256"]==sha(LOCK)
    if args.smoke: train_cell("SMOKE","B2","HUST",2024,args.resume,True); return
    from audit_m2_trend_horizon import aggregate
    if args.stage in ("screen","pipeline"):
        reuse_baselines([2024])
        for fold in FOLDS:
            for variant in config["variants"]: train_cell("M20",variant,fold,2024,args.resume)
        result=aggregate()
    else: result=aggregate()
    if args.stage in ("confirm","pipeline"):
        if result["M20_gate"]["status"]!="PASS":
            if args.stage=="confirm": raise RuntimeError("M20 gate failed: confirmation forbidden")
            print("M21_NOT_RUN_UPSTREAM_GATE_FAILED",flush=True); return
        reuse_baselines(config["confirm_additional_seeds"])
        for seed in config["confirm_additional_seeds"]:
            for fold in FOLDS:
                for variant in config["variants"]: train_cell("M21",variant,fold,seed,args.resume)
        aggregate()


if __name__=="__main__": main()
