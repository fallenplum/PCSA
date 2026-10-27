"""Freeze, execute source fits, seal selections, then enter held-out development scoring."""
from __future__ import annotations
import argparse
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

from . import common as c


def code_files():
    files = [c.ROOT / ".gitignore", c.CONFIG]
    for folder in ("scripts/causal_delta_bridge", "src/models/causal_delta_bridge",
                   "src/models/n1_history_query", "src/models/n36_change_context", "src/models/n35_dual_axis"):
        files.extend((c.ROOT / folder).glob("*.py"))
    files.extend((c.ROOT / "tests").glob("test_causal_delta_bridge*.py"))
    files.extend(c.ROOT / name for name in ("scripts/prepare_causal_delta_bridge.py",
        "scripts/run_causal_delta_bridge.py", "scripts/finalize_causal_delta_bridge.py"))
    return sorted({p.relative_to(c.ROOT).as_posix() for p in files if p.is_file()})


def stage_units(lock, stage):
    c.require(stage in ("p1a", "p1b"), "REGISTERED_STAGE_REQUIRED")
    seeds = {42, 3407} if stage == "p1a" else {42, 3407, 2024}
    units = [u for u in lock["units"] if u["seed"] in seeds]
    c.require(len(units) == (24 if stage == "p1a" else 36), "EXACT_STAGE_MATRIX_REQUIRED")
    return units


def checked_lock():
    lock = c.read(c.LOCK)
    c.require(lock.get("status") == "FROZEN_P0_GO_EXACT_24_PLUS_CONDITIONAL_12" and
        lock.get("plan_id") == "PCSA_CAUSAL_DELTA_BRIDGE_20261028" and lock.get("branch") == c.BRANCH,
        "FROZEN_BRIDGE_LOCK_REQUIRED")
    c.require(c.sha(c.CONFIG) == lock["config_sha256"], "FROZEN_CONFIG_CHANGED")
    c.require(set(code_files()) == set(lock["source_code_sha256"]), "FROZEN_CODE_FILE_SET_CHANGED")
    for name, expected in lock["source_code_sha256"].items():
        c.require(c.sha(c.ROOT / name) == expected, "FROZEN_CODE_BYTES_CHANGED:" + name)
    c.require(c.sha(c.PRIVATE / "P0_DATA_MANIFEST.json") == lock["P0_data_manifest_sha256"] and
              c.sha(c.PUBLIC / "P0_DATA_SUMMARY.json") == lock["P0_summary_sha256"], "FROZEN_P0_DATA_CHANGED")
    expected = {(task, arm, seed) for task in c.TASKS for seed in (42,3407,2024) for arm in c.ARMS}
    c.require(len(lock["units"]) == 36 and {(u["task"],u["arm"],u["seed"]) for u in lock["units"]} == expected,
              "MAXIMUM_36_CONFIGURATIONS_CHANGED")
    return lock, c.sha(c.LOCK)


def qualify_models(device):
    """One real source-only finite backward per arm, zero optimizer updates."""
    import numpy as np
    import torch
    from .data import load_pack
    from .train import to_device
    from src.models.causal_delta_bridge.model import build, state_hash
    path = c.PRIVATE / "MODEL_QUALIFICATION.json"
    c.require(not path.exists(), "MODEL_QUALIFICATION_ALREADY_ATTEMPTED")
    pack = load_pack(c.TASKS[0], "train")
    eligible = np.flatnonzero(pack["target_mask"][:, c.query_indices()].any(1))
    batch = eligible[:32]
    c.require(len(batch)>0,"NO_QUERY_SUPPORTED_SOURCE_QUALIFICATION_SAMPLE")
    qmask = torch.from_numpy(pack["target_mask"][batch][:,c.query_indices()]).to(device)
    target = torch.from_numpy(pack["target_encoded"][batch][:,c.query_indices()]).to(device)
    records = []
    for arm in c.ARMS:
        model, _, _ = build(arm, 42, device)
        before = state_hash(model)
        model.train()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            q, _ = model(*to_device(pack, batch, device))
        c.require(bool(torch.isfinite(q).all()) and bool(qmask.any()), "REAL_SOURCE_QUALIFICATION_NOT_FINITE")
        loss = (q.float()[qmask] - target.float()[qmask]).square().mean()
        loss.backward()
        c.require(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None),
                  "REAL_SOURCE_UNSCALED_BACKWARD_NOT_FINITE")
        c.require(state_hash(model) == before, "ZERO_UPDATE_QUALIFICATION_CHANGED_WEIGHTS")
        records.append({"arm":arm,"source_samples":len(batch),"loss_finite":True,"backward_finite":True,
            "optimizer_updates":0,"initial_state_sha256":before,
            "sample_selection":"first_up_to_32_source_rows_with_any_frozen_query_support_no_error_selection",
            "gradient_path_parameters":sum(p.numel() for p in model.parameters() if p.grad is not None)})
        del model
        if device.type == "cuda": torch.cuda.empty_cache()
    c.require(len({r["initial_state_sha256"] for r in records}) == 1, "THREE_ARM_INITIAL_STATES_DIFFER")
    c.write(path, {"status":"PASS","source_context":c.TASKS[0],"source_role":"train","records":records,
        "optimizer_updates":0,"inner_forwards":0,"outer_forwards":0}, exclusive=True)
    return c.read(path)


def freeze():
    import torch
    from .data import load_manifest
    from src.models.causal_delta_bridge.model import build, state_hash
    c.require(not c.LOCK.exists(), "EXECUTION_LOCK_ALREADY_EXISTS")
    data_summary = c.read(c.PUBLIC / "P0_DATA_SUMMARY.json")
    c.require(data_summary["status"] == "P0_DATA_GO" and c.read(c.PRIVATE/"P0_PREPARE_EXTERNAL_RECEIPT.json")["actual_process_returncode"] == 0,
              "ACTUAL_SUCCESSFUL_P0_REQUIRED")
    acceptance = c.read(c.PUBLIC / "ENGINEERING_ACCEPTANCE.json")
    c.require(acceptance["actual_process_returncode"] == 0 and acceptance["failures"] == 0, "SYNTHETIC_ACCEPTANCE_REQUIRED")
    for name, digest in acceptance["tested_files_sha256"].items():
        c.require(c.sha(c.ROOT/name) == digest, "TESTED_CODE_CHANGED")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qualification = qualify_models(device)
    init = {}
    for seed in (42,3407,2024):
        group = []
        for arm in c.ARMS:
            model, base_hash, shared_hash = build(arm, seed, device)
            group.append({"arm":arm,"full":state_hash(model),"base":base_hash,"shared":shared_hash})
            del model
        c.require(len({r["full"] for r in group}) == len({r["shared"] for r in group}) == 1, "MATCHED_INITIALIZATION_FAILED")
        init[str(seed)] = group
    units=[]
    for task in c.TASKS:
        for seed in (42,3407,2024):
            for arm in c.ARMS:
                initial=next(r for r in init[str(seed)] if r["arm"]==arm)
                units.append({"unit_id":f"{task}__{arm}__seed{seed}","task":task,"arm":arm,"seed":seed,
                    "initial_state_sha256":initial["full"],"shared_initial_sha256":initial["shared"]})
    p0_config_sha=c.sha(c.CONFIG)
    c.write(c.PRIVATE/"P0_PREPARATION_CONFIG_SNAPSHOT.json",c.read(c.CONFIG),exclusive=True)
    config=c.read(c.CONFIG)
    config.update(status="FROZEN_PLAN_TRAINING_REQUIRES_PUBLISHED_EXECUTION_LOCK",P0_preparation_config_sha256=p0_config_sha)
    c.write(c.CONFIG,config)
    files=code_files()
    lock={"status":"FROZEN_P0_GO_EXACT_24_PLUS_CONDITIONAL_12","plan_id":config["plan_id"],"branch":c.BRANCH,
        "base_commit":c.BASE,"config_sha256":c.sha(c.CONFIG),"source_code_sha256":{n:c.sha(c.ROOT/n) for n in files},
        "P0_data_manifest_sha256":c.sha(c.PRIVATE/"P0_DATA_MANIFEST.json"),
        "P0_summary_sha256":c.sha(c.PUBLIC/"P0_DATA_SUMMARY.json"),"P0_preparation_config_sha256":p0_config_sha,
        "model_qualification_sha256":c.sha(c.PRIVATE/"MODEL_QUALIFICATION.json"),
        "device":device.type,"training":config["optimizer"],"p1a_seeds":[42,3407],"p1b_extra_seed":2024,
        "units":units,"max_neural_fits":36,"registered_parameters":803204,"forward_graph_parameters":686336,
        "inherited_unused_registered_parameters":116868,"initializations":init,
        "tasks":{t:{"source_pack_identity":load_manifest(t)["files"],"source_scaler":load_manifest(t)["scaler"]} for t in c.TASKS},
        "query_cycles":c.query_cycles().tolist(),"query_indices":c.query_indices().tolist(),
        "environment":{"torch":str(torch.__version__),"numpy":importlib.metadata.version("numpy"),
            "python":sys.version.split()[0],"cuda_device":torch.cuda.get_device_name(0) if device.type=="cuda" else None},
        "debug_optimizer_updates":0,"legacy_development":True,"outer_evaluations":0,
        "automatic_P2_training":False,"automatic_P3_training":False}
    c.public_guard(lock); c.write(c.LOCK,lock,exclusive=True)
    c.write(c.PUBLIC/"MODEL_QUALIFICATION.json",qualification,exclusive=True)
    return lock


def source_receipt(unit):
    directory=c.PRIVATE/"runs"/unit["unit_id"]
    receipt_path=directory/"receipt.json"
    external_path=c.PRIVATE/"external"/(unit["unit_id"]+".json")
    receipt,external=c.read(receipt_path),c.read(external_path)
    c.require(receipt["status"]=="COMPLETE" and receipt["unit_id"]==unit["unit_id"] and
              receipt["lock_sha256"]==c.sha(c.LOCK),"COMPLETE_SAME_LOCK_SOURCE_RECEIPT_REQUIRED")
    c.require(type(external.get("actual_process_returncode")) is int and external["actual_process_returncode"]==0 and
              external["unit_id"]==unit["unit_id"] and external["receipt_sha256"]==c.sha(receipt_path),
              "SUCCESSFUL_REAL_SOURCE_PROCESS_EXIT_REQUIRED")
    for name,digest in receipt["private_artifact_sha256"].items():
        c.require(Path(name).name==name and c.sha(directory/name)==digest,"SOURCE_ARTIFACT_CHANGED")
    return receipt


def verify_registration(lock_sha):
    receipt=c.read(c.PRIVATE/"publications/registration.json")
    files={item["path"]:item["sha256"] for item in receipt["files"]}
    name=c.LOCK.relative_to(c.ROOT).as_posix()
    c.require(receipt["status"]=="PUSHED_VERIFIED" and receipt["commit"]==receipt["remote_sha"] and
              files.get(name)==lock_sha,"EXACT_PUBLISHED_LOCK_REQUIRED")
    c.git("merge-base","--is-ancestor",receipt["commit"],"HEAD")
    import hashlib
    c.require(hashlib.sha256(c.git("show",receipt["commit"]+":"+name)).hexdigest()==lock_sha,
              "PUBLISHED_LOCK_BLOB_CHANGED")
    return receipt


def worker(uid, resume):
    from .train import fit
    lock,lock_sha=checked_lock()
    unit=next((u for u in lock["units"] if u["unit_id"]==uid),None)
    c.require(unit is not None,"UNREGISTERED_WORKER")
    verify_registration(lock_sha)
    if unit["seed"]==2024:
        decision_path=c.PUBLIC/"P1_DECISION_p1a.json"
        decision=c.read(decision_path)
        c.require(decision["extension_allowed"] is True and decision["lock_sha256"]==lock_sha and
                  decision["source_barrier_sha256"]==c.sha(c.PUBLIC/"P1A_SOURCE_COMPLETE.json"),
                  "THIRD_SEED_NOT_AUTHORIZED_BY_SAME_LOCK_GATE")
        publication=c.read(c.PRIVATE/"publications/p1a_results.json")
        published={r["path"]:r["sha256"] for r in publication["files"]}
        decision_name=decision_path.relative_to(c.ROOT).as_posix()
        c.require(publication["status"]=="PUSHED_VERIFIED" and published.get(decision_name)==c.sha(decision_path),
                  "THIRD_SEED_REQUIRES_PUBLISHED_FIXED_GATE")
        import hashlib
        c.require(hashlib.sha256(c.git("show",publication["commit"]+":"+decision_name)).hexdigest()==c.sha(decision_path),
                  "THIRD_SEED_PUBLISHED_GATE_BLOB_CHANGED")
    return fit(unit,lock,resume=resume)


def run_source_unit(unit, *,resume):
    uid=unit["unit_id"]
    path=c.PRIVATE/"runs"/uid/"receipt.json"
    external=c.PRIVATE/"external"/(uid+".json")
    if path.exists() and c.read(path).get("status")=="COMPLETE" and external.exists() and c.read(external).get("actual_process_returncode")==0:
        receipt=source_receipt(unit)
    else:
        logs=c.PRIVATE/"logs";logs.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,"-B","-m","scripts.causal_delta_bridge.execution","worker","--unit",uid]
        if resume:command.append("--resume")
        started=time.time()
        with (logs/(uid+".stdout.txt")).open("a",encoding="utf-8") as out,(logs/(uid+".stderr.txt")).open("a",encoding="utf-8") as err:
            process=subprocess.run(command,cwd=c.ROOT,stdout=out,stderr=err,check=False,env=dict(os.environ,PYTHONUNBUFFERED="1"))
        prior=c.read(external) if external.exists() else None
        if prior is not None:c.write(c.PRIVATE/"external_history"/(uid+"__"+str(time.time_ns())+".json"),prior,exclusive=True)
        c.write(external,{"unit_id":uid,"actual_process_returncode":process.returncode,
            "receipt_sha256":c.sha(path) if path.exists() else None,"elapsed_seconds":time.time()-started})
        c.require(process.returncode==0,"SOURCE_PROCESS_FAILED_OR_INTERRUPTED_"+uid)
        receipt=source_receipt(unit)
    public_path=c.PUBLIC/"units"/(uid+".json")
    c.write(public_path,receipt)
    c.publish([public_path.relative_to(c.ROOT).as_posix()],"unit_"+uid,"research: retain causal delta bridge source fit "+uid)
    with (c.PRIVATE/"run_manifest.jsonl").open("a",encoding="utf-8",newline="\n") as f:
        import json
        f.write(json.dumps({"unit_id":uid,"status":"COMPLETE_AND_PUBLISHED","selected_epoch":receipt["best_epoch"],
            "seconds":receipt["seconds"],"effective_updates":receipt["effective_successful_updates"],
            "physical_updates":receipt["physical_successful_updates"],"attempts":receipt["fit_process_attempts"]})+"\n")
    return receipt


def seal_source(stage,lock):
    units=stage_units(lock,stage)
    orders={}
    items=[]
    for unit in units:
        receipt=source_receipt(unit)
        uid=unit["unit_id"]; directory=c.PRIVATE/"runs"/uid
        for row in c.read(directory/"orders.json"):
            key=(unit["task"],unit["seed"],row["epoch"])
            c.require(key not in orders or orders[key]==row["sample_order_sha256"],"MATCHED_SOURCE_SHUFFLES_DIFFER")
            orders[key]=row["sample_order_sha256"]
        items.append({"unit_id":uid,"task":unit["task"],"arm":unit["arm"],"seed":unit["seed"],
            "selected_path":(directory/"selected.pt").relative_to(c.PRIVATE).as_posix(),"selected_sha256":receipt["selected_checkpoint_sha256"],
            "receipt_path":(directory/"receipt.json").relative_to(c.PRIVATE).as_posix(),"receipt_sha256":c.sha(directory/"receipt.json"),
            "external_receipt_path":"external/"+uid+".json","external_receipt_sha256":c.sha(c.PRIVATE/"external"/(uid+".json"))})
    path=c.PUBLIC/(stage.upper()+"_SOURCE_COMPLETE.json")
    c.write(path,{"status":"ALL_REGISTERED_SOURCE_SELECTIONS_COMPLETE","stage":stage,"lock_sha256":c.sha(c.LOCK),
        "expected_units":len(units),"units":items,"inner_scores_before_this_barrier":0 if stage=="p1a" else 24,
        "outer_evaluations":0})
    c.publish([path.relative_to(c.ROOT).as_posix()],stage+"_source_barrier","research: seal all "+stage+" source selections")
    return path


def pipeline(*,resume=False, requested_stage="pipeline"):
    from .ridge_runs import run_source
    from .finalize import finalize_stage
    lock,lock_sha=checked_lock()
    verify_registration(lock_sha)
    for task in c.TASKS:
        receipts=run_source(task,lock)
        paths=[f"results/{c.STAGE}/ridges/{task}__{variant}.json" for variant in c.RIDGES]
        c.publish(paths,"ridges_"+task,"research: retain three matched causal-prefix Ridge controls "+task)
    stages=("p1a","p1b") if requested_stage=="pipeline" else (requested_stage,)
    last_completed_stage=None
    for stage in stages:
        if stage=="p1b":
            gate=c.read(c.PUBLIC/"P1_DECISION_p1a.json")
            if not gate["extension_allowed"]:
                c.require(requested_stage=="pipeline","P1B_EXTENSION_GATE_FAILED")
                break
        units=stage_units(lock,stage)
        for index,unit in enumerate(units):
            c.write(c.PRIVATE/"PROGRESS.json",{"stage":stage,"unit_id":unit["unit_id"],
                "queue_position":index+1,"stage_units":len(units),"status":"SOURCE_SELECTION",
                "outer_evaluations":0})
            print(f"{stage} source {index+1}/{len(units)} {unit['unit_id']}",flush=True)
            run_source_unit(unit,resume=resume)
        seal_source(stage,lock)
        result=finalize_stage(stage,resume=resume)
        c.publish(result["public_paths"],stage+"_results","research: publish causal-prefix N A D and Ridge bridge "+stage)
        checked_lock()
        last_completed_stage=stage
        if stage=="p1a" and not result["decision"]["extension_allowed"]:break
    final_stage=last_completed_stage
    completed=sum((c.PRIVATE/"runs"/u["unit_id"]/"DONE.json").exists() for u in lock["units"])
    c.write(c.PRIVATE/"PIPELINE_DONE.json",{"status":"COMPLETE_REGISTERED_P1_STOP","final_stage":final_stage,
        "completed_formal_units":completed,"formal_unit_limit":36,"additional_P2_P3_units":0,"outer_evaluations":0})
    return c.read(c.PRIVATE/"PIPELINE_DONE.json")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","pipeline","p1a","p1b","worker","status"))
    parser.add_argument("--unit");parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.action=="freeze":freeze()
    elif args.action=="worker":worker(args.unit,args.resume)
    elif args.action=="status":print(c.read(c.PRIVATE/"PROGRESS.json") if (c.PRIVATE/"PROGRESS.json").exists() else {"status":"NOT_STARTED"})
    else:
        try:pipeline(resume=args.resume,requested_stage=args.action)
        except BaseException as error:
            c.write(c.PRIVATE/"PIPELINE_INTERRUPTION.json",{"status":"STOPPED_REQUIRES_SAME_CONFIG_REVIEW",
                "error_type":type(error).__name__,"error":str(error),"traceback":traceback.format_exc()})
            raise


if __name__=="__main__":main()
