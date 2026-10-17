"""Freeze complete audited S0 sources before remote registration; no fitting."""
import subprocess
import time
from smht_common import *
from verify_smht import p0


def register():
    if EXECUTION_LOCK.exists():
        raise FileExistsError("Execution lock already exists; never silently replace it")
    p0()
    audit=read_json(REPORT/"P0_SOURCE_AUDIT.json");design=read_json(DESIGN_LOCK)
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip()
    if branch!="codex/smht-support-matched-trajectory":
        raise ValueError("Wrong SMHT worktree branch")
    if list(OUT.glob("**/SELECTED.json")) or list(STATE.glob("**/*.pt")):
        raise ValueError("Formal states exist before registration")
    old=read_json(ROOT/"configs/N46_E02_EXECUTION_LOCK.json")
    contracts={}
    for task in audit["tasks"]:
        name=taskname(task["task"])
        contracts[name]={"task":task["task"],"corpus_path":task["corpus_path"],"corpus_sha256":task["corpus_sha256"],
                         "source_train_statistics":task["source_statistics"],
                         "roles":{r:{**entry,"ids":old["source_contracts"][name]["roles"][r]["ids"]} for r,entry in task["roles"].items()},
                         "source_mask_sha256":task["source_mask_sha256"],"source_prior_weights_sha256":task["support_weights_sha256"],
                         "source_domain_assignment_sha256":task["source_domain_assignment_sha256"],"all_K100_visible":task["all_K100_visible"]}
    patch=subprocess.check_output(["git","diff","--binary","HEAD"],cwd=ROOT)
    (REPORT/"PRE_REGISTRATION_WORKTREE.patch").write_bytes(patch)
    inventory=subprocess.check_output(["git","status","--porcelain=v1","--untracked-files=all"],cwd=ROOT,text=True)
    (REPORT/"PRE_REGISTRATION_WORKTREE_STATUS.txt").write_text(inventory,encoding="utf-8")
    payload={"status":"LOCKED_REQUIRES_VERIFIED_REMOTE_RECEIPT_BEFORE_FIRST_FIT","study":"SMHT v0.1 S0",
             "implementation_revision":"I01_REFERENCE_PARITY","branch":branch,"review_base":PARENT_SHA,
             "source_sha256":source_hashes(),"design_sha256":sha(DESIGN_LOCK),"P0_SOURCE_AUDIT_sha256":sha(REPORT/"P0_SOURCE_AUDIT.json"),
             "registered_unix":time.time(),"source_contracts":contracts,"environment":audit["environment"],
             "training":design["training"],"tasks":TASKS,"variants":VARIANTS,"seeds":SEEDS,"combinations":40,
             "new_fits":40,"historical_reuse":0,"formal_fits_at_registration":0,
             "dirty_patch_sha256":sha(REPORT/"PRE_REGISTRATION_WORKTREE.patch"),
             "dirty_inventory_sha256":sha(REPORT/"PRE_REGISTRATION_WORKTREE_STATUS.txt"),
             "scientific_hyperparameters_revised":False,"source_only_engineering_parity_revision":True,
             "no_outer_Na_Zn":True,"S1_and_third_seed_not_automatically_authorized":True}
    write_json(EXECUTION_LOCK,payload)
    write_csv(REPORT/"S0_REUSE_LEDGER.csv",[{"variant":v,"task":taskname(t),"seed":s,"action":"NEW_FIT","historical_fit_reused":False,
                                           "reason":"Full optimizer/update-path reuse was not established; do not reuse by initialization hash alone"} for t in TASKS for s in SEEDS for v in VARIANTS])
    print({"status":"LOCKED_NOT_TRAINING","execution_lock_sha256":sha(EXECUTION_LOCK),"source_files":len(payload["source_sha256"]),"next":"Commit, push, independently verify remote SHA and save receipt before run_smht.py screen"},flush=True)


if __name__=="__main__":
    register()
