"""FP32 replay of every selected M6 checkpoint on its one OOF assessment fold."""
import csv, itertools, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from m6_common import *
from src.models.m6_gate_information import M6Model, VARIANTS
from run_m6_gate_information import evaluate
import torch
from torch.utils.data import DataLoader

def read_csv(path):
    with path.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))

def main():
    torch.set_num_threads(4); cfg=read_json(LOCK); splits=cv_splits(); cells=[]; started=time.perf_counter()
    for outer,split in enumerate(splits):
        loader=DataLoader(SourceDataset(split["data"],split["assessment"],split["stats"]),batch_size=32,shuffle=False,num_workers=0)
        for seed,variant in itertools.product(cfg["seeds"],VARIANTS):
            path=run_path(variant,outer,seed); marker=read_json(path/"COMPLETE.json"); manifest=read_json(path/"run_manifest.json")
            if manifest["status"]!="COMPLETE" or marker["status"]!="COMPLETE": raise RuntimeError(f"INCOMPLETE {path}")
            if manifest["source_sha256"]!=code_hashes() or manifest["lock_sha256"]!=sha(LOCK): raise RuntimeError(f"SOURCE_OR_LOCK_DRIFT {path}")
            if manifest["lineage"]!=split["lineage"]: raise RuntimeError(f"LINEAGE_DRIFT {path}")
            for name,digest in marker["artifacts"].items():
                if sha(path/name)!=digest: raise RuntimeError(f"ARTIFACT_HASH_MISMATCH {path/name}")
            if sha(path/"selected_model.pt")!=marker["selected_checkpoint_sha256"]: raise RuntimeError(f"WEIGHT_HASH_MISMATCH {path}")
            set_seed(seed); model=M6Model(variant).cuda().eval()
            if module_hash(model)!=manifest["initial_full_state_sha256"]: raise RuntimeError(f"INITIAL_STATE_MISMATCH {path}")
            model.load_state_dict(torch.load(path/"selected_model.pt",map_location="cpu",weights_only=True))
            actual_rows,actual=evaluate(model,loader); stored_rows=read_csv(path/"assessment_per_battery.csv")
            stored={r["battery_id"]:r for r in stored_rows}
            if set(stored)!=set(r["battery_id"] for r in actual_rows): raise RuntimeError(f"ASSESSMENT_IDS_MISMATCH {path}")
            expected=read_json(path/"assessment_metrics.json")
            for metric,value in actual.items():
                if isinstance(value,float) and abs(value-float(expected[metric]))>1e-8: raise RuntimeError(f"METRIC_REPLAY_MISMATCH {path} {metric} {value} {expected[metric]}")
            maxdiff=0.
            for row in actual_rows:
                ref=stored[row["battery_id"]]
                for key,value in row.items():
                    if isinstance(value,float):
                        diff=abs(value-float(ref[key])); maxdiff=max(maxdiff,diff)
                        if diff>1e-8: raise RuntimeError(f"BATTERY_REPLAY_MISMATCH {path} {row['battery_id']} {key}")
            cells.append({"outer":outer,"seed":seed,"variant":variant,"assessment_batteries":len(actual_rows),
                          "selected_epoch":manifest["selected_epoch"],"fp32_replay":"PASS","max_per_battery_metric_abs_diff":maxdiff})
            del model
            print(f"FP32_REPLAY_PASS {variant}/cv{outer}/{seed}",flush=True)
    write_csv(ROOT/"results/m6_gate_information/SELECTED_WEIGHT_REPLAY.csv",cells)
    write_json(ROOT/"audit/M6_SELECTED_WEIGHT_REPLAY.json",{"status":"PASS","replayed_cells":len(cells),
        "assessment_battery_cell_evaluations":sum(r["assessment_batteries"] for r in cells),
        "precision":"FP32","per_battery_and_cell_metric_tolerance":1e-8,
        "all_complete_artifact_hashes":"PASS","selected_checkpoint_hashes":"PASS","initialization_identity":"PASS",
        "outer_test":"SEALED_NOT_RUN","wall_seconds":time.perf_counter()-started})
    print(f"M6_FP32_REPLAY_DONE {len(cells)}",flush=True)

if __name__=="__main__": main()
