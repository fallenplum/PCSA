"""Separate deterministic selected-weight replay; no fitting or selection."""
import itertools
import numpy as np
import torch
from smht_common import *
from run_smht import build, to_device
from src.models.smht import dense_future


@torch.no_grad()
def replay():
    verify_execution_registration()
    for task,sd,variant in itertools.product(TASKS,SEEDS,VARIANTS):
        if not (run_path(variant,task,sd)/"DONE.json").is_file():
            raise ValueError("All40 formal assessments must complete before replay")
    results=[]
    for task in TASKS:
        source=SourceTask(task)
        data=to_device(source.role("inner",all_source_selections_complete=True))
        for sd,variant in itertools.product(SEEDS,VARIANTS):
            run=run_path(variant,task,sd);man=read_json(run/"run_manifest.json")
            path=ROOT/man["selected_checkpoint_path"]
            original=read_json(run/"SELECTED.json")["checkpoint_file_sha256"][man["selected_checkpoint_path"]]
            if sha(path)!=original:
                raise ValueError("Selected file changed before independent replay")
            state=torch.load(path,map_location="cpu",weights_only=False)
            model=build(variant,sd).eval();model.load_state_dict(state["model"])
            if state_sha(model)!=man["selected_state_sha256"]:
                raise ValueError("Selected tensor hash mismatch")
            rows=[]
            for start in range(0,len(data["ids"]),32):
                end=min(start+32,len(data["ids"]))
                output=model(data["standardized_soh"][start:end],data["encoded_prefix"][start:end],data["observed"][start:end])
                rows.extend(metric_rows(dense_future(output.queries),data["target"][start:end],data["mask"][start:end],data["ids"][start:end],data["domains"][start:end]))
            expected={(r["battery_id"],r["segment"]):r for r in read_csv(run/"inner_per_battery.csv")}
            maximum=0.
            for row in rows:
                old=expected.pop((row["battery_id"],row["segment"]))
                if int(old["valid_points"])!=row["valid_points"]:
                    raise ValueError("Replay label support changed")
                for metric in ("mape_percent","mae","rmse","signed_bias_soh"):
                    if row[metric] is None:
                        if old[metric] not in ("",None):
                            raise ValueError("Replay NA support mismatch")
                    else:
                        maximum=max(maximum,abs(float(old[metric])-row[metric]))
            if expected or maximum>1e-7:
                raise ValueError(f"Selected replay mismatch: {variant}/{taskname(task)}/{sd}: {maximum}")
            results.append({"variant":variant,"task":taskname(task),"seed":sd,"selected_state_sha256":state_sha(model),
                            "rows_replayed":len(rows),"max_abs_metric_difference":maximum,"status":"PASS"})
            del model;torch.cuda.empty_cache()
        print(f"REPLAY {taskname(task)} all10 PASS",flush=True)
        del data,source;torch.cuda.empty_cache()
    payload={"status":"PASS","models_replayed":40,"execution_lock_sha256":sha(EXECUTION_LOCK),
             "additional_deterministic_diagnostic_not_model_selection":True,"outer_evaluation_run":False,"models":results}
    write_json(REPORT/"SELECTED_STATE_REPLAY.json",payload)
    print({"selected_state_replay":"PASS","models":40},flush=True)


if __name__=="__main__":
    replay()
