"""Six synthetic checks for same-anchor-subset trajectory MAE.

Run with --candidate against an unmodified scoring.py to insert the one field
in an isolated namespace. After applying the patch and copying this test next
to scoring.py, run without --candidate. No research arrays are loaded.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np


FIELD = "                    trajectory_MAE=float(np.mean(np.abs(error))),"
ANCHOR = "                    trajectory_mse=float(np.mean(error**2)),"


def load_versions(path, candidate):
    raw = Path(path).read_bytes()
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    field, anchor = FIELD.encode()+newline, ANCHOR.encode()+newline
    if field in raw:
        if raw.count(field) != 1:
            raise ValueError("EXACTLY_ONE_TRAJECTORY_MAE_FIELD_REQUIRED")
        original, updated = raw.replace(field,b"",1), raw
    elif candidate and raw.count(anchor) == 1:
        original, updated = raw, raw.replace(anchor,field+anchor,1)
    else:
        raise ValueError("USE_CANDIDATE_FOR_UNPATCHED_SCORING_OR_APPLY_REGISTERED_FIELD")
    namespaces = []
    for name, payload in (("trajectory_original", original),("trajectory_updated", updated)):
        module = ModuleType(name)
        module.__file__ = str(path)
        exec(compile(payload,str(path),"exec"),module.__dict__)
        namespaces.append(module)
    return namespaces[0],namespaces[1],original,updated,raw


def synthetic_data():
    mask = np.zeros((2,5000),dtype=bool)
    mask[:,[100,200,600]] = True
    target = np.full((2,5000),np.nan,dtype=np.float64)
    prediction = np.full_like(target,np.nan)
    target[:,[100,200,600]] = [1.,.9,.8]
    prediction[0,[100,200,600]] = [.9,.85,.7]
    prediction[1,[100,200,600]] = [1.4,1.2,1.]
    return dict(ids=np.array(["a","b"]),mask=mask,target=target,prediction=prediction,
        anchor_prediction=np.array([.95,np.nan]),anchor_target=np.array([1.05,np.nan]),
        anchor_state=np.array([1,0],dtype=np.uint8))


def score(module,data,source_max=500):
    return module.score_unit(data,"synthetic","synthetic",31415,source_max)


def full(rows,identity):
    return next(row for row in rows if row["window"]=="full" and row["id"]==identity)


def run(scoring_path,candidate=False):
    before_hash=hashlib.sha256(Path(scoring_path).read_bytes()).hexdigest()
    original,updated,old_source,new_source,current=load_versions(scoring_path,candidate)
    checks={}
    data=synthetic_data()
    with patch("numpy.load",side_effect=AssertionError("RESEARCH_ARRAY_LOADING_FORBIDDEN")):
        rows,components=score(updated,data)
        checks["main_two_cells_anchor_subset_one_cell"] = ({row["id"] for row in rows}=={"a","b"}
            and {row["id"] for row in components}=={"a"}
            and len([row for row in rows if row["window"]=="full"])==2)
        main,component=full(rows,"a"),full(components,"a")
        keep=data["mask"][0]
        error=data["prediction"][0,keep]-data["target"][0,keep]
        anchor_error=data["anchor_prediction"][0]-data["anchor_target"][0]
        paired_mae=float(np.mean(np.abs(error)))
        oracle=float(np.mean(np.abs(error-anchor_error)))
        checks["same_subset_original_MAE_and_oracle_paired"] = (component["trajectory_MAE"]==main["MAE"]==paired_mae
            and abs(component["oracle_true_anchor_MAE"]-oracle)<1e-14
            and component["points"]==main["points"]==3
            and float(np.mean([row["MAE"] for row in rows if row["window"]=="full"]))!=paired_mae)
        missing=deepcopy(data)
        missing["anchor_state"][:]=0
        missing["anchor_prediction"][:]=np.nan
        missing["anchor_target"][:]=np.nan
        missing_rows,missing_components=score(updated,missing)
        absent={key:value for key,value in data.items() if key not in ("anchor_prediction","anchor_target","anchor_state")}
        absent_rows,absent_components=score(updated,absent)
        checks["all_missing_anchors_preserve_main_risk"] = (missing_rows==rows and missing_components==[]
            and absent_rows==rows and absent_components==[])
        hidden=deepcopy(data)
        hidden["target"][~hidden["mask"]]=-np.inf
        hidden["prediction"][~hidden["mask"]]=np.inf
        hidden_rows,hidden_components=score(updated,hidden)
        checks["masked_NaN_and_Inf_isolation"] = hidden_rows==rows and hidden_components==components
        compensation=deepcopy(data)
        compensation["prediction"][0,keep]=compensation["target"][0,keep]
        compensation["anchor_target"][0]=1.
        compensation["anchor_prediction"][0]=1.1
        _,compensated=score(updated,compensation)
        item=full(compensated,"a")
        checks["true_anchor_oracle_can_worsen_due_to_compensation"] = (item["trajectory_MAE"]==0.
            and item["oracle_true_anchor_MAE"]>.09 and item["anchor_delta_cross_term"]<0.)
        unchanged=True
        compared=0
        for variant in (data,missing,absent,hidden,compensation):
            for boundary in (150,500,5000):
                old_rows,old_components=score(original,variant,boundary)
                new_rows,new_components=score(updated,variant,boundary)
                unchanged &= old_rows==new_rows
                unchanged &= old_components==[{key:value for key,value in row.items() if key!="trajectory_MAE"} for row in new_components]
                compared+=len(old_rows)
        checks["every_original_risk_and_component_value_unchanged"] = unchanged
    if not all(checks.values()):
        raise AssertionError([name for name,value in checks.items() if not value])
    after_hash=hashlib.sha256(Path(scoring_path).read_bytes()).hexdigest()
    if before_hash!=after_hash:
        raise AssertionError("ACTIVE_SCORING_FILE_CHANGED_DURING_SYNTHETIC_CHECKS")
    return dict(status="PASS_TRAJECTORY_MAE_SAME_SUBSET_REGRESSION",checks=checks,
        candidate_in_memory=candidate and old_source==current,
        scoring_file_sha256=before_hash,scoring_file_unchanged=True,
        original_source_sha256=hashlib.sha256(old_source).hexdigest(),
        patched_source_sha256=hashlib.sha256(new_source).hexdigest(),
        original_risk_rows_compared=compared,real_battery_arrays_read=0,
        optimizer_updates=0,synthetic_ids_published=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring",type=Path,default=Path(__file__).with_name("scoring.py"))
    parser.add_argument("--candidate",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=run(args.scoring,args.candidate)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
